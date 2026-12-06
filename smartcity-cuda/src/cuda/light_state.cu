#include <algorithm>
#include <array>

#include "cuda/cuda_utils.hpp"
#include "cuda/light_state.hpp"

namespace sc {
namespace {

enum : int { kRed = 0, kYellow = 1, kGreen = 2, kTotal = 3 };

// BGR (0..255) -> hue in degrees [0, 360), saturation and value in [0, 1].
__device__ __forceinline__ void bgr_to_hsv(float b, float g, float r, float& h, float& s,
                                           float& v) {
    const float mx = fmaxf(r, fmaxf(g, b));
    const float mn = fminf(r, fminf(g, b));
    const float delta = mx - mn;
    v = mx / 255.f;
    s = mx > 0.f ? delta / mx : 0.f;
    if (delta <= 0.f) {
        h = 0.f;
        return;
    }
    if (mx == r)
        h = 60.f * fmodf((g - b) / delta + 6.f, 6.f);
    else if (mx == g)
        h = 60.f * ((b - r) / delta + 2.f);
    else
        h = 60.f * ((r - g) / delta + 4.f);
}

// Block = 32 x 8 threads (8 warps). Every thread must take part in the
// warp ballot, so out-of-ROI threads vote "false" instead of returning early.
__global__ void classify_light_kernel(const uint8_t* __restrict__ frame, size_t pitch, int roi_x,
                                      int roi_y, int roi_w, int roi_h, float min_s, float min_v,
                                      unsigned int* __restrict__ counts) {
    __shared__ unsigned int s_counts[4];
    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    if (tid < 4) s_counts[tid] = 0;
    __syncthreads();

    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const bool inside = x < roi_w && y < roi_h;

    bool is_red = false, is_yellow = false, is_green = false;
    if (inside) {
        const uint8_t* p = frame + static_cast<size_t>(roi_y + y) * pitch + (roi_x + x) * 3;
        float h, s, v;
        bgr_to_hsv(p[0], p[1], p[2], h, s, v);
        if (s >= min_s && v >= min_v) {
            is_red = h < 20.f || h >= 330.f;
            is_yellow = h >= 20.f && h < 70.f;
            is_green = h >= 90.f && h < 200.f;  // LED greens are often cyan-ish
        }
    }

    // Warp-level vote: each warp counts its 32 pixels with 4 instructions.
    const unsigned int full = 0xffffffffu;
    const unsigned int n_red = __popc(__ballot_sync(full, is_red));
    const unsigned int n_yel = __popc(__ballot_sync(full, is_yellow));
    const unsigned int n_grn = __popc(__ballot_sync(full, is_green));
    const unsigned int n_all = __popc(__ballot_sync(full, inside));

    const int lane = tid & 31;
    if (lane == 0) {
        atomicAdd(&s_counts[kRed], n_red);
        atomicAdd(&s_counts[kYellow], n_yel);
        atomicAdd(&s_counts[kGreen], n_grn);
        atomicAdd(&s_counts[kTotal], n_all);
    }
    __syncthreads();
    if (tid < 4 && s_counts[tid] > 0) atomicAdd(&counts[tid], s_counts[tid]);
}

}  // namespace

LightStateClassifier::LightStateClassifier(const Params& p) : p_(p) {
    CUDA_CHECK(cudaMalloc(&d_counts_, 4 * sizeof(unsigned int)));
    CUDA_CHECK(cudaMallocHost(&h_counts_, 4 * sizeof(unsigned int)));
    std::fill(h_counts_, h_counts_ + 4, 0u);
}

LightStateClassifier::~LightStateClassifier() {
    cudaFree(d_counts_);
    cudaFreeHost(h_counts_);
}

void LightStateClassifier::enqueue(const uint8_t* d_frame, int frame_w, int frame_h, size_t pitch,
                                   cudaStream_t stream) {
    const int x0 = std::clamp(p_.roi_x, 0, frame_w);
    const int y0 = std::clamp(p_.roi_y, 0, frame_h);
    const int w = std::clamp(p_.roi_w, 0, frame_w - x0);
    const int h = std::clamp(p_.roi_h, 0, frame_h - y0);

    CUDA_CHECK(cudaMemsetAsync(d_counts_, 0, 4 * sizeof(unsigned int), stream));
    if (w > 0 && h > 0) {
        const dim3 block(32, 8);  // blockDim.x must be 32 for the warp-per-row layout
        const dim3 grid(div_up(w, block.x), div_up(h, block.y));
        classify_light_kernel<<<grid, block, 0, stream>>>(d_frame, pitch, x0, y0, w, h,
                                                          p_.min_saturation, p_.min_value,
                                                          d_counts_);
        CUDA_CHECK_LAST();
    }
    CUDA_CHECK(cudaMemcpyAsync(h_counts_, d_counts_, 4 * sizeof(unsigned int),
                               cudaMemcpyDeviceToHost, stream));
}

LightState LightStateClassifier::update() {
    const unsigned int r = h_counts_[kRed], y = h_counts_[kYellow], g = h_counts_[kGreen];
    const unsigned int total = h_counts_[kTotal];
    const unsigned int lit = r + y + g;

    LightState raw = LightState::Unknown;
    if (total > 0 && static_cast<float>(lit) >= p_.min_lit_ratio * static_cast<float>(total)) {
        if (r >= y && r >= g)
            raw = LightState::Red;
        else if (y >= g)
            raw = LightState::Yellow;
        else
            raw = LightState::Green;
    }

    history_.push_back(raw);
    while (static_cast<int>(history_.size()) > std::max(1, p_.smoothing_frames)) history_.pop_front();

    std::array<int, 4> votes{};
    for (LightState s : history_) votes[static_cast<int>(s)]++;
    // Most votes wins; ties go to the most recent raw state.
    int best = static_cast<int>(raw);
    for (int i = 0; i < 4; ++i)
        if (votes[i] > votes[best]) best = i;
    return static_cast<LightState>(best);
}

}  // namespace sc
