#include <cub/device/device_radix_sort.cuh>

#include <cfloat>
#include <stdexcept>

#include "cuda/cuda_utils.hpp"
#include "cuda/postprocess.hpp"

namespace sc {
namespace {

constexpr int kNmsTile = 64;           // boxes per tile = bits in unsigned long long
constexpr int kMaxColBlocks = 64;      // supports up to 64 * 64 = 4096 candidates

// ---------------------------------------------------------------------------
// 0. Reset sort keys so that unused slots sort to the end.
// ---------------------------------------------------------------------------
__global__ void init_sort_kernel(float* keys, int* vals, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        keys[i] = -FLT_MAX;
        vals[i] = i;
    }
}

// ---------------------------------------------------------------------------
// 1. Decode: one thread per anchor.
// YOLOv8 output is [4 + C, N] (channel-major). Thread i reads out[c * N + i]
// for every c, so a warp reads 32 consecutive floats per channel -> coalesced.
// Candidates that pass the threshold are appended with atomicAdd, giving a
// compact list without a separate stream-compaction pass.
// ---------------------------------------------------------------------------
__global__ void decode_yolov8_kernel(const float* __restrict__ out, int num_anchors,
                                     int num_classes, const unsigned char* __restrict__ enabled,
                                     float conf_threshold, LetterboxInfo lb, int src_w, int src_h,
                                     Detection* __restrict__ candidates, int* __restrict__ count,
                                     float* __restrict__ keys, int max_candidates) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_anchors) return;

    float best = 0.f;
    int best_cls = -1;
    for (int c = 0; c < num_classes; ++c) {
        if (!enabled[c]) continue;
        const float s = out[(4 + c) * num_anchors + i];
        if (s > best) {
            best = s;
            best_cls = c;
        }
    }
    if (best_cls < 0 || best < conf_threshold) return;

    const int slot = atomicAdd(count, 1);
    if (slot >= max_candidates) return;  // list full: drop (count is clamped later)

    // Box is (cx, cy, w, h) in network-input pixels -> undo letterbox.
    const float cx = out[0 * num_anchors + i];
    const float cy = out[1 * num_anchors + i];
    const float w = out[2 * num_anchors + i];
    const float h = out[3 * num_anchors + i];
    const float inv = 1.f / lb.scale;
    Detection d;
    d.x1 = fminf(fmaxf((cx - 0.5f * w - lb.pad_x) * inv, 0.f), src_w - 1.f);
    d.y1 = fminf(fmaxf((cy - 0.5f * h - lb.pad_y) * inv, 0.f), src_h - 1.f);
    d.x2 = fminf(fmaxf((cx + 0.5f * w - lb.pad_x) * inv, 0.f), src_w - 1.f);
    d.y2 = fminf(fmaxf((cy + 0.5f * h - lb.pad_y) * inv, 0.f), src_h - 1.f);
    d.score = best;
    d.class_id = best_cls;
    candidates[slot] = d;
    keys[slot] = best;
}

__device__ __forceinline__ float box_iou(const float4& a, const float4& b) {
    const float ix1 = fmaxf(a.x, b.x), iy1 = fmaxf(a.y, b.y);
    const float ix2 = fminf(a.z, b.z), iy2 = fminf(a.w, b.w);
    const float iw = fmaxf(ix2 - ix1, 0.f), ih = fmaxf(iy2 - iy1, 0.f);
    const float inter = iw * ih;
    const float area_a = (a.z - a.x) * (a.w - a.y);
    const float area_b = (b.z - b.x) * (b.w - b.y);
    return inter / fmaxf(area_a + area_b - inter, 1e-6f);
}

// ---------------------------------------------------------------------------
// 3. NMS suppression mask.
// Grid = (col_blocks, col_blocks), block = 64 threads.
// Block (bx, by) compares the 64 "row" boxes of tile `by` with the 64
// "column" boxes of tile `bx`. The column tile is staged in shared memory
// once and reused by all 64 threads (64x fewer global reads).
// mask[row][bx] bit j = 1  <=>  row box suppresses column box (bx*64 + j).
// ---------------------------------------------------------------------------
__global__ void nms_mask_kernel(const Detection* __restrict__ candidates,
                                const int* __restrict__ order, const int* __restrict__ count_ptr,
                                int max_candidates, float iou_threshold, bool agnostic,
                                unsigned long long* __restrict__ mask, int col_blocks) {
    const int n = min(*count_ptr, max_candidates);
    const int row_tile = blockIdx.y;
    const int col_tile = blockIdx.x;
    if (row_tile * kNmsTile >= n || col_tile * kNmsTile >= n) return;  // whole block exits
    // Only the upper triangle is needed (a box can only suppress lower-score boxes).
    if (col_tile < row_tile) return;

    const int row_size = min(n - row_tile * kNmsTile, kNmsTile);
    const int col_size = min(n - col_tile * kNmsTile, kNmsTile);

    __shared__ float4 s_box[kNmsTile];
    __shared__ int s_cls[kNmsTile];
    if (static_cast<int>(threadIdx.x) < col_size) {
        const Detection d = candidates[order[col_tile * kNmsTile + threadIdx.x]];
        s_box[threadIdx.x] = make_float4(d.x1, d.y1, d.x2, d.y2);
        s_cls[threadIdx.x] = d.class_id;
    }
    __syncthreads();

    if (static_cast<int>(threadIdx.x) < row_size) {
        const int row = row_tile * kNmsTile + threadIdx.x;
        const Detection d = candidates[order[row]];
        const float4 box = make_float4(d.x1, d.y1, d.x2, d.y2);
        unsigned long long bits = 0ULL;
        const int start = (row_tile == col_tile) ? threadIdx.x + 1 : 0;
        for (int j = start; j < col_size; ++j) {
            if ((agnostic || s_cls[j] == d.class_id) && box_iou(box, s_box[j]) > iou_threshold)
                bits |= 1ULL << j;
        }
        mask[row * col_blocks + col_tile] = bits;
    }
}

// ---------------------------------------------------------------------------
// 4. NMS reduce: single block. Walk boxes in score order; a box is kept if no
// previously kept box suppressed it. The "removed" bitset lives in shared
// memory and each kept row's mask is OR-ed in parallel by the threads.
// ---------------------------------------------------------------------------
__global__ void nms_reduce_kernel(const Detection* __restrict__ candidates,
                                  const int* __restrict__ order, const int* __restrict__ count_ptr,
                                  int max_candidates, const unsigned long long* __restrict__ mask,
                                  int col_blocks, Detection* __restrict__ out,
                                  int* __restrict__ out_count, int max_output) {
    __shared__ unsigned long long removed[kMaxColBlocks];
    const int n = min(*count_ptr, max_candidates);
    for (int t = threadIdx.x; t < col_blocks; t += blockDim.x) removed[t] = 0ULL;
    __syncthreads();

    int kept = 0;  // identical in every thread
    for (int i = 0; i < n && kept < max_output; ++i) {
        const int tile = i / kNmsTile;
        const bool keep = !(removed[tile] & (1ULL << (i % kNmsTile)));
        __syncthreads();  // everyone has read `removed` before anyone updates it
        if (keep) {
            if (threadIdx.x == 0) out[kept] = candidates[order[i]];
            // Only tiles >= current tile were computed (upper triangle).
            for (int t = tile + threadIdx.x; t < col_blocks; t += blockDim.x)
                removed[t] |= mask[i * col_blocks + t];
            ++kept;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) *out_count = kept;
}

}  // namespace

YoloPostprocessor::YoloPostprocessor(int num_classes, int num_anchors, const Params& params)
    : num_classes_(num_classes), num_anchors_(num_anchors), params_(params) {
    if (params_.max_candidates % kNmsTile != 0)
        params_.max_candidates = (params_.max_candidates / kNmsTile + 1) * kNmsTile;
    col_blocks_ = params_.max_candidates / kNmsTile;
    if (col_blocks_ > kMaxColBlocks) throw std::runtime_error("max_candidates too large (max 4096)");

    const int mc = params_.max_candidates;
    CUDA_CHECK(cudaMalloc(&d_candidates_, mc * sizeof(Detection)));
    CUDA_CHECK(cudaMalloc(&d_candidate_count_, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_keys_in_, mc * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_keys_out_, mc * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_vals_in_, mc * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_vals_out_, mc * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_mask_, static_cast<size_t>(mc) * col_blocks_ * sizeof(unsigned long long)));
    CUDA_CHECK(cudaMalloc(&d_final_, params_.max_output * sizeof(Detection)));
    CUDA_CHECK(cudaMalloc(&d_final_count_, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_class_enabled_, num_classes_));

    // CUB: first call with null temp storage only reports the bytes needed.
    // Allocating it once here avoids a cudaMalloc every frame.
    CUDA_CHECK(cub::DeviceRadixSort::SortPairsDescending(nullptr, sort_temp_bytes_, d_keys_in_,
                                                         d_keys_out_, d_vals_in_, d_vals_out_, mc));
    CUDA_CHECK(cudaMalloc(&d_sort_temp_, sort_temp_bytes_));

    std::vector<unsigned char> enabled(num_classes_, params_.classes.empty() ? 1 : 0);
    for (int c : params_.classes)
        if (c >= 0 && c < num_classes_) enabled[c] = 1;
    CUDA_CHECK(cudaMemcpy(d_class_enabled_, enabled.data(), num_classes_, cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMallocHost(&h_final_, params_.max_output * sizeof(Detection)));
    CUDA_CHECK(cudaMallocHost(&h_final_count_, sizeof(int)));
    *h_final_count_ = 0;
}

YoloPostprocessor::~YoloPostprocessor() {
    cudaFree(d_candidates_);
    cudaFree(d_candidate_count_);
    cudaFree(d_keys_in_);
    cudaFree(d_keys_out_);
    cudaFree(d_vals_in_);
    cudaFree(d_vals_out_);
    cudaFree(d_sort_temp_);
    cudaFree(d_mask_);
    cudaFree(d_final_);
    cudaFree(d_final_count_);
    cudaFree(d_class_enabled_);
    cudaFreeHost(h_final_);
    cudaFreeHost(h_final_count_);
}

void YoloPostprocessor::enqueue(const float* d_output, const LetterboxInfo& lb, int src_w,
                                int src_h, cudaStream_t stream) {
    const int mc = params_.max_candidates;
    CUDA_CHECK(cudaMemsetAsync(d_candidate_count_, 0, sizeof(int), stream));
    init_sort_kernel<<<div_up(mc, 256), 256, 0, stream>>>(d_keys_in_, d_vals_in_, mc);
    CUDA_CHECK_LAST();

    decode_yolov8_kernel<<<div_up(num_anchors_, 256), 256, 0, stream>>>(
        d_output, num_anchors_, num_classes_, d_class_enabled_, params_.conf_threshold, lb, src_w,
        src_h, d_candidates_, d_candidate_count_, d_keys_in_, mc);
    CUDA_CHECK_LAST();

    CUDA_CHECK(cub::DeviceRadixSort::SortPairsDescending(d_sort_temp_, sort_temp_bytes_, d_keys_in_,
                                                         d_keys_out_, d_vals_in_, d_vals_out_, mc,
                                                         0, sizeof(float) * 8, stream));

    const dim3 grid(col_blocks_, col_blocks_);
    nms_mask_kernel<<<grid, kNmsTile, 0, stream>>>(d_candidates_, d_vals_out_, d_candidate_count_,
                                                   mc, params_.nms_threshold, params_.agnostic_nms,
                                                   d_mask_, col_blocks_);
    CUDA_CHECK_LAST();

    nms_reduce_kernel<<<1, 64, 0, stream>>>(d_candidates_, d_vals_out_, d_candidate_count_, mc,
                                            d_mask_, col_blocks_, d_final_, d_final_count_,
                                            params_.max_output);
    CUDA_CHECK_LAST();

    // Copy everything back in one go; the host reads it after stream sync.
    CUDA_CHECK(cudaMemcpyAsync(h_final_count_, d_final_count_, sizeof(int), cudaMemcpyDeviceToHost,
                               stream));
    CUDA_CHECK(cudaMemcpyAsync(h_final_, d_final_, params_.max_output * sizeof(Detection),
                               cudaMemcpyDeviceToHost, stream));
}

std::vector<Detection> YoloPostprocessor::collect() const {
    const int n = std::min(*h_final_count_, params_.max_output);
    return std::vector<Detection>(h_final_, h_final_ + n);
}

}  // namespace sc
