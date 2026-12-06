#include <algorithm>
#include <cmath>

#include "cuda/cuda_utils.hpp"
#include "cuda/preprocess.hpp"

namespace sc {

LetterboxInfo compute_letterbox(int src_w, int src_h, int dst_w, int dst_h) {
    LetterboxInfo lb{};
    lb.scale = std::min(static_cast<float>(dst_w) / src_w, static_cast<float>(dst_h) / src_h);
    lb.new_w = static_cast<int>(std::round(src_w * lb.scale));
    lb.new_h = static_cast<int>(std::round(src_h * lb.scale));
    lb.pad_x = (dst_w - lb.new_w) / 2;
    lb.pad_y = (dst_h - lb.new_h) / 2;
    lb.dst_w = dst_w;
    lb.dst_h = dst_h;
    return lb;
}

namespace {

// Thread layout: one thread per OUTPUT pixel (x, y), 2D blocks of 32x8.
// - 32 threads in x = one warp per row segment, so the three planar writes
//   dst[c][y][x..x+31] are fully coalesced (128-byte transactions).
// - Source reads are bilinear gathers; neighbouring threads read neighbouring
//   source pixels, so they mostly hit the same cache lines (L1/L2).
__global__ void letterbox_bgr_to_rgb_chw_kernel(const uint8_t* __restrict__ src, int src_w,
                                                int src_h, size_t src_pitch,
                                                float* __restrict__ dst, int dst_w, int dst_h,
                                                int pad_x, int pad_y, int new_w, int new_h,
                                                float inv_scale) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dst_w || y >= dst_h) return;

    constexpr float kPad = 114.f / 255.f;  // Ultralytics grey padding
    constexpr float kInv255 = 1.f / 255.f;
    float r = kPad, g = kPad, b = kPad;

    const int rx = x - pad_x;  // position inside the resized image
    const int ry = y - pad_y;
    if (rx >= 0 && rx < new_w && ry >= 0 && ry < new_h) {
        // Map output pixel centre back to source coordinates (half-pixel
        // convention, same as cv::resize INTER_LINEAR).
        float sx = (rx + 0.5f) * inv_scale - 0.5f;
        float sy = (ry + 0.5f) * inv_scale - 0.5f;
        sx = fminf(fmaxf(sx, 0.f), static_cast<float>(src_w - 1));
        sy = fminf(fmaxf(sy, 0.f), static_cast<float>(src_h - 1));

        const int x0 = static_cast<int>(sx);
        const int y0 = static_cast<int>(sy);
        const int x1 = min(x0 + 1, src_w - 1);
        const int y1 = min(y0 + 1, src_h - 1);
        const float ax = sx - x0;
        const float ay = sy - y0;

        const uint8_t* row0 = src + static_cast<size_t>(y0) * src_pitch;
        const uint8_t* row1 = src + static_cast<size_t>(y1) * src_pitch;
        const uint8_t* p00 = row0 + x0 * 3;
        const uint8_t* p01 = row0 + x1 * 3;
        const uint8_t* p10 = row1 + x0 * 3;
        const uint8_t* p11 = row1 + x1 * 3;

        const float w00 = (1.f - ax) * (1.f - ay);
        const float w01 = ax * (1.f - ay);
        const float w10 = (1.f - ax) * ay;
        const float w11 = ax * ay;

        // Source is BGR: index 0 = B, 1 = G, 2 = R.
        b = (w00 * p00[0] + w01 * p01[0] + w10 * p10[0] + w11 * p11[0]) * kInv255;
        g = (w00 * p00[1] + w01 * p01[1] + w10 * p10[1] + w11 * p11[1]) * kInv255;
        r = (w00 * p00[2] + w01 * p01[2] + w10 * p10[2] + w11 * p11[2]) * kInv255;
    }

    // Planar (CHW) RGB output: plane 0 = R, 1 = G, 2 = B.
    const int plane = dst_w * dst_h;
    const int idx = y * dst_w + x;
    dst[idx] = r;
    dst[plane + idx] = g;
    dst[2 * plane + idx] = b;
}

}  // namespace

void launch_preprocess(const uint8_t* d_src, int src_w, int src_h, size_t src_pitch,
                       float* d_dst, const LetterboxInfo& lb, cudaStream_t stream) {
    const dim3 block(32, 8);
    const dim3 grid(div_up(lb.dst_w, block.x), div_up(lb.dst_h, block.y));
    letterbox_bgr_to_rgb_chw_kernel<<<grid, block, 0, stream>>>(
        d_src, src_w, src_h, src_pitch, d_dst, lb.dst_w, lb.dst_h, lb.pad_x, lb.pad_y, lb.new_w,
        lb.new_h, 1.f / lb.scale);
    CUDA_CHECK_LAST();
}

}  // namespace sc
