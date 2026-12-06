#include "cuda/cuda_utils.hpp"
#include "cuda/nv12.hpp"

namespace sc {

YuvToRgb make_yuv_to_rgb(float kr, float kb, bool full_range) {
    const float kg = 1.f - kr - kb;
    YuvToRgb c{};
    c.y_offset = full_range ? 0.f : 16.f;
    c.y_scale = full_range ? 1.f : 255.f / 219.f;
    c.c_scale = full_range ? 1.f : 255.f / 224.f;
    c.r_cr = 2.f * (1.f - kr);
    c.b_cb = 2.f * (1.f - kb);
    c.g_cb = 2.f * (1.f - kb) * kb / kg;
    c.g_cr = 2.f * (1.f - kr) * kr / kg;
    return c;
}

namespace {

__device__ __forceinline__ uint8_t clamp_u8(float v) {
    return static_cast<uint8_t>(fminf(fmaxf(v + 0.5f, 0.f), 255.f));
}

// Thread (x, y) = one output pixel. Each 2x2 group of pixels shares one U,V
// pair (nearest chroma sample). 32 threads along x read 32 consecutive Y
// bytes and 16 UV pairs, so reads are coalesced.
__global__ void nv12_to_bgr_kernel(const uint8_t* __restrict__ yp, size_t y_pitch,
                                   const uint8_t* __restrict__ uvp, size_t uv_pitch, int width,
                                   int height, uint8_t* __restrict__ bgr, size_t bgr_pitch,
                                   YuvToRgb c) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    const float Y = (yp[y * y_pitch + x] - c.y_offset) * c.y_scale;
    const uint8_t* uv = uvp + (y >> 1) * uv_pitch + (x & ~1);  // U at even byte, V at odd
    const float Cb = (uv[0] - 128.f) * c.c_scale;
    const float Cr = (uv[1] - 128.f) * c.c_scale;

    uint8_t* out = bgr + y * bgr_pitch + x * 3;
    out[0] = clamp_u8(Y + c.b_cb * Cb);                 // B
    out[1] = clamp_u8(Y - c.g_cb * Cb - c.g_cr * Cr);   // G
    out[2] = clamp_u8(Y + c.r_cr * Cr);                 // R
}

}  // namespace

void launch_nv12_to_bgr(const uint8_t* y, size_t y_pitch, const uint8_t* uv, size_t uv_pitch,
                        int width, int height, uint8_t* bgr, size_t bgr_pitch,
                        const YuvToRgb& coef, cudaStream_t stream) {
    const dim3 block(32, 8);
    const dim3 grid(div_up(width, block.x), div_up(height, block.y));
    nv12_to_bgr_kernel<<<grid, block, 0, stream>>>(y, y_pitch, uv, uv_pitch, width, height, bgr,
                                                   bgr_pitch, coef);
    CUDA_CHECK_LAST();
}

}  // namespace sc
