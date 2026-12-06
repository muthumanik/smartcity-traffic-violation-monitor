#pragma once
// NV12 (what NVDEC produces) -> packed BGR, on the GPU.
//
// NV12 layout for a W x H frame:
//   plane 0 (Y) : H rows of W bytes          (brightness, one per pixel)
//   plane 1 (UV): H/2 rows of W bytes, U V U V ...  (colour, one pair per 2x2 pixels)
// Each plane has its own row pitch (bytes between rows), given by the decoder.

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace sc {

// Coefficients for Y'CbCr -> R'G'B' (8 bit), computed once on the host.
struct YuvToRgb {
    float y_offset;   // 16 for limited ("TV") range, 0 for full range
    float y_scale;    // 255/219 limited, 1 full
    float c_scale;    // 255/224 limited, 1 full
    float r_cr;       // R = Y + r_cr * Cr
    float g_cb, g_cr; // G = Y - g_cb * Cb - g_cr * Cr
    float b_cb;       // B = Y + b_cb * Cb
};

// kr, kb: luma weights of the colour matrix (BT.709: 0.2126, 0.0722; BT.601: 0.299, 0.114).
YuvToRgb make_yuv_to_rgb(float kr, float kb, bool full_range);

// One thread per output pixel. y/uv are device pointers (from NVDEC); bgr is our
// pitched frame buffer (d_frame), so every later kernel works unchanged.
void launch_nv12_to_bgr(const uint8_t* y, size_t y_pitch, const uint8_t* uv, size_t uv_pitch,
                        int width, int height, uint8_t* bgr, size_t bgr_pitch,
                        const YuvToRgb& coef, cudaStream_t stream);

}  // namespace sc
