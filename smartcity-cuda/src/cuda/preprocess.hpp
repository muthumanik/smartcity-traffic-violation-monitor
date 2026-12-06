#pragma once
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "core/types.hpp"

namespace sc {

// Letterbox geometry (same idea as Ultralytics): keep aspect ratio, scale to
// fit inside dst_w x dst_h, centre it and pad the rest.
LetterboxInfo compute_letterbox(int src_w, int src_h, int dst_w, int dst_h);

// ONE fused kernel that does everything YOLO needs from a raw video frame:
//   letterbox resize (bilinear) + padding (114) + BGR->RGB + /255 + HWC->CHW
// Input : 8-bit BGR interleaved image on the GPU (row pitch in bytes).
// Output: float32 planar RGB tensor [3, dst_h, dst_w] on the GPU.
// Doing this in one pass reads every source pixel once and writes every
// output value once - instead of 5 separate OpenCV passes over memory.
void launch_preprocess(const uint8_t* d_src, int src_w, int src_h, size_t src_pitch,
                       float* d_dst, const LetterboxInfo& lb, cudaStream_t stream);

}  // namespace sc
