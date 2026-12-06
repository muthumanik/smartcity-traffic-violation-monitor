#pragma once
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <deque>

#include "core/types.hpp"

namespace sc {

// Classifies the colour of a traffic signal inside a fixed ROI of the frame.
//
// GPU part: one thread per ROI pixel converts BGR -> HSV and votes
// red / yellow / green if the pixel is bright and saturated ("lit").
// Votes are counted with warp intrinsics (__ballot_sync + __popc), then one
// shared-memory atomic per warp and one global atomic per block - instead of
// one global atomic per pixel.
//
// CPU part: picks the colour with most lit pixels and smooths it over the
// last N frames (majority vote) to ignore flicker and compression noise.
class LightStateClassifier {
public:
    struct Params {
        int roi_x = 0, roi_y = 0, roi_w = 0, roi_h = 0;
        float min_saturation = 0.35f;
        float min_value = 0.45f;
        float min_lit_ratio = 0.02f;
        int smoothing_frames = 5;
    };

    explicit LightStateClassifier(const Params& p);
    ~LightStateClassifier();
    LightStateClassifier(const LightStateClassifier&) = delete;
    LightStateClassifier& operator=(const LightStateClassifier&) = delete;

    // ROI is clamped to the frame size.
    void enqueue(const uint8_t* d_frame, int frame_w, int frame_h, size_t pitch,
                 cudaStream_t stream);

    // After stream sync: returns the smoothed state for this frame.
    LightState update();

    // Raw counts of the last frame: [red, yellow, green, total].
    const unsigned int* last_counts() const { return h_counts_; }

private:
    Params p_;
    unsigned int* d_counts_ = nullptr;  // [4]
    unsigned int* h_counts_ = nullptr;  // pinned [4]
    std::deque<LightState> history_;
};

}  // namespace sc
