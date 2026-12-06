#pragma once
// Plain data types shared by the CUDA kernels and the C++ host code.
// Keep this header free of OpenCV / STL so it can be included from .cu files
// and used inside device code.

namespace sc {

// One detected object in ORIGINAL video-frame pixel coordinates.
struct Detection {
    float x1, y1, x2, y2;  // top-left and bottom-right corners
    float score;           // class confidence (0..1)
    int class_id;          // COCO class id (2 = car, 3 = motorcycle, ...)
};

// Result of the letterbox resize: how the original frame was placed inside
// the square network input. Needed to map boxes back to the original frame.
struct LetterboxInfo {
    float scale;   // network_pixels / original_pixels
    int pad_x;     // left padding in network pixels
    int pad_y;     // top padding in network pixels
    int new_w;     // resized image width inside the network input
    int new_h;     // resized image height inside the network input
    int dst_w;     // network input width  (e.g. 640)
    int dst_h;     // network input height (e.g. 640)
};

enum class LightState : int { Unknown = 0, Red = 1, Yellow = 2, Green = 3 };

inline const char* to_string(LightState s) {
    switch (s) {
        case LightState::Red: return "RED";
        case LightState::Yellow: return "YELLOW";
        case LightState::Green: return "GREEN";
        default: return "UNKNOWN";
    }
}

}  // namespace sc
