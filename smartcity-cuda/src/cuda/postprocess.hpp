#pragma once
#include <cuda_runtime.h>

#include <vector>

#include "core/types.hpp"

namespace sc {

// GPU post-processing for YOLOv8 detection output [1, 4 + num_classes, num_anchors].
//
// Pipeline (all on one CUDA stream, no host sync until collect()):
//   1. decode kernel   - one thread per anchor: best class, threshold, box -> original coords,
//                        atomicAdd to append to a compact candidate list
//   2. CUB radix sort  - sort candidates by score (descending)
//   3. NMS mask kernel - 64x64 tiles in shared memory, each thread builds a
//                        64-bit "this box suppresses those boxes" bitmask
//   4. NMS reduce      - one block walks the sorted list and keeps boxes that
//                        are not suppressed by a higher-scoring kept box
//   5. async copy of the final boxes to pinned host memory
class YoloPostprocessor {
public:
    struct Params {
        float conf_threshold = 0.35f;
        float nms_threshold = 0.5f;
        bool agnostic_nms = true;
        std::vector<int> classes;  // empty = all classes
        int max_candidates = 1024; // max boxes going into NMS (multiple of 64)
        int max_output = 300;
    };

    YoloPostprocessor(int num_classes, int num_anchors, const Params& params);
    ~YoloPostprocessor();
    YoloPostprocessor(const YoloPostprocessor&) = delete;
    YoloPostprocessor& operator=(const YoloPostprocessor&) = delete;

    // Queue all work on `stream`. d_output = raw network output on the GPU.
    void enqueue(const float* d_output, const LetterboxInfo& lb, int src_w, int src_h,
                 cudaStream_t stream);

    // Call after the stream is synchronised. Returns the final detections.
    std::vector<Detection> collect() const;

private:
    int num_classes_;
    int num_anchors_;
    Params params_;
    int col_blocks_;

    Detection* d_candidates_ = nullptr;   // [max_candidates]
    int* d_candidate_count_ = nullptr;    // [1]
    float* d_keys_in_ = nullptr;          // scores
    float* d_keys_out_ = nullptr;
    int* d_vals_in_ = nullptr;            // candidate indices
    int* d_vals_out_ = nullptr;           // sorted order
    void* d_sort_temp_ = nullptr;
    size_t sort_temp_bytes_ = 0;
    unsigned long long* d_mask_ = nullptr;  // [max_candidates * col_blocks]
    Detection* d_final_ = nullptr;          // [max_output]
    int* d_final_count_ = nullptr;
    unsigned char* d_class_enabled_ = nullptr;  // [num_classes]

    Detection* h_final_ = nullptr;  // pinned host memory
    int* h_final_count_ = nullptr;
};

}  // namespace sc
