#pragma once
#include <opencv2/core.hpp>
#include <string>
#include <vector>

namespace sc {

// All settings for one camera / one junction. Loaded from a YAML file
// (OpenCV FileStorage format) so the same binary works for any video.
// All coordinates are in ORIGINAL video pixels.
struct AppConfig {
    // --- input / output ---
    std::string video;                    // input video path (later: RTSP URL)
    std::string output = "output.mp4";    // annotated output video ("" = none)
    std::string violations_dir = "violations";  // snapshots + CSV log

    // --- model ---
    std::string onnx = "models/yolov8n.onnx";
    std::string engine = "models/yolov8n_fp16.engine";
    bool fp16 = true;
    float conf_threshold = 0.35f;
    float nms_threshold = 0.50f;
    bool agnostic_nms = true;  // one box per object even if car/truck both fire
    std::vector<int> classes = {1, 2, 3, 5, 7};  // bicycle, car, motorcycle, bus, truck

    // --- scene geometry ---
    bool has_stop_line = false;
    cv::Point2f stop_a, stop_b;   // two ends of the stop line
    cv::Point2f approach_point;   // any point on the side where vehicles wait

    bool has_light_roi = false;
    cv::Rect light_roi;           // box around the traffic signal head

    // --- traffic light colour classifier ---
    float light_min_saturation = 0.35f;  // 0..1
    float light_min_value = 0.45f;       // 0..1 (brightness)
    float light_min_lit_ratio = 0.02f;   // fraction of ROI pixels that must be "lit"
    int light_smoothing_frames = 5;      // majority vote over N frames

    // --- rules ---
    bool yellow_is_violation = false;

    // --- tracker ---
    float track_iou_threshold = 0.30f;
    int track_max_missed = 15;
    int track_min_hits = 2;
};

// Returns false and fills `error` if the file cannot be read.
bool load_config(const std::string& path, AppConfig& cfg, std::string& error);

// Writes the scene part (stop line, approach point, light ROI) plus the rest.
bool save_config(const std::string& path, const AppConfig& cfg, std::string& error);

}  // namespace sc
