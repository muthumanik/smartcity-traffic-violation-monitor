#pragma once
#include <opencv2/core.hpp>
#include <string>
#include <vector>

#include "core/config.hpp"
#include "core/types.hpp"
#include "tracking/iou_tracker.hpp"

namespace sc {

// Draws stop line, approach point and traffic-light ROI. Used by the main app
// and by the calibration tool to preview a config.
void draw_scene(cv::Mat& frame, const AppConfig& cfg, LightState light);

void draw_tracks(cv::Mat& frame, const std::vector<Track>& tracks, int min_hits);

struct HudInfo {
    double fps = 0.0;
    double gpu_ms = 0.0;
    LightState light = LightState::Unknown;
    int crossings = 0;
    int violations = 0;
    int frame_index = 0;
};
void draw_hud(cv::Mat& frame, const HudInfo& info);

}  // namespace sc
