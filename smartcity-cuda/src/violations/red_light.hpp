#pragma once
#include <opencv2/core.hpp>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "core/types.hpp"
#include "tracking/iou_tracker.hpp"

namespace sc {

struct ViolationEvent {
    int track_id;
    int class_id;
    int frame_index;
    double time_sec;
    cv::Rect2f box;
    LightState light;
};

// Watches a virtual stop line. A vehicle "crosses" when its anchor point
// moves from the approach side to the far side of the line (and is within
// the line's length). Crossing while the light is RED is a violation.
class StopLineMonitor {
public:
    StopLineMonitor(cv::Point2f a, cv::Point2f b, cv::Point2f approach_point,
                    float segment_margin = 0.05f);

    // +1 = approach side, -1 = past the line, 0 = exactly on the line.
    int side(cv::Point2f p) const;
    // True if p projects onto the line segment (with a small margin).
    bool within_segment(cv::Point2f p) const;

    // Call once per frame after the tracker. Marks violating tracks and
    // returns the new violations of this frame.
    std::vector<ViolationEvent> update(std::vector<Track>& tracks, int min_hits, LightState light,
                                       bool yellow_is_violation, int frame_index, double time_sec);

    int total_crossings() const { return total_crossings_; }
    int total_violations() const { return total_violations_; }
    cv::Point2f a() const { return a_; }
    cv::Point2f b() const { return b_; }

private:
    cv::Point2f a_, b_;
    float approach_sign_;
    float margin_;
    std::unordered_map<int, int> last_side_;  // track id -> last non-zero side
    std::unordered_set<int> crossed_;         // track ids that already crossed
    int total_crossings_ = 0;
    int total_violations_ = 0;
};

}  // namespace sc
