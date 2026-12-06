#pragma once
#include <opencv2/core.hpp>
#include <deque>
#include <vector>

#include "core/types.hpp"

namespace sc {

struct Track {
    int id = -1;
    cv::Rect2f box;
    int class_id = -1;
    float score = 0.f;
    int hits = 0;     // frames this track was matched
    int missed = 0;   // consecutive frames without a match
    int age = 0;      // frames since creation
    bool violated = false;
    std::deque<cv::Point2f> trail;  // recent anchor points (for drawing)

    bool confirmed(int min_hits) const { return hits >= min_hits; }
    // Reference point used for line crossing: bottom-centre of the box
    // (where the vehicle touches the road).
    cv::Point2f anchor() const { return {box.x + box.width * 0.5f, box.y + box.height}; }
};

// Simple IoU tracker: greedy matching of detections to existing tracks by
// highest IoU. Good enough for a fixed traffic camera at 25-30 FPS.
// (Planned upgrade: ByteTrack with a Kalman filter.)
class IouTracker {
public:
    IouTracker(float iou_threshold = 0.3f, int max_missed = 15, int min_hits = 2,
               int trail_length = 30);

    // Updates tracks with this frame's detections and returns all live tracks.
    std::vector<Track>& update(const std::vector<Detection>& detections);

    std::vector<Track>& tracks() { return tracks_; }
    // Drops all tracks (e.g. when a looped video restarts). IDs keep counting up,
    // so a new vehicle never reuses an old vehicle's ID.
    void reset() { tracks_.clear(); }
    int min_hits() const { return min_hits_; }

private:
    float iou_threshold_;
    int max_missed_;
    int min_hits_;
    int trail_length_;
    int next_id_ = 1;
    std::vector<Track> tracks_;
};

float iou(const cv::Rect2f& a, const cv::Rect2f& b);

}  // namespace sc
