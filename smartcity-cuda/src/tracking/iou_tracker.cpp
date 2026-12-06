#include "tracking/iou_tracker.hpp"

#include <algorithm>
#include <tuple>

namespace sc {

float iou(const cv::Rect2f& a, const cv::Rect2f& b) {
    const float inter = (a & b).area();
    const float uni = a.area() + b.area() - inter;
    return uni > 0.f ? inter / uni : 0.f;
}

IouTracker::IouTracker(float iou_threshold, int max_missed, int min_hits, int trail_length)
    : iou_threshold_(iou_threshold),
      max_missed_(max_missed),
      min_hits_(min_hits),
      trail_length_(trail_length) {}

std::vector<Track>& IouTracker::update(const std::vector<Detection>& detections) {
    std::vector<cv::Rect2f> det_boxes;
    det_boxes.reserve(detections.size());
    for (const auto& d : detections) det_boxes.emplace_back(d.x1, d.y1, d.x2 - d.x1, d.y2 - d.y1);

    // All (iou, track, det) candidate pairs above threshold, best first.
    std::vector<std::tuple<float, int, int>> pairs;
    for (int t = 0; t < static_cast<int>(tracks_.size()); ++t) {
        for (int d = 0; d < static_cast<int>(det_boxes.size()); ++d) {
            const float v = iou(tracks_[t].box, det_boxes[d]);
            if (v >= iou_threshold_) pairs.emplace_back(v, t, d);
        }
    }
    std::sort(pairs.begin(), pairs.end(),
              [](const auto& a, const auto& b) { return std::get<0>(a) > std::get<0>(b); });

    std::vector<bool> track_used(tracks_.size(), false), det_used(det_boxes.size(), false);
    for (const auto& [v, t, d] : pairs) {
        if (track_used[t] || det_used[d]) continue;
        track_used[t] = det_used[d] = true;
        Track& tr = tracks_[t];
        tr.box = det_boxes[d];
        tr.class_id = detections[d].class_id;
        tr.score = detections[d].score;
        tr.hits++;
        tr.missed = 0;
    }

    for (size_t t = 0; t < tracks_.size(); ++t) {
        tracks_[t].age++;
        if (!track_used[t]) tracks_[t].missed++;
    }

    // New tracks for unmatched detections.
    for (size_t d = 0; d < det_boxes.size(); ++d) {
        if (det_used[d]) continue;
        Track tr;
        tr.id = next_id_++;
        tr.box = det_boxes[d];
        tr.class_id = detections[d].class_id;
        tr.score = detections[d].score;
        tr.hits = 1;
        tracks_.push_back(tr);
    }

    // Drop tracks that have been lost for too long.
    tracks_.erase(std::remove_if(tracks_.begin(), tracks_.end(),
                                 [this](const Track& t) { return t.missed > max_missed_; }),
                  tracks_.end());

    for (auto& t : tracks_) {
        if (t.missed == 0) {
            t.trail.push_back(t.anchor());
            if (static_cast<int>(t.trail.size()) > trail_length_) t.trail.pop_front();
        }
    }
    return tracks_;
}

}  // namespace sc
