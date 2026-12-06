#include "violations/red_light.hpp"

#include <cmath>

namespace sc {
namespace {

float cross2(cv::Point2f u, cv::Point2f v) { return u.x * v.y - u.y * v.x; }

int sign_of(float v) { return (v > 0.f) - (v < 0.f); }

}  // namespace

StopLineMonitor::StopLineMonitor(cv::Point2f a, cv::Point2f b, cv::Point2f approach_point,
                                 float segment_margin)
    : a_(a), b_(b), margin_(segment_margin) {
    const float s = cross2(b_ - a_, approach_point - a_);
    approach_sign_ = s >= 0.f ? 1.f : -1.f;
}

int StopLineMonitor::side(cv::Point2f p) const {
    return sign_of(cross2(b_ - a_, p - a_) * approach_sign_);
}

bool StopLineMonitor::within_segment(cv::Point2f p) const {
    const cv::Point2f d = b_ - a_;
    const float len2 = d.dot(d);
    if (len2 <= 0.f) return false;
    const float t = (p - a_).dot(d) / len2;
    return t >= -margin_ && t <= 1.f + margin_;
}

std::vector<ViolationEvent> StopLineMonitor::update(std::vector<Track>& tracks, int min_hits,
                                                    LightState light, bool yellow_is_violation,
                                                    int frame_index, double time_sec) {
    std::vector<ViolationEvent> events;
    std::unordered_set<int> alive;

    for (auto& t : tracks) {
        alive.insert(t.id);
        if (t.missed != 0 || !t.confirmed(min_hits)) continue;

        const cv::Point2f p = t.anchor();
        const int s = side(p);
        if (s == 0) continue;

        auto it = last_side_.find(t.id);
        const bool crossed_now = it != last_side_.end() && it->second == +1 && s == -1 &&
                                 within_segment(p) && crossed_.count(t.id) == 0;
        last_side_[t.id] = s;
        if (!crossed_now) continue;

        crossed_.insert(t.id);
        total_crossings_++;
        const bool red = light == LightState::Red ||
                         (yellow_is_violation && light == LightState::Yellow);
        if (red) {
            t.violated = true;
            total_violations_++;
            events.push_back({t.id, t.class_id, frame_index, time_sec, t.box, light});
        }
    }

    // Forget tracks that no longer exist.
    for (auto it = last_side_.begin(); it != last_side_.end();) {
        if (alive.count(it->first) == 0) {
            crossed_.erase(it->first);
            it = last_side_.erase(it);
        } else {
            ++it;
        }
    }
    return events;
}

}  // namespace sc
