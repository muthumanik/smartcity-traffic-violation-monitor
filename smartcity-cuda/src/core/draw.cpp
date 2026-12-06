#include "core/draw.hpp"

#include <opencv2/imgproc.hpp>

#include <cstdio>

#include "core/coco.hpp"

namespace sc {
namespace {

cv::Scalar light_color(LightState s) {
    switch (s) {
        case LightState::Red: return {0, 0, 255};
        case LightState::Yellow: return {0, 215, 255};
        case LightState::Green: return {0, 200, 0};
        default: return {160, 160, 160};
    }
}

}  // namespace

void draw_scene(cv::Mat& frame, const AppConfig& cfg, LightState light) {
    if (cfg.has_stop_line) {
        cv::line(frame, cfg.stop_a, cfg.stop_b, light_color(light), 3, cv::LINE_AA);
        cv::circle(frame, cfg.approach_point, 6, {255, 200, 0}, -1, cv::LINE_AA);
        cv::putText(frame, "approach", cfg.approach_point + cv::Point2f(8, -8),
                    cv::FONT_HERSHEY_SIMPLEX, 0.5, {255, 200, 0}, 1, cv::LINE_AA);
    }
    if (cfg.has_light_roi) {
        cv::rectangle(frame, cfg.light_roi, light_color(light), 2);
        cv::putText(frame, to_string(light), cfg.light_roi.tl() + cv::Point(0, -6),
                    cv::FONT_HERSHEY_SIMPLEX, 0.6, light_color(light), 2, cv::LINE_AA);
    }
}

void draw_tracks(cv::Mat& frame, const std::vector<Track>& tracks, int min_hits) {
    for (const auto& t : tracks) {
        if (t.missed != 0 || !t.confirmed(min_hits)) continue;
        const cv::Scalar color = t.violated ? cv::Scalar(0, 0, 255) : cv::Scalar(255, 160, 0);
        cv::rectangle(frame, t.box, color, t.violated ? 3 : 2);

        char label[96];
        std::snprintf(label, sizeof(label), "#%d %s %.2f%s", t.id, coco_name(t.class_id), t.score,
                      t.violated ? " VIOLATION" : "");
        int base = 0;
        const cv::Size ts = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &base);
        const cv::Point org(static_cast<int>(t.box.x), static_cast<int>(t.box.y) - 4);
        cv::rectangle(frame, org + cv::Point(0, -ts.height - 2), org + cv::Point(ts.width, base),
                      color, cv::FILLED);
        cv::putText(frame, label, org, cv::FONT_HERSHEY_SIMPLEX, 0.5, {255, 255, 255}, 1,
                    cv::LINE_AA);

        for (size_t i = 1; i < t.trail.size(); ++i)
            cv::line(frame, t.trail[i - 1], t.trail[i], color, 1, cv::LINE_AA);
    }
}

void draw_hud(cv::Mat& frame, const HudInfo& info) {
    const cv::Rect panel(10, 10, 330, 118);
    cv::Mat roi = frame(panel & cv::Rect(0, 0, frame.cols, frame.rows));
    roi *= 0.35;  // darken background for readability

    char buf[128];
    int y = 34;
    auto line = [&](const char* text, cv::Scalar c) {
        cv::putText(frame, text, {20, y}, cv::FONT_HERSHEY_SIMPLEX, 0.6, c, 1, cv::LINE_AA);
        y += 24;
    };
    std::snprintf(buf, sizeof(buf), "Frame %d | %.1f FPS | GPU %.2f ms", info.frame_index, info.fps,
                  info.gpu_ms);
    line(buf, {255, 255, 255});
    std::snprintf(buf, sizeof(buf), "Signal: %s", to_string(info.light));
    line(buf, light_color(info.light));
    std::snprintf(buf, sizeof(buf), "Stop-line crossings: %d", info.crossings);
    line(buf, {255, 255, 255});
    std::snprintf(buf, sizeof(buf), "Red-light violations: %d", info.violations);
    line(buf, {80, 80, 255});
}

}  // namespace sc
