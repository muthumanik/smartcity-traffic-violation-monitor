// Step 1 playground: see the tracker and the stop-line rule work, frame by frame.
// CPU only - runs on macOS. Uses the REAL project code (IouTracker, StopLineMonitor).
//
//   ./build/step1_playground            text output only
//   ./build/step1_playground --show     also animate in a window (press any key = next frame)
//   ./build/step1_playground --auto     animate automatically
//
// Scene (640 x 480 image):
//   stop line from (80, 240) to (480, 240), cars wait BELOW it and drive UP.
//   Traffic light: GREEN for frames 0-11, RED from frame 12.
//   Car A  : drives up, crosses the line while RED          -> VIOLATION
//   Car B  : drives up, crosses the line while GREEN        -> legal crossing
//   Car C  : drives up far right, outside the line's length -> ignored
//   Ghost  : a false detection that appears for ONE frame   -> never confirmed
//   Car A is also "hidden" (not detected) in frame 6. Watch what happens to its
//   ID in frame 7 - it shows a real limitation of a pure IoU tracker.

#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

#include <cstdio>
#include <string>
#include <vector>

#include "core/types.hpp"
#include "tracking/iou_tracker.hpp"
#include "violations/red_light.hpp"

namespace {

sc::Detection box(float x, float y, float w, float h) { return {x, y, x + w, y + h, 0.9f, 2}; }

const char* side_name(int s) { return s > 0 ? "before" : (s < 0 ? "PAST" : "on-line"); }

}  // namespace

int main(int argc, char** argv) {
    bool show = false, autoplay = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--show") show = true;
        if (a == "--auto") show = autoplay = true;
    }

    const cv::Point2f line_a(80, 240), line_b(480, 240), approach(280, 400);
    sc::StopLineMonitor monitor(line_a, line_b, approach);
    sc::IouTracker tracker(/*iou_threshold=*/0.3f, /*max_missed=*/5, /*min_hits=*/2);

    const int kFrames = 24;
    for (int f = 0; f < kFrames; ++f) {
        const sc::LightState light = f < 12 ? sc::LightState::Green : sc::LightState::Red;

        // ---- fake "YOLO" detections for this frame (x, y, width, height)
        std::vector<sc::Detection> dets;
        if (f >= 4 && f != 6) dets.push_back(box(150, 300 - (f - 4) * 12.f, 50, 40));  // Car A
        if (f < 14) dets.push_back(box(300, 330 - f * 12.f, 50, 40));                   // Car B
        dets.push_back(box(540, 330 - f * 12.f, 50, 40));                               // Car C
        if (f == 9) dets.push_back(box(400, 60, 40, 30));                               // Ghost

        // ---- the real project logic
        std::vector<sc::Track>& tracks = tracker.update(dets);
        const auto events = monitor.update(tracks, tracker.min_hits(), light,
                                           /*yellow_is_violation=*/false, f, f / 25.0);

        // ---- print what happened
        std::printf("\n=== frame %2d | light %-6s | detections %zu ===\n", f, sc::to_string(light),
                    dets.size());
        for (const auto& t : tracks) {
            const cv::Point2f p = t.anchor();
            const int s = monitor.side(p);
            std::printf("  track #%d  anchor(%5.1f,%5.1f)  side=%-7s inSegment=%-3s hits=%2d "
                        "missed=%d %s%s\n",
                        t.id, p.x, p.y, side_name(s), monitor.within_segment(p) ? "yes" : "no",
                        t.hits, t.missed, t.confirmed(tracker.min_hits()) ? "" : "(not confirmed)",
                        t.violated ? "  <-- VIOLATOR" : "");
        }
        for (const auto& e : events)
            std::printf("  >>> VIOLATION: track #%d crossed the stop line on %s\n", e.track_id,
                        sc::to_string(e.light));

        // ---- optional animation
        if (show) {
            cv::Mat img(480, 640, CV_8UC3, cv::Scalar(40, 40, 40));
            const cv::Scalar lc = light == sc::LightState::Red ? cv::Scalar(0, 0, 255)
                                                               : cv::Scalar(0, 200, 0);
            cv::line(img, line_a, line_b, lc, 3);
            cv::circle(img, approach, 5, {255, 200, 0}, -1);
            cv::putText(img, "approach side", approach + cv::Point2f(8, 4),
                        cv::FONT_HERSHEY_SIMPLEX, 0.45, {255, 200, 0}, 1);
            cv::circle(img, {600, 40}, 18, lc, -1);
            for (const auto& d : dets)
                cv::rectangle(img, cv::Rect2f(d.x1, d.y1, d.x2 - d.x1, d.y2 - d.y1), {90, 90, 90}, 1);
            for (const auto& t : tracks) {
                if (t.missed != 0) continue;
                const bool ok = t.confirmed(tracker.min_hits());
                const cv::Scalar c = t.violated ? cv::Scalar(0, 0, 255)
                                                : (ok ? cv::Scalar(255, 160, 0) : cv::Scalar(120, 120, 120));
                cv::rectangle(img, t.box, c, 2);
                cv::circle(img, t.anchor(), 4, c, -1);
                cv::putText(img, "#" + std::to_string(t.id), t.box.tl() + cv::Point2f(2, -4),
                            cv::FONT_HERSHEY_SIMPLEX, 0.5, c, 1);
                for (size_t i = 1; i < t.trail.size(); ++i)
                    cv::line(img, t.trail[i - 1], t.trail[i], c, 1);
            }
            char hud[128];
            std::snprintf(hud, sizeof(hud), "frame %d  crossings %d  violations %d", f,
                          monitor.total_crossings(), monitor.total_violations());
            cv::putText(img, hud, {10, 25}, cv::FONT_HERSHEY_SIMPLEX, 0.6, {255, 255, 255}, 1);
            cv::imshow("step1 playground", img);
            const int key = cv::waitKey(autoplay ? 300 : 0);
            if (key == 27) break;  // ESC
        }
    }

    std::printf("\nSUMMARY: crossings = %d, violations = %d\n", monitor.total_crossings(),
                monitor.total_violations());
    if (show) {
        std::printf("Press any key in the window to close.\n");
        cv::waitKey(0);
    }
    return 0;
}
