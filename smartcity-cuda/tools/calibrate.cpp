// Scene calibration tool (CPU only - builds on macOS without CUDA).
//
// Interactive (needs a display, e.g. your Mac):
//   calibrate --video junction.mp4 --config configs/junction.yaml [--frame 120]
//     1. click the two ends of the stop line
//     2. click one point on the APPROACH side (where cars wait at red)
//     3. drag a box around the traffic signal head, press ENTER
//   The scene values are written into the config (other settings are kept).
//
// Headless check (no display, e.g. Kaggle):
//   calibrate --check --video junction.mp4 --config configs/junction.yaml --out preview.png
//   Draws the configured line / ROI on a frame so you can verify it.

#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "core/config.hpp"
#include "core/draw.hpp"

namespace {

struct ClickState {
    std::vector<cv::Point2f> points;
};

void on_mouse(int event, int x, int y, int, void* user) {
    auto* st = static_cast<ClickState*>(user);
    if (event == cv::EVENT_LBUTTONDOWN && st->points.size() < 3)
        st->points.emplace_back(static_cast<float>(x), static_cast<float>(y));
}

bool grab_frame(const std::string& video, int index, cv::Mat& out) {
    cv::VideoCapture cap(video);
    if (!cap.isOpened()) return false;
    if (index > 0) cap.set(cv::CAP_PROP_POS_FRAMES, index);
    return cap.read(out) && !out.empty();
}

}  // namespace

int main(int argc, char** argv) {
    std::string video, config, out = "preview.png";
    int frame_index = 0;
    bool check = false;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        if (k == "--video" && i + 1 < argc) video = argv[++i];
        else if (k == "--config" && i + 1 < argc) config = argv[++i];
        else if (k == "--frame" && i + 1 < argc) frame_index = std::stoi(argv[++i]);
        else if (k == "--out" && i + 1 < argc) out = argv[++i];
        else if (k == "--check") check = true;
        else {
            std::cerr << "Usage: calibrate --config <file.yaml> [--video <path>] [--frame N]"
                         " [--check --out preview.png]\n";
            return 1;
        }
    }
    if (config.empty()) {
        std::cerr << "--config is required\n";
        return 1;
    }

    sc::AppConfig cfg;
    std::string err;
    const bool existing = std::ifstream(config).good();
    if (existing && !sc::load_config(config, cfg, err)) {
        std::cerr << err << "\n";
        return 1;
    }
    if (!video.empty()) cfg.video = video;

    cv::Mat frame;
    if (!grab_frame(cfg.video, frame_index, frame)) {
        std::cerr << "cannot read frame " << frame_index << " from '" << cfg.video << "'\n";
        return 1;
    }

    if (check) {
        sc::draw_scene(frame, cfg, sc::LightState::Unknown);
        cv::imwrite(out, frame);
        std::cout << "wrote " << out << " (" << frame.cols << "x" << frame.rows << ")\n";
        return 0;
    }

    const std::string win = "calibrate";
    cv::namedWindow(win, cv::WINDOW_NORMAL);
    ClickState st;
    cv::setMouseCallback(win, on_mouse, &st);
    std::cout << "Click: (1) stop line start, (2) stop line end, (3) a point on the approach side.\n"
                 "Keys: r = reset, ENTER = continue, ESC = quit\n";

    while (true) {
        cv::Mat view = frame.clone();
        for (size_t i = 0; i < st.points.size(); ++i)
            cv::circle(view, st.points[i], 6, i < 2 ? cv::Scalar(0, 0, 255) : cv::Scalar(255, 200, 0),
                       -1, cv::LINE_AA);
        if (st.points.size() >= 2) cv::line(view, st.points[0], st.points[1], {0, 0, 255}, 3, cv::LINE_AA);
        cv::imshow(win, view);
        const int key = cv::waitKey(20);
        if (key == 27) return 0;
        if (key == 'r') st.points.clear();
        if ((key == 13 || key == 10) && st.points.size() == 3) break;
    }
    cfg.stop_a = st.points[0];
    cfg.stop_b = st.points[1];
    cfg.approach_point = st.points[2];
    cfg.has_stop_line = true;

    std::cout << "Now drag a box around the traffic signal head and press ENTER "
                 "(ESC or c to skip).\n";
    const cv::Rect roi = cv::selectROI(win, frame, false, false);
    if (roi.area() > 0) {
        cfg.light_roi = roi;
        cfg.has_light_roi = true;
    }
    cv::destroyAllWindows();

    if (!sc::save_config(config, cfg, err)) {
        std::cerr << err << "\n";
        return 1;
    }
    std::cout << "saved " << config << "\n"
              << "  stop_line      : " << cfg.stop_a << " -> " << cfg.stop_b << "\n"
              << "  approach_point : " << cfg.approach_point << "\n"
              << "  light_roi      : " << cfg.light_roi << "\n";
    return 0;
}
