#include "core/config.hpp"

#include <opencv2/core/persistence.hpp>

namespace sc {
namespace {

template <typename T>
void read_if(const cv::FileNode& n, T& out) {
    if (!n.empty()) n >> out;
}

void read_bool(const cv::FileNode& n, bool& out) {
    if (!n.empty()) out = static_cast<int>(n) != 0;
}

std::vector<float> read_floats(const cv::FileNode& n) {
    std::vector<float> v;
    if (n.empty() || !n.isSeq()) return v;
    for (const auto& item : n) v.push_back(static_cast<float>(item.real()));
    return v;
}

}  // namespace

bool load_config(const std::string& path, AppConfig& cfg, std::string& error) {
    cv::FileStorage fs;
    try {
        if (!fs.open(path, cv::FileStorage::READ)) {
            error = "cannot open config file: " + path;
            return false;
        }
    } catch (const cv::Exception& e) {
        error = "cannot parse config file " + path + ": " + e.what();
        return false;
    }

    read_if(fs["video"], cfg.video);
    read_if(fs["output"], cfg.output);
    read_if(fs["violations_dir"], cfg.violations_dir);
    read_if(fs["onnx"], cfg.onnx);
    read_if(fs["engine"], cfg.engine);
    read_bool(fs["fp16"], cfg.fp16);
    read_if(fs["conf_threshold"], cfg.conf_threshold);
    read_if(fs["nms_threshold"], cfg.nms_threshold);
    read_bool(fs["agnostic_nms"], cfg.agnostic_nms);

    if (!fs["classes"].empty()) {
        cfg.classes.clear();
        for (const auto& c : fs["classes"]) cfg.classes.push_back(static_cast<int>(c));
    }

    auto line = read_floats(fs["stop_line"]);
    auto approach = read_floats(fs["approach_point"]);
    if (line.size() == 4 && approach.size() == 2) {
        cfg.stop_a = {line[0], line[1]};
        cfg.stop_b = {line[2], line[3]};
        cfg.approach_point = {approach[0], approach[1]};
        cfg.has_stop_line = true;
    }

    auto roi = read_floats(fs["traffic_light_roi"]);
    if (roi.size() == 4 && roi[2] > 0 && roi[3] > 0) {
        cfg.light_roi = cv::Rect(static_cast<int>(roi[0]), static_cast<int>(roi[1]),
                                 static_cast<int>(roi[2]), static_cast<int>(roi[3]));
        cfg.has_light_roi = true;
    }

    read_if(fs["light_min_saturation"], cfg.light_min_saturation);
    read_if(fs["light_min_value"], cfg.light_min_value);
    read_if(fs["light_min_lit_ratio"], cfg.light_min_lit_ratio);
    read_if(fs["light_smoothing_frames"], cfg.light_smoothing_frames);
    read_bool(fs["yellow_is_violation"], cfg.yellow_is_violation);
    read_if(fs["track_iou_threshold"], cfg.track_iou_threshold);
    read_if(fs["track_max_missed"], cfg.track_max_missed);
    read_if(fs["track_min_hits"], cfg.track_min_hits);
    return true;
}

bool save_config(const std::string& path, const AppConfig& cfg, std::string& error) {
    cv::FileStorage fs;
    if (!fs.open(path, cv::FileStorage::WRITE)) {
        error = "cannot write config file: " + path;
        return false;
    }
    fs << "video" << cfg.video;
    fs << "output" << cfg.output;
    fs << "violations_dir" << cfg.violations_dir;
    fs << "onnx" << cfg.onnx;
    fs << "engine" << cfg.engine;
    fs << "fp16" << static_cast<int>(cfg.fp16);
    fs << "conf_threshold" << cfg.conf_threshold;
    fs << "nms_threshold" << cfg.nms_threshold;
    fs << "agnostic_nms" << static_cast<int>(cfg.agnostic_nms);
    fs << "classes" << cfg.classes;
    if (cfg.has_stop_line) {
        fs << "stop_line" << std::vector<float>{cfg.stop_a.x, cfg.stop_a.y, cfg.stop_b.x, cfg.stop_b.y};
        fs << "approach_point" << std::vector<float>{cfg.approach_point.x, cfg.approach_point.y};
    }
    if (cfg.has_light_roi) {
        fs << "traffic_light_roi"
           << std::vector<int>{cfg.light_roi.x, cfg.light_roi.y, cfg.light_roi.width, cfg.light_roi.height};
    }
    fs << "light_min_saturation" << cfg.light_min_saturation;
    fs << "light_min_value" << cfg.light_min_value;
    fs << "light_min_lit_ratio" << cfg.light_min_lit_ratio;
    fs << "light_smoothing_frames" << cfg.light_smoothing_frames;
    fs << "yellow_is_violation" << static_cast<int>(cfg.yellow_is_violation);
    fs << "track_iou_threshold" << cfg.track_iou_threshold;
    fs << "track_max_missed" << cfg.track_max_missed;
    fs << "track_min_hits" << cfg.track_min_hits;
    return true;
}

}  // namespace sc
