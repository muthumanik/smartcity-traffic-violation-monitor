// OpenCV backend: the original cv::VideoCapture / cv::VideoWriter code, kept as
// a fallback and as the "before" side of the GStreamer comparison.

#include <opencv2/videoio.hpp>

#include <chrono>
#include <iostream>
#include <thread>

#include "video/frame_io.hpp"
#include "video/opencv_io.hpp"

namespace sc {

namespace {
bool is_stream(const std::string& s) { return s.find("://") != std::string::npos; }
}  // namespace

bool OpenCvFrameSource::open(const std::string& uri) {
    uri_ = uri;
    cap_.open(uri);
    if (!cap_.isOpened()) {
        std::cerr << "[opencv] cannot open " << uri << "\n";
        return false;
    }
    width_ = static_cast<int>(cap_.get(cv::CAP_PROP_FRAME_WIDTH));
    height_ = static_cast<int>(cap_.get(cv::CAP_PROP_FRAME_HEIGHT));
    fps_ = cap_.get(cv::CAP_PROP_FPS);
    return width_ > 0 && height_ > 0;
}

// Decodes straight into the caller's (pinned) buffer when OpenCV allows it;
// otherwise copies once and counts it.
bool OpenCvFrameSource::read(uint8_t* dst, size_t dst_stride, double& pts_sec) {
    cv::Mat target(height_, width_, CV_8UC3, dst, dst_stride);
    cv::Mat view = target;
    if (!cap_.read(view) || view.empty()) return false;
    if (view.data != target.data) {
        if (view.size() != target.size() || view.type() != target.type()) return false;
        view.copyTo(target);
        ++extra_copies_;
    }
    const double ms = cap_.get(cv::CAP_PROP_POS_MSEC);
    pts_sec = ms >= 0 ? ms / 1000.0 : -1.0;
    return true;
}

bool OpenCvFrameSource::restart() {
    if (is_stream(uri_)) {
        cap_.release();
        std::this_thread::sleep_for(std::chrono::seconds(2));
        return cap_.open(uri_);
    }
    return cap_.set(cv::CAP_PROP_POS_FRAMES, 0);
}

bool OpenCvFrameSink::open(const std::string& path, int width, int height, double fps) {
    width_ = width;
    height_ = height;
    writer_.open(path, cv::VideoWriter::fourcc('m', 'p', '4', 'v'), fps, cv::Size(width, height));
    if (!writer_.isOpened()) std::cerr << "[opencv] cannot open output " << path << "\n";
    return writer_.isOpened();
}

bool OpenCvFrameSink::write(const uint8_t* src, size_t src_stride) {
    if (!writer_.isOpened()) return false;
    const cv::Mat frame(height_, width_, CV_8UC3, const_cast<uint8_t*>(src), src_stride);
    writer_.write(frame);
    return true;
}

void OpenCvFrameSink::close() { writer_.release(); }

}  // namespace sc
