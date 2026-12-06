#pragma once
#include <opencv2/videoio.hpp>

#include "video/frame_io.hpp"

namespace sc {

class OpenCvFrameSource : public FrameSource {
public:
    bool open(const std::string& uri) override;
    int width() const override { return width_; }
    int height() const override { return height_; }
    double fps() const override { return fps_; }
    bool read(uint8_t* dst, size_t dst_stride, double& pts_sec) override;
    bool restart() override;
    long extra_copies() const override { return extra_copies_; }
    std::string name() const override { return "opencv"; }

private:
    cv::VideoCapture cap_;
    std::string uri_;
    int width_ = 0, height_ = 0;
    double fps_ = 0;
    long extra_copies_ = 0;
};

class OpenCvFrameSink : public FrameSink {
public:
    bool open(const std::string& path, int width, int height, double fps) override;
    bool write(const uint8_t* src, size_t src_stride) override;
    void close() override;
    std::string name() const override { return "opencv (mp4v)"; }

private:
    cv::VideoWriter writer_;
    int width_ = 0, height_ = 0;
};

}  // namespace sc
