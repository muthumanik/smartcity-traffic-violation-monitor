#include "video/frame_io.hpp"

#include <iostream>

#include "video/opencv_io.hpp"
#ifdef SC_HAVE_GSTREAMER
#include "video/gst_io.hpp"
#endif

namespace sc {

bool parse_backend(const std::string& s, VideoBackend& out) {
    if (s == "gst" || s == "gstreamer") out = VideoBackend::GStreamer;
    else if (s == "opencv" || s == "cv") out = VideoBackend::OpenCV;
    else return false;
    return true;
}

const char* to_string(VideoBackend b) {
    return b == VideoBackend::GStreamer ? "gstreamer" : "opencv";
}

bool gstreamer_available() {
#ifdef SC_HAVE_GSTREAMER
    return true;
#else
    return false;
#endif
}

std::unique_ptr<FrameSource> make_source(VideoBackend b, const GstOptions& opt) {
    if (b == VideoBackend::OpenCV) return std::make_unique<OpenCvFrameSource>();
#ifdef SC_HAVE_GSTREAMER
    return make_gst_source(opt);
#else
    (void)opt;
    std::cerr << "this build has no GStreamer support (configure with -DSC_WITH_GSTREAMER=ON)\n";
    return nullptr;
#endif
}

std::unique_ptr<FrameSink> make_sink(VideoBackend b, const GstOptions& opt) {
    if (b == VideoBackend::OpenCV) return std::make_unique<OpenCvFrameSink>();
#ifdef SC_HAVE_GSTREAMER
    return make_gst_sink(opt);
#else
    (void)opt;
    std::cerr << "this build has no GStreamer support (configure with -DSC_WITH_GSTREAMER=ON)\n";
    return nullptr;
#endif
}

}  // namespace sc
