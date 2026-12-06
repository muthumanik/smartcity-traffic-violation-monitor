#pragma once
// GStreamer implementations of FrameSource / FrameSink (see gst_io.cpp).
// Kept behind factory functions so no GStreamer header leaks into the app.
#include <memory>

#include "video/frame_io.hpp"

namespace sc {
std::unique_ptr<FrameSource> make_gst_source(const GstOptions& opt);
std::unique_ptr<FrameSink> make_gst_sink(const GstOptions& opt);
}  // namespace sc
