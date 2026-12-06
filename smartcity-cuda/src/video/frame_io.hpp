#pragma once
// Video input / output behind one small interface, so main.cpp does not care
// whether GStreamer or OpenCV decodes and encodes the frames.
//
//   FrameSource : video file, RTSP / HTTP stream or camera  ->  BGR frames
//   FrameSink   : annotated BGR frames  ->  MP4 file / stream / display
//
// Frames are always packed BGR, 3 bytes per pixel. The caller owns the memory
// (in the app: two pinned host buffers), and gives its row stride in bytes.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace sc {

class FrameSource {
public:
    virtual ~FrameSource() = default;

    // Opens the source and reads its size and frame rate. Returns false on error.
    virtual bool open(const std::string& uri) = 0;

    virtual int width() const = 0;
    virtual int height() const = 0;
    virtual double fps() const = 0;  // 0 if the source does not say

    // Copies the next frame into dst (width*3 bytes per row, dst_stride bytes
    // between rows). pts_sec = presentation time in seconds, or -1 if unknown.
    // Returns false at end of stream or on error.
    virtual bool read(uint8_t* dst, size_t dst_stride, double& pts_sec) = 0;

    // Live mode: rewind a file to the start, or reconnect a network stream.
    virtual bool restart() = 0;

    // Frames that had to be copied once more on the CPU before reaching dst.
    virtual long extra_copies() const = 0;

    virtual std::string name() const = 0;
};

class FrameSink {
public:
    virtual ~FrameSink() = default;
    virtual bool open(const std::string& path, int width, int height, double fps) = 0;
    virtual bool write(const uint8_t* src, size_t src_stride) = 0;
    // Finishes the file (for MP4 this writes the index; without it the file
    // does not play). Safe to call twice.
    virtual void close() = 0;
    virtual std::string name() const = 0;
};

// Extra knobs for the GStreamer backend (ignored by OpenCV).
struct GstOptions {
    // Full custom ingest pipeline. Must end in "appsink name=sink" and deliver
    // video/x-raw,format=BGR. Empty = automatic (uridecodebin).
    std::string source_pipeline;
    // Custom egress chain placed after the appsrc, for example
    //   "videoconvert ! x264enc tune=zerolatency ! rtph264pay ! udpsink host=1.2.3.4 port=5000"
    //   "videoconvert ! autovideosink sync=false"
    // Empty = automatic: encode to the file given by --output.
    std::string sink_pipeline;
    // Encoder used by the automatic sink. Empty = first available of
    // x264enc, nvh264enc, openh264enc.
    std::string encoder;
};

enum class VideoBackend { GStreamer, OpenCV };

bool parse_backend(const std::string& s, VideoBackend& out);
const char* to_string(VideoBackend b);
bool gstreamer_available();  // compiled in?

std::unique_ptr<FrameSource> make_source(VideoBackend b, const GstOptions& opt);
std::unique_ptr<FrameSink> make_sink(VideoBackend b, const GstOptions& opt);

}  // namespace sc
