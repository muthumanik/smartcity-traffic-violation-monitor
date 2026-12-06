// GStreamer backend.
//
// Ingest (default):
//   uridecodebin uri=<file or rtsp/http URI> ! videoconvert ! video/x-raw,format=BGR ! appsink name=sink
//   Decoding runs in GStreamer's own streaming threads; read() only waits for
//   the next decoded sample and copies it (honouring GStreamer's row stride)
//   into the caller's pinned buffer.
//
// Egress (default):
//   appsrc name=src caps=BGR,WxH,fps ! videoconvert ! x264enc ! h264parse ! mp4mux ! filesink
//   write() copies the frame into a new GstBuffer with a timestamp and returns;
//   conversion + encoding run in GStreamer threads, overlapping the next frame.
//
// Both ends accept a user-written pipeline (--gst-source / --gst-sink), for
// example NVDEC/NVENC elements, an RTSP camera with custom latency, or
// streaming the result over UDP instead of writing a file.

#include <gst/app/gstappsink.h>
#include <gst/app/gstappsrc.h>
#include <gst/gst.h>
#include <gst/video/video.h>

#include <chrono>
#include <cstring>
#include <iostream>
#include <mutex>
#include <thread>
#include <utility>

#include "video/frame_io.hpp"
#include "video/gst_io.hpp"

namespace sc {

namespace {

void ensure_gst_init() {
    static std::once_flag once;
    std::call_once(once, [] { gst_init(nullptr, nullptr); });
}

bool starts_with(const std::string& s, const char* p) { return s.rfind(p, 0) == 0; }
bool ends_with(const std::string& s, const std::string& suf) {
    return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}
bool has_scheme(const std::string& s) { return s.find("://") != std::string::npos; }

// Sources that never end and must not build up latency: drop old frames.
bool is_live_uri(const std::string& s) {
    return starts_with(s, "rtsp") || starts_with(s, "udp://") || starts_with(s, "srt://") ||
           starts_with(s, "rtmp");
}

std::string to_uri(const std::string& s) {
    if (has_scheme(s)) return s;
    GError* err = nullptr;
    gchar* u = gst_filename_to_uri(s.c_str(), &err);
    if (!u) {
        if (err) g_error_free(err);
        return s;
    }
    std::string out(u);
    g_free(u);
    return out;
}

bool element_exists(const char* factory) {
    GstElementFactory* f = gst_element_factory_find(factory);
    if (!f) return false;
    gst_object_unref(f);
    return true;
}

// Prints and removes pending ERROR / WARNING / EOS messages.
// Returns true if an ERROR was among them.
bool drain_bus(GstElement* pipeline, const char* who, bool* saw_eos = nullptr) {
    if (!pipeline) return false;
    GstBus* bus = gst_element_get_bus(pipeline);
    bool error = false;
    const auto types = static_cast<GstMessageType>(GST_MESSAGE_ERROR | GST_MESSAGE_WARNING |
                                                   GST_MESSAGE_EOS);
    while (GstMessage* m = gst_bus_pop_filtered(bus, types)) {
        GError* e = nullptr;
        gchar* dbg = nullptr;
        const char* from = GST_MESSAGE_SRC(m) ? GST_OBJECT_NAME(GST_MESSAGE_SRC(m)) : "?";
        switch (GST_MESSAGE_TYPE(m)) {
            case GST_MESSAGE_ERROR:
                gst_message_parse_error(m, &e, &dbg);
                std::cerr << "[gst " << who << "] ERROR from " << from << ": "
                          << (e ? e->message : "") << (dbg ? std::string("\n  ") + dbg : "")
                          << "\n";
                error = true;
                break;
            case GST_MESSAGE_WARNING:
                gst_message_parse_warning(m, &e, &dbg);
                std::cerr << "[gst " << who << "] warning from " << from << ": "
                          << (e ? e->message : "") << "\n";
                break;
            case GST_MESSAGE_EOS:
                if (saw_eos) *saw_eos = true;
                break;
            default:
                break;
        }
        if (e) g_error_free(e);
        g_free(dbg);
        gst_message_unref(m);
    }
    gst_object_unref(bus);
    return error;
}

GstElement* parse_pipeline(const std::string& desc, const char* who) {
    GError* err = nullptr;
    GstElement* p = gst_parse_launch(desc.c_str(), &err);
    if (err) {
        std::cerr << "[gst " << who << "] cannot build pipeline: " << err->message << "\n  "
                  << desc << "\n";
        g_error_free(err);
        if (p) gst_object_unref(p);
        return nullptr;
    }
    return p;
}

// Copies `rows` rows of `row_bytes` between two buffers with different strides.
void copy_rows(uint8_t* dst, size_t dst_stride, const uint8_t* src, size_t src_stride,
               size_t row_bytes, int rows) {
    if (dst_stride == src_stride) {
        std::memcpy(dst, src, dst_stride * (rows - 1) + row_bytes);
        return;
    }
    for (int y = 0; y < rows; ++y)
        std::memcpy(dst + y * dst_stride, src + y * src_stride, row_bytes);
}

// ===================================================================== source
class GstFrameSource : public FrameSource {
public:
    explicit GstFrameSource(GstOptions opt) : opt_(std::move(opt)) {}
    ~GstFrameSource() override { teardown(); }

    bool open(const std::string& uri) override {
        uri_ = uri;
        live_ = is_live_uri(uri);
        if (!start()) return false;
        std::cout << "[gst source] " << (opt_.source_pipeline.empty() ? desc_ : opt_.source_pipeline)
                  << "\n";
        return true;
    }

    int width() const override { return width_; }
    int height() const override { return height_; }
    double fps() const override { return fps_; }
    long extra_copies() const override { return copies_; }
    std::string name() const override { return "gstreamer"; }

    bool read(uint8_t* dst, size_t dst_stride, double& pts_sec) override {
        GstSample* s = pending_ ? std::exchange(pending_, nullptr)
                                : gst_app_sink_try_pull_sample(sink_, (live_ ? 5 : 30) * GST_SECOND);
        if (!s) {
            drain_bus(pipeline_, "source");  // prints the reason if it was an error
            return false;
        }
        GstVideoInfo vi;
        GstCaps* caps = gst_sample_get_caps(s);
        GstBuffer* buf = gst_sample_get_buffer(s);
        bool ok = caps && buf && gst_video_info_from_caps(&vi, caps);
        if (ok && (vi.width != width_ || vi.height != height_)) {
            std::cerr << "[gst source] frame size changed to " << vi.width << "x" << vi.height
                      << " (expected " << width_ << "x" << height_ << "), stopping\n";
            ok = false;
        }
        GstVideoFrame vf;
        if (ok && gst_video_frame_map(&vf, &vi, buf, GST_MAP_READ)) {
            const auto* src = static_cast<const uint8_t*>(GST_VIDEO_FRAME_PLANE_DATA(&vf, 0));
            const size_t src_stride = GST_VIDEO_FRAME_PLANE_STRIDE(&vf, 0);
            copy_rows(dst, dst_stride, src, src_stride, static_cast<size_t>(width_) * 3, height_);
            pts_sec = GST_BUFFER_PTS_IS_VALID(buf) ? GST_BUFFER_PTS(buf) / 1e9 : -1.0;
            gst_video_frame_unmap(&vf);
            ++copies_;
        } else {
            ok = false;
        }
        gst_sample_unref(s);
        return ok;
    }

    bool restart() override {
        if (pending_) gst_sample_unref(std::exchange(pending_, nullptr));
        // A file: a flushing seek back to 0 clears the EOS and keeps the pipeline.
        if (!live_ && pipeline_ &&
            gst_element_seek_simple(pipeline_, GST_FORMAT_TIME,
                                    static_cast<GstSeekFlags>(GST_SEEK_FLAG_FLUSH |
                                                              GST_SEEK_FLAG_KEY_UNIT),
                                    0)) {
            drain_bus(pipeline_, "source");  // discard the old EOS message
            return true;
        }
        // A live stream (or a pipeline that cannot seek): rebuild it.
        const int w = width_, h = height_;
        teardown();
        if (live_) std::this_thread::sleep_for(std::chrono::seconds(2));
        if (!start()) return false;
        if (width_ != w || height_ != h) {
            std::cerr << "[gst source] size changed after reconnect\n";
            return false;
        }
        return true;
    }

private:
    bool start() {
        ensure_gst_init();
        const bool custom = !opt_.source_pipeline.empty();
        desc_ = custom ? opt_.source_pipeline
                       : "uridecodebin name=src ! videoconvert ! video/x-raw,format=BGR ! "
                         "appsink name=sink";
        pipeline_ = parse_pipeline(desc_, "source");
        if (!pipeline_) return false;

        if (!custom) {
            GstElement* src = gst_bin_get_by_name(GST_BIN(pipeline_), "src");
            g_object_set(src, "uri", to_uri(uri_).c_str(), nullptr);
            gst_object_unref(src);
            desc_ = "uridecodebin uri=" + to_uri(uri_) +
                    " ! videoconvert ! video/x-raw,format=BGR ! appsink name=sink";
        }
        GstElement* s = gst_bin_get_by_name(GST_BIN(pipeline_), "sink");
        if (!s || !GST_IS_APP_SINK(s)) {
            std::cerr << "[gst source] the pipeline needs an 'appsink name=sink' element\n";
            if (s) gst_object_unref(s);
            teardown();
            return false;
        }
        sink_ = GST_APP_SINK(s);  // we keep this reference until teardown()
        // Small queue between GStreamer's decode thread and our loop. For a live
        // camera, drop the oldest frame rather than fall behind real time.
        gst_app_sink_set_max_buffers(sink_, live_ ? 2 : 4);
        gst_app_sink_set_drop(sink_, live_);
        g_object_set(s, "sync", FALSE, "enable-last-sample", FALSE, nullptr);

        if (gst_element_set_state(pipeline_, GST_STATE_PLAYING) == GST_STATE_CHANGE_FAILURE) {
            drain_bus(pipeline_, "source");
            std::cerr << "[gst source] cannot start the pipeline for " << uri_ << "\n";
            teardown();
            return false;
        }
        // Pull the first frame now to learn the size and frame rate from its caps.
        // It is kept and returned by the first read().
        pending_ = gst_app_sink_try_pull_sample(sink_, 15 * GST_SECOND);
        if (!pending_) {
            drain_bus(pipeline_, "source");
            std::cerr << "[gst source] no frame from " << uri_ << "\n";
            teardown();
            return false;
        }
        GstVideoInfo vi;
        GstCaps* caps = gst_sample_get_caps(pending_);
        if (!caps || !gst_video_info_from_caps(&vi, caps) ||
            GST_VIDEO_INFO_FORMAT(&vi) != GST_VIDEO_FORMAT_BGR) {
            std::cerr << "[gst source] appsink must receive video/x-raw,format=BGR\n";
            teardown();
            return false;
        }
        width_ = GST_VIDEO_INFO_WIDTH(&vi);
        height_ = GST_VIDEO_INFO_HEIGHT(&vi);
        fps_ = (vi.fps_n > 0 && vi.fps_d > 0) ? static_cast<double>(vi.fps_n) / vi.fps_d : 0.0;
        return true;
    }

    void teardown() {
        if (pending_) gst_sample_unref(std::exchange(pending_, nullptr));
        if (pipeline_) gst_element_set_state(pipeline_, GST_STATE_NULL);
        if (sink_) gst_object_unref(std::exchange(sink_, nullptr));
        if (pipeline_) gst_object_unref(std::exchange(pipeline_, nullptr));
    }

    GstOptions opt_;
    std::string uri_, desc_;
    bool live_ = false;
    GstElement* pipeline_ = nullptr;
    GstAppSink* sink_ = nullptr;
    GstSample* pending_ = nullptr;
    int width_ = 0, height_ = 0;
    double fps_ = 0;
    long copies_ = 0;
};

// ======================================================================= sink
class GstFrameSink : public FrameSink {
public:
    explicit GstFrameSink(GstOptions opt) : opt_(std::move(opt)) {}
    ~GstFrameSink() override { close(); }

    bool open(const std::string& path, int width, int height, double fps) override {
        ensure_gst_init();
        std::string tail = opt_.sink_pipeline;
        if (tail.empty()) {
            if (path.empty()) {
                std::cerr << "[gst sink] no output path and no --gst-sink pipeline\n";
                return false;
            }
            const std::string enc = opt_.encoder.empty() ? pick_encoder() : opt_.encoder;
            if (enc.empty()) {
                std::cerr << "[gst sink] no H.264 encoder found. Install gstreamer1.0-plugins-ugly "
                             "(x264enc), or pass --gst-encoder\n";
                return false;
            }
            const std::string mux = ends_with(path, ".mkv") ? "matroskamux" : "mp4mux";
            // queue: colour conversion and encoding run in separate threads.
            tail = "videoconvert ! queue ! " + enc + " ! h264parse ! " + mux + " ! filesink name=out";
        }
        pipeline_ = parse_pipeline("appsrc name=src ! " + tail, "sink");
        if (!pipeline_) return false;

        GstElement* src = gst_bin_get_by_name(GST_BIN(pipeline_), "src");
        appsrc_ = GST_APP_SRC(src);  // reference kept until close()

        int fps_n = 25, fps_d = 1;
        if (fps > 0) gst_util_double_to_fraction(fps, &fps_n, &fps_d);
        gst_video_info_set_format(&info_, GST_VIDEO_FORMAT_BGR, width, height);
        GST_VIDEO_INFO_FPS_N(&info_) = fps_n;
        GST_VIDEO_INFO_FPS_D(&info_) = fps_d;
        GstCaps* caps = gst_video_info_to_caps(&info_);
        // block=TRUE + max-bytes: if the encoder falls more than 4 frames behind,
        // write() waits instead of queueing frames without limit.
        g_object_set(src, "caps", caps, "format", GST_FORMAT_TIME, "is-live", FALSE, "block", TRUE,
                     "max-bytes", static_cast<guint64>(GST_VIDEO_INFO_SIZE(&info_) * 4), nullptr);
        gst_caps_unref(caps);

        if (opt_.sink_pipeline.empty()) {
            GstElement* out = gst_bin_get_by_name(GST_BIN(pipeline_), "out");
            g_object_set(out, "location", path.c_str(), nullptr);
            gst_object_unref(out);
        }
        if (gst_element_set_state(pipeline_, GST_STATE_PLAYING) == GST_STATE_CHANGE_FAILURE) {
            drain_bus(pipeline_, "sink");
            std::cerr << "[gst sink] cannot start the output pipeline\n";
            close();
            return false;
        }
        desc_ = "appsrc ! " + tail;
        std::cout << "[gst sink] " << desc_ << (opt_.sink_pipeline.empty() ? " -> " + path : "")
                  << "\n";
        return true;
    }

    bool write(const uint8_t* src, size_t src_stride) override {
        if (!appsrc_) return false;
        GstBuffer* buf = gst_buffer_new_allocate(nullptr, GST_VIDEO_INFO_SIZE(&info_), nullptr);
        GstVideoFrame vf;
        if (!gst_video_frame_map(&vf, &info_, buf, GST_MAP_WRITE)) {
            gst_buffer_unref(buf);
            return false;
        }
        // Copy now: the caller reuses its buffer for a later frame while the
        // encoder may still be working on this one.
        copy_rows(static_cast<uint8_t*>(GST_VIDEO_FRAME_PLANE_DATA(&vf, 0)),
                  GST_VIDEO_FRAME_PLANE_STRIDE(&vf, 0), src, src_stride,
                  static_cast<size_t>(GST_VIDEO_INFO_WIDTH(&info_)) * 3,
                  GST_VIDEO_INFO_HEIGHT(&info_));
        gst_video_frame_unmap(&vf);

        const guint64 n = frames_++;
        const gint fn = GST_VIDEO_INFO_FPS_N(&info_), fd = GST_VIDEO_INFO_FPS_D(&info_);
        GST_BUFFER_PTS(buf) = gst_util_uint64_scale(n, GST_SECOND * fd, fn);
        GST_BUFFER_DURATION(buf) = gst_util_uint64_scale(GST_SECOND, fd, fn);

        const GstFlowReturn r = gst_app_src_push_buffer(appsrc_, buf);  // takes ownership
        if (r != GST_FLOW_OK || drain_bus(pipeline_, "sink")) {
            std::cerr << "[gst sink] push failed (" << gst_flow_get_name(r) << "), output stopped\n";
            close();
            return false;
        }
        return true;
    }

    // Sends end-of-stream and waits until it reaches the end of the pipeline,
    // so mp4mux can write the index that makes the file playable.
    void close() override {
        if (!pipeline_) return;
        if (appsrc_) {
            gst_app_src_end_of_stream(appsrc_);
            GstBus* bus = gst_element_get_bus(pipeline_);
            GstMessage* m = gst_bus_timed_pop_filtered(
                bus, 30 * GST_SECOND,
                static_cast<GstMessageType>(GST_MESSAGE_EOS | GST_MESSAGE_ERROR));
            if (!m) {
                std::cerr << "[gst sink] timed out waiting for end of stream\n";
            } else {
                if (GST_MESSAGE_TYPE(m) == GST_MESSAGE_ERROR) {
                    GError* e = nullptr;
                    gst_message_parse_error(m, &e, nullptr);
                    std::cerr << "[gst sink] ERROR while finishing: " << (e ? e->message : "")
                              << "\n";
                    if (e) g_error_free(e);
                }
                gst_message_unref(m);
            }
            gst_object_unref(bus);
        }
        gst_element_set_state(pipeline_, GST_STATE_NULL);
        if (appsrc_) gst_object_unref(std::exchange(appsrc_, nullptr));
        gst_object_unref(std::exchange(pipeline_, nullptr));
    }

    std::string name() const override { return "gstreamer"; }

private:
    static std::string pick_encoder() {
        // No tune=zerolatency for files: frame threading gives more throughput.
        if (element_exists("x264enc")) return "x264enc speed-preset=ultrafast";
        if (element_exists("nvh264enc")) return "nvh264enc";
        if (element_exists("openh264enc")) return "openh264enc";
        return "";
    }

    GstOptions opt_;
    std::string desc_;
    GstElement* pipeline_ = nullptr;
    GstAppSrc* appsrc_ = nullptr;
    GstVideoInfo info_{};
    guint64 frames_ = 0;
};

}  // namespace

std::unique_ptr<FrameSource> make_gst_source(const GstOptions& opt) {
    return std::make_unique<GstFrameSource>(opt);
}
std::unique_ptr<FrameSink> make_gst_sink(const GstOptions& opt) {
    return std::make_unique<GstFrameSink>(opt);
}

}  // namespace sc
