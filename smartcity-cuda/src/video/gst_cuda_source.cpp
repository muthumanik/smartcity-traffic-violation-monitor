// See gst_cuda_source.hpp.
#define GST_USE_UNSTABLE_API  // the GstCuda library (gst-plugins-bad) is marked unstable
#include <cuda.h>
#include <cuda_runtime.h>
#include <gst/app/gstappsink.h>
#include <gst/cuda/gstcuda.h>
#include <gst/gst.h>
#include <gst/video/video.h>

#include <chrono>
#include <iostream>
#include <mutex>
#include <set>
#include <thread>
#include <utility>

#include "video/gst_cuda_source.hpp"

namespace sc {

namespace {

bool has_scheme(const std::string& s) { return s.find("://") != std::string::npos; }
bool is_live_uri(const std::string& s) {
    return s.rfind("rtsp", 0) == 0 || s.rfind("udp://", 0) == 0 || s.rfind("srt://", 0) == 0;
}

std::string to_uri(const std::string& s) {
    if (has_scheme(s)) return s;
    gchar* u = gst_filename_to_uri(s.c_str(), nullptr);
    if (!u) return s;
    std::string out(u);
    g_free(u);
    return out;
}

bool drain_bus(GstElement* pipeline) {
    if (!pipeline) return false;
    GstBus* bus = gst_element_get_bus(pipeline);
    bool error = false;
    while (GstMessage* m = gst_bus_pop_filtered(
               bus, static_cast<GstMessageType>(GST_MESSAGE_ERROR | GST_MESSAGE_WARNING))) {
        GError* e = nullptr;
        gchar* dbg = nullptr;
        const bool is_err = GST_MESSAGE_TYPE(m) == GST_MESSAGE_ERROR;
        if (is_err) gst_message_parse_error(m, &e, &dbg);
        else gst_message_parse_warning(m, &e, &dbg);
        std::cerr << "[gst cuda] " << (is_err ? "ERROR" : "warning") << " from "
                  << (GST_MESSAGE_SRC(m) ? GST_OBJECT_NAME(GST_MESSAGE_SRC(m)) : "?") << ": "
                  << (e ? e->message : "") << (dbg && is_err ? std::string("\n  ") + dbg : "")
                  << "\n";
        error |= is_err;
        if (e) g_error_free(e);
        g_free(dbg);
        gst_message_unref(m);
    }
    gst_object_unref(bus);
    return error;
}

struct Mapped {
    GstSample* sample = nullptr;
    GstVideoFrame vf{};
};

}  // namespace

struct GstCudaFrameSource::Impl {
    std::string uri, custom, desc;
    int device = 0;
    bool live = false;
    GstElement* pipeline = nullptr;
    GstAppSink* sink = nullptr;
    GstSample* pending = nullptr;
    GstCudaContext* gctx = nullptr;  // wraps OUR CUDA context
    GstVideoInfo info{};
    int width = 0, height = 0;
    double fps = 0;
    ColourInfo colour;
    std::mutex dec_mutex;
    std::set<std::string> decoders;

    // Elements created later (inside decodebin) ask for a CUDA context with a
    // NEED_CONTEXT message; answer with ours. Runs on the element's thread.
    static GstBusSyncReply on_sync_message(GstBus*, GstMessage* m, gpointer user) {
        auto* self = static_cast<Impl*>(user);
        if (GST_MESSAGE_TYPE(m) == GST_MESSAGE_NEED_CONTEXT) {
            const gchar* type = nullptr;
            if (gst_message_parse_context_type(m, &type) &&
                g_strcmp0(type, GST_CUDA_CONTEXT_TYPE) == 0) {
                GstContext* c = gst_context_new_cuda_context(self->gctx);
                gst_element_set_context(GST_ELEMENT(GST_MESSAGE_SRC(m)), c);
                gst_context_unref(c);
            }
        }
        return GST_BUS_PASS;
    }

    // Records which decoder uridecodebin picked (nvh264dec = NVDEC, avdec_* = CPU).
    static void on_element_added(GstBin*, GstBin*, GstElement* el, gpointer user) {
        auto* self = static_cast<Impl*>(user);
        GstElementFactory* f = gst_element_get_factory(el);
        if (!f) return;
        const gchar* klass = gst_element_factory_get_metadata(f, GST_ELEMENT_METADATA_KLASS);
        if (klass && g_strrstr(klass, "Decoder")) {
            std::lock_guard<std::mutex> lock(self->dec_mutex);
            self->decoders.insert(GST_OBJECT_NAME(f));
        }
    }

    bool wrap_our_cuda_context() {
        if (gctx) return true;
        if (!gst_cuda_load_library()) {
            std::cerr << "[gst cuda] cannot load the CUDA driver library\n";
            return false;
        }
        // The CUDA runtime's primary context: the one our kernels and TensorRT use.
        if (cudaSetDevice(device) != cudaSuccess || cudaFree(nullptr) != cudaSuccess) {
            std::cerr << "[gst cuda] cannot initialise CUDA device " << device << "\n";
            return false;
        }
        // Read the current context through GStreamer's CUDA loader (Cu* wrappers),
        // so we do not need to link libcuda ourselves: pop it, then push it back.
        CUcontext ctx = nullptr;
        CUdevice dev = 0;
        if (CuCtxPopCurrent(&ctx) != CUDA_SUCCESS || !ctx) {
            std::cerr << "[gst cuda] no current CUDA context\n";
            return false;
        }
        CuCtxPushCurrent(ctx);
        if (CuDeviceGet(&dev, device) != CUDA_SUCCESS) {
            std::cerr << "[gst cuda] CuDeviceGet failed\n";
            return false;
        }
        gctx = gst_cuda_context_new_wrapped(ctx, dev);
        if (!gctx) std::cerr << "[gst cuda] gst_cuda_context_new_wrapped failed\n";
        return gctx != nullptr;
    }

    bool start() {
        // cudaconvert only exists when GStreamer found NVRTC; NVDEC already
        // outputs NV12, so it is only needed for other formats.
        GstElementFactory* conv = gst_element_factory_find("cudaconvert");
        const std::string convert = conv ? "cudaconvert ! " : "";
        if (conv) gst_object_unref(conv);
        desc = !custom.empty() ? custom
                               : "uridecodebin name=src ! cudaupload ! " + convert +
                                     "video/x-raw(memory:CUDAMemory),format=NV12 ! appsink name=sink";
        GError* err = nullptr;
        pipeline = gst_parse_launch(desc.c_str(), &err);
        if (err) {
            std::cerr << "[gst cuda] cannot build pipeline: " << err->message << "\n  " << desc
                      << "\n";
            g_error_free(err);
            if (pipeline) gst_object_unref(std::exchange(pipeline, nullptr));
            return false;
        }
        if (custom.empty()) {
            GstElement* src = gst_bin_get_by_name(GST_BIN(pipeline), "src");
            g_object_set(src, "uri", to_uri(uri).c_str(), nullptr);
            gst_object_unref(src);
        }
        // Give every CUDA element our context: now (existing elements) and on request.
        GstContext* c = gst_context_new_cuda_context(gctx);
        gst_element_set_context(pipeline, c);
        gst_context_unref(c);
        GstBus* bus = gst_element_get_bus(pipeline);
        gst_bus_set_sync_handler(bus, on_sync_message, this, nullptr);
        gst_object_unref(bus);
        g_signal_connect(pipeline, "deep-element-added", G_CALLBACK(on_element_added), this);

        GstElement* s = gst_bin_get_by_name(GST_BIN(pipeline), "sink");
        if (!s || !GST_IS_APP_SINK(s)) {
            std::cerr << "[gst cuda] the pipeline needs an 'appsink name=sink'\n";
            if (s) gst_object_unref(s);
            teardown();
            return false;
        }
        sink = GST_APP_SINK(s);
        gst_app_sink_set_max_buffers(sink, live ? 2 : 4);
        gst_app_sink_set_drop(sink, live);
        g_object_set(s, "sync", FALSE, "enable-last-sample", FALSE, nullptr);

        if (gst_element_set_state(pipeline, GST_STATE_PLAYING) == GST_STATE_CHANGE_FAILURE) {
            drain_bus(pipeline);
            teardown();
            return false;
        }
        pending = gst_app_sink_try_pull_sample(sink, 15 * GST_SECOND);
        if (!pending) {
            drain_bus(pipeline);
            std::cerr << "[gst cuda] no frame from " << uri << "\n";
            teardown();
            return false;
        }
        GstCaps* caps = gst_sample_get_caps(pending);
        if (!caps || !gst_video_info_from_caps(&info, caps) ||
            GST_VIDEO_INFO_FORMAT(&info) != GST_VIDEO_FORMAT_NV12) {
            std::cerr << "[gst cuda] appsink must receive NV12\n";
            teardown();
            return false;
        }
        GstCapsFeatures* feat = gst_caps_get_features(caps, 0);
        if (!feat || !gst_caps_features_contains(feat, GST_CAPS_FEATURE_MEMORY_CUDA_MEMORY)) {
            std::cerr << "[gst cuda] appsink must receive memory:CUDAMemory\n";
            teardown();
            return false;
        }
        width = GST_VIDEO_INFO_WIDTH(&info);
        height = GST_VIDEO_INFO_HEIGHT(&info);
        fps = (info.fps_n > 0 && info.fps_d > 0) ? double(info.fps_n) / info.fps_d : 0.0;

        // Colour matrix + range from the stream, so NV12 -> RGB matches the encoder.
        gdouble kr = 0, kb = 0;
        if (gst_video_color_matrix_get_Kr_Kb(info.colorimetry.matrix, &kr, &kb)) {
            colour.kr = static_cast<float>(kr);
            colour.kb = static_cast<float>(kb);
        }
        colour.full_range = info.colorimetry.range == GST_VIDEO_COLOR_RANGE_0_255;
        gchar* cs = gst_video_colorimetry_to_string(&info.colorimetry);
        colour.name = cs ? cs : "unknown";
        g_free(cs);
        return true;
    }

    void teardown() {
        if (pending) gst_sample_unref(std::exchange(pending, nullptr));
        if (pipeline) gst_element_set_state(pipeline, GST_STATE_NULL);
        if (sink) gst_object_unref(std::exchange(sink, nullptr));
        if (pipeline) gst_object_unref(std::exchange(pipeline, nullptr));
    }
};

GstCudaFrameSource::GstCudaFrameSource() : p_(std::make_unique<Impl>()) {
    static std::once_flag once;
    std::call_once(once, [] { gst_init(nullptr, nullptr); });
}

GstCudaFrameSource::~GstCudaFrameSource() {
    p_->teardown();
    if (p_->gctx) gst_object_unref(p_->gctx);
}

bool GstCudaFrameSource::open(const std::string& uri, int cuda_device,
                              const std::string& custom_pipeline) {
    p_->uri = uri;
    p_->device = cuda_device;
    p_->custom = custom_pipeline;
    p_->live = is_live_uri(uri);
    if (!p_->wrap_our_cuda_context() || !p_->start()) return false;
    std::cout << "[gst cuda] " << p_->desc << (p_->custom.empty() ? "  (uri=" + to_uri(uri) + ")" : "")
              << "\n";
    return true;
}

int GstCudaFrameSource::width() const { return p_->width; }
int GstCudaFrameSource::height() const { return p_->height; }
double GstCudaFrameSource::fps() const { return p_->fps; }
const ColourInfo& GstCudaFrameSource::colour() const { return p_->colour; }

std::string GstCudaFrameSource::decoders() const {
    std::lock_guard<std::mutex> lock(p_->dec_mutex);
    std::string out;
    for (const auto& d : p_->decoders) out += (out.empty() ? "" : ", ") + d;
    return out.empty() ? "(none: raw video?)" : out;
}

bool GstCudaFrameSource::acquire(GpuFrame& f) {
    f = GpuFrame{};
    GstSample* s = p_->pending ? std::exchange(p_->pending, nullptr)
                               : gst_app_sink_try_pull_sample(p_->sink,
                                                              (p_->live ? 5 : 30) * GST_SECOND);
    if (!s) {
        drain_bus(p_->pipeline);
        return false;
    }
    GstBuffer* buf = gst_sample_get_buffer(s);
    GstMemory* mem = buf ? gst_buffer_peek_memory(buf, 0) : nullptr;
    if (!mem || !gst_is_cuda_memory(mem)) {
        std::cerr << "[gst cuda] buffer is not CUDA memory\n";
        gst_sample_unref(s);
        return false;
    }
    auto* m = new Mapped;
    m->sample = s;
    // GST_MAP_CUDA: the plane pointers are DEVICE pointers (no copy to the CPU).
    if (!gst_video_frame_map(&m->vf, &p_->info, buf,
                             static_cast<GstMapFlags>(GST_MAP_READ | GST_MAP_CUDA))) {
        std::cerr << "[gst cuda] cannot map the frame as CUDA memory\n";
        gst_sample_unref(s);
        delete m;
        return false;
    }
    // The decoder wrote this frame on its own CUDA stream: wait until it is done
    // before our stream reads it.
    gst_cuda_memory_sync(GST_CUDA_MEMORY_CAST(mem));

    f.y = static_cast<const uint8_t*>(GST_VIDEO_FRAME_PLANE_DATA(&m->vf, 0));
    f.uv = static_cast<const uint8_t*>(GST_VIDEO_FRAME_PLANE_DATA(&m->vf, 1));
    f.y_pitch = GST_VIDEO_FRAME_PLANE_STRIDE(&m->vf, 0);
    f.uv_pitch = GST_VIDEO_FRAME_PLANE_STRIDE(&m->vf, 1);
    f.pts_sec = GST_BUFFER_PTS_IS_VALID(buf) ? GST_BUFFER_PTS(buf) / 1e9 : -1.0;
    f.handle = m;
    return true;
}

void GstCudaFrameSource::release(GpuFrame& f) {
    if (!f.handle) return;
    auto* m = static_cast<Mapped*>(f.handle);
    gst_video_frame_unmap(&m->vf);
    gst_sample_unref(m->sample);
    delete m;
    f = GpuFrame{};
}

bool GstCudaFrameSource::restart() {
    if (p_->pending) gst_sample_unref(std::exchange(p_->pending, nullptr));
    if (!p_->live && p_->pipeline &&
        gst_element_seek_simple(p_->pipeline, GST_FORMAT_TIME,
                                static_cast<GstSeekFlags>(GST_SEEK_FLAG_FLUSH | GST_SEEK_FLAG_KEY_UNIT),
                                0)) {
        drain_bus(p_->pipeline);
        return true;
    }
    const int w = p_->width, h = p_->height;
    p_->teardown();
    if (p_->live) std::this_thread::sleep_for(std::chrono::seconds(2));
    return p_->start() && p_->width == w && p_->height == h;
}

}  // namespace sc
