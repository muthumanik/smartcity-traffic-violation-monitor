// Smart City - Red-light violation detection (milestone 1: recorded video).
//
// Per frame:
//   CPU  : take the next decoded frame (GStreamer decodes it in its own thread)
//   GPU  : H2D copy (pinned) -> fused preprocess kernel -> traffic-light colour kernel
//          -> TensorRT YOLOv8n -> decode + sort + NMS kernels -> D2H copy
//   CPU  : IoU tracker -> stop-line crossing check -> draw -> hand to encoder
//
// Video I/O (src/video/): GStreamer by default, OpenCV with --backend opencv.
//
// Usage:
//   traffic_violation --config configs/demo.yaml [--video in.mp4 | rtsp://... | https://...m3u8]
//                     [--output out.mp4] [--no-output] [--max-frames N]
//                     [--realtime] [--loop] [--duration SEC]
//                     [--preview live.jpg] [--preview-every N]
//                     [--backend gst|gst-cuda|opencv] [--gst-source PIPE] [--gst-sink PIPE]
//                     [--gst-encoder ENC]
//
// Live mode (simulates a real camera):
//   --realtime        process at the video's own FPS instead of as fast as possible
//   --loop            restart a video file at the end (a camera never stops);
//                     for a network stream, reconnect if it drops
//   --duration SEC    stop after SEC seconds of wall time
//   --preview FILE    write the latest annotated frame to FILE (JPEG, replaced
//                     atomically) every N frames so a notebook can show it live
//
// --backend gst-cuda (zero-copy input): NVDEC decodes into GPU memory (NV12), a
// CUDA kernel converts it into d_frame, and nothing is uploaded. The frame goes
// back to the CPU only when it must be drawn (video output, preview, snapshot).
//
// --cuda-graph: the per-frame GPU work after the frame is in d_frame (preprocess,
// light kernel, TensorRT, decode + sort + NMS, the small copies back) is recorded
// once with stream capture and then replayed with one cudaGraphLaunch per frame.
// This removes the CPU cost of launching TensorRT's many small kernels one by one.
// Per-stage GPU times are then reported as one "CUDA graph" row.
//
// GStreamer options:
//   --gst-source PIPE  your own ingest pipeline, ending in
//                      "video/x-raw,format=BGR ! appsink name=sink"
//   --gst-sink PIPE    your own egress chain after the appsrc, e.g.
//                      "videoconvert ! x264enc tune=zerolatency ! rtph264pay ! udpsink host=H port=5000"
//   --gst-encoder ENC  encoder for the default MP4 output, e.g. "nvh264enc"

#include <cuda_runtime.h>

#include <opencv2/imgcodecs.hpp>

#include <chrono>
#include <cstdio>
#include <thread>
#include <utility>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>

#include "core/coco.hpp"
#include "core/config.hpp"
#include "core/draw.hpp"
#include "core/nvtx.hpp"
#include "cuda/cuda_utils.hpp"
#include "cuda/light_state.hpp"
#include "cuda/postprocess.hpp"
#include "cuda/preprocess.hpp"
#include "infer/trt_engine.hpp"
#include "tracking/iou_tracker.hpp"
#include "video/frame_io.hpp"
#ifdef SC_HAVE_GST_CUDA
#include "cuda/nv12.hpp"
#include "video/gst_cuda_source.hpp"
#endif
#include "violations/red_light.hpp"

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

namespace {

struct Args {
    std::string config;
    std::string video;
    std::string output;
    bool no_output = false;
    long max_frames = -1;
    bool realtime = false;
    bool loop = false;
    bool cuda_graph = false;  // --cuda-graph: replay preprocess + TensorRT + NMS as one CUDA graph
    double duration_sec = -1;
    std::string preview;
    int preview_every = 3;
    sc::VideoBackend backend =
        sc::gstreamer_available() ? sc::VideoBackend::GStreamer : sc::VideoBackend::OpenCV;
    sc::GstOptions gst;
    bool gpu_input = false;  // --backend gst-cuda: NVDEC frames stay in GPU memory
};

void usage() {
    std::cout << "Usage: traffic_violation --config <file.yaml> [--video <path|url>] [--output <path>]\n"
                 "         [--no-output] [--max-frames N] [--realtime] [--loop] [--duration SEC]\n"
                 "         [--preview live.jpg] [--preview-every N]\n"
                 "         [--backend gst|gst-cuda|opencv] [--gst-source PIPE] [--gst-sink PIPE] [--gst-encoder ENC]\n"
                 "         [--cuda-graph]\n";
}

bool parse_args(int argc, char** argv, Args& a) {
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto next = [&](std::string& v) {
            if (i + 1 >= argc) return false;
            v = argv[++i];
            return true;
        };
        std::string v;
        if (k == "--config" && next(v)) a.config = v;
        else if (k == "--video" && next(v)) a.video = v;
        else if (k == "--output" && next(v)) a.output = v;
        else if (k == "--max-frames" && next(v)) a.max_frames = std::stol(v);
        else if (k == "--no-output") a.no_output = true;
        else if (k == "--realtime") a.realtime = true;
        else if (k == "--loop") a.loop = true;
        else if (k == "--cuda-graph") a.cuda_graph = true;
        else if (k == "--duration" && next(v)) a.duration_sec = std::stod(v);
        else if (k == "--preview" && next(v)) a.preview = v;
        else if (k == "--preview-every" && next(v)) a.preview_every = std::max(1, std::stoi(v));
        else if (k == "--backend" && next(v)) {
            a.gpu_input = (v == "gst-cuda");
            if (a.gpu_input) a.backend = sc::VideoBackend::GStreamer;  // output side
            else if (!sc::parse_backend(v, a.backend)) {
                std::cerr << "--backend must be gst, gst-cuda or opencv\n";
                return false;
            }
        }
        else if (k == "--gst-source" && next(v)) a.gst.source_pipeline = v;
        else if (k == "--gst-sink" && next(v)) a.gst.sink_pipeline = v;
        else if (k == "--gst-encoder" && next(v)) a.gst.encoder = v;
        else if (k == "-h" || k == "--help") return false;
        else {
            std::cerr << "unknown or incomplete argument: " << k << "\n";
            return false;
        }
    }
    return !a.config.empty();
}

bool is_stream(const std::string& src) { return src.find("://") != std::string::npos; }

// Live mode: when a file ends, rewind it; when a network stream drops, reconnect.
// The frame is copied into `dst`, one of the two pinned host buffers.
bool read_next(sc::FrameSource& src, const std::string& uri, bool loop, uint8_t* dst,
               size_t stride, double& pts, long& loops) {
    if (src.read(dst, stride, pts)) return true;
    if (!loop) return false;
    for (int attempt = 0; attempt < 5; ++attempt) {
        if (is_stream(uri))
            std::cout << "[live] stream dropped, reconnecting (" << attempt + 1 << "/5)" << std::endl;
        if (src.restart() && src.read(dst, stride, pts)) {
            ++loops;
            if (!is_stream(uri)) std::cout << "[live] end of video, looping (" << loops << ")" << std::endl;
            return true;
        }
    }
    return false;
}

#ifdef SC_HAVE_GST_CUDA
// Same as read_next, for the zero-copy GPU source.
bool read_next_gpu(sc::GstCudaFrameSource& src, const std::string& uri, bool loop, sc::GpuFrame& f,
                   long& loops) {
    if (src.acquire(f)) return true;
    if (!loop) return false;
    for (int attempt = 0; attempt < 5; ++attempt) {
        if (is_stream(uri))
            std::cout << "[live] stream dropped, reconnecting (" << attempt + 1 << "/5)" << std::endl;
        if (src.restart() && src.acquire(f)) {
            ++loops;
            if (!is_stream(uri)) std::cout << "[live] end of video, looping (" << loops << ")" << std::endl;
            return true;
        }
    }
    return false;
}
#endif

// Writes the JPEG to a temp file and renames it, so a reader never sees half a file.
void write_preview(const cv::Mat& frame, const std::string& path) {
    const fs::path final_path(path);
    const fs::path tmp = final_path.parent_path() / (final_path.stem().string() + ".tmp.jpg");
    if (cv::imwrite(tmp.string(), frame, {cv::IMWRITE_JPEG_QUALITY, 80})) {
        std::error_code ec;
        fs::rename(tmp, final_path, ec);
    }
}

struct StageStats {
    double upload = 0, preprocess = 0, inference = 0, postprocess = 0, download = 0, gpu_total = 0,
           wall = 0;
    // Main-thread timeline, per frame (they add up to the wall time):
    double enqueue = 0;    // queue all GPU work (should be tiny)
    double read = 0;       // get the next decoded frame (overlaps the GPU work)
    double sync_wait = 0;  // wait for the GPU to finish this frame
    double logic = 0;      // collect boxes, light state, tracker, stop-line rule
    double draw = 0;       // draw boxes, stop line, HUD on the frame
    double events = 0;     // violation snapshot + CSV + live preview JPEG
    double write = 0;      // hand the annotated frame to the encoder
    long frames = 0;
};

}  // namespace

int main(int argc, char** argv) {
    std::cout << std::unitbuf;  // flush every write: events show up immediately in logs
    Args args;
    if (!parse_args(argc, argv, args)) {
        usage();
        return 1;
    }

    sc::AppConfig cfg;
    std::string err;
    if (!sc::load_config(args.config, cfg, err)) {
        std::cerr << err << "\n";
        return 1;
    }
    if (!args.video.empty()) cfg.video = args.video;
    if (!args.output.empty()) cfg.output = args.output;
    if (args.no_output) cfg.output.clear();

    // ---------------------------------------------------------------- input
    std::unique_ptr<sc::FrameSource> source;  // CPU frames (opencv, gst)
#ifdef SC_HAVE_GST_CUDA
    std::unique_ptr<sc::GstCudaFrameSource> gpu_source;  // GPU frames (gst-cuda)
    sc::YuvToRgb yuv{};
    sc::GpuFrame gf[2];
#endif
    const bool gpu_in = args.gpu_input;
    int width = 0, height = 0;
    double video_fps = 0;
    std::string in_name;
    if (gpu_in) {
#ifdef SC_HAVE_GST_CUDA
        gpu_source = std::make_unique<sc::GstCudaFrameSource>();
        if (!gpu_source->open(cfg.video, 0, args.gst.source_pipeline)) {
            std::cerr << "cannot open video on the GPU path: " << cfg.video << "\n";
            return 1;
        }
        width = gpu_source->width();
        height = gpu_source->height();
        video_fps = gpu_source->fps();
        const sc::ColourInfo& col = gpu_source->colour();
        yuv = sc::make_yuv_to_rgb(col.kr, col.kb, col.full_range);
        in_name = "gstreamer-cuda zero-copy (" + gpu_source->decoders() + ", " + col.name + ")";
#else
        std::cerr << "--backend gst-cuda: this build has no GStreamer CUDA support "
                     "(install libgstreamer-plugins-bad1.0-dev and rebuild)\n";
        return 1;
#endif
    } else {
        source = sc::make_source(args.backend, args.gst);
        if (!source || !source->open(cfg.video)) {
            std::cerr << "cannot open video: " << cfg.video << "\n";
            return 1;
        }
        width = source->width();
        height = source->height();
        video_fps = source->fps();
        in_name = source->name();
    }
    if (video_fps <= 0 || video_fps > 240) video_fps = 25.0;
    std::cout << "[video] " << cfg.video << " " << width << "x" << height << " @ " << video_fps
              << " fps, input " << in_name << "\n";

    if (!cfg.has_light_roi)
        std::cout << "[warn] no traffic_light_roi in config: light state is UNKNOWN, "
                     "no violations will be raised\n";
    if (!cfg.has_stop_line)
        std::cout << "[warn] no stop_line in config: only detection + tracking will run\n";

    int dev = 0;
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    std::cout << "[gpu] " << prop.name << " (sm_" << prop.major << prop.minor << ", "
              << prop.multiProcessorCount << " SMs)\n";

    // ---------------------------------------------------------------- model
    sc::TrtEngine engine;
    if (!engine.load_or_build(cfg.onnx, cfg.engine, cfg.fp16)) return 1;

    const nvinfer1::Dims in_dims = engine.input_dims();    // [1, 3, H, W]
    const nvinfer1::Dims out_dims = engine.output_dims();  // [1, 4 + C, N]
    if (in_dims.nbDims != 4 || out_dims.nbDims != 3 || out_dims.d[1] >= out_dims.d[2]) {
        std::cerr << "unexpected model shapes; expected YOLOv8 detect input [1,3,H,W] "
                     "and output [1,4+C,N]\n";
        return 1;
    }
    const int net_h = static_cast<int>(in_dims.d[2]);
    const int net_w = static_cast<int>(in_dims.d[3]);
    const int num_classes = static_cast<int>(out_dims.d[1]) - 4;
    const int num_anchors = static_cast<int>(out_dims.d[2]);
    const sc::LetterboxInfo lb = sc::compute_letterbox(width, height, net_w, net_h);

    sc::YoloPostprocessor::Params pp;
    pp.conf_threshold = cfg.conf_threshold;
    pp.nms_threshold = cfg.nms_threshold;
    pp.agnostic_nms = cfg.agnostic_nms;
    pp.classes = cfg.classes;
    sc::YoloPostprocessor post(num_classes, num_anchors, pp);

    std::unique_ptr<sc::LightStateClassifier> light_clf;
    if (cfg.has_light_roi) {
        sc::LightStateClassifier::Params lp;
        lp.roi_x = cfg.light_roi.x;
        lp.roi_y = cfg.light_roi.y;
        lp.roi_w = cfg.light_roi.width;
        lp.roi_h = cfg.light_roi.height;
        lp.min_saturation = cfg.light_min_saturation;
        lp.min_value = cfg.light_min_value;
        lp.min_lit_ratio = cfg.light_min_lit_ratio;
        lp.smoothing_frames = cfg.light_smoothing_frames;
        light_clf = std::make_unique<sc::LightStateClassifier>(lp);
    }

    sc::IouTracker tracker(cfg.track_iou_threshold, cfg.track_max_missed, cfg.track_min_hits);
    std::unique_ptr<sc::StopLineMonitor> monitor;
    if (cfg.has_stop_line)
        monitor = std::make_unique<sc::StopLineMonitor>(cfg.stop_a, cfg.stop_b, cfg.approach_point);

    // ---------------------------------------------------------------- GPU buffers
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    uint8_t* d_frame = nullptr;
    size_t d_pitch = 0;  // cudaMallocPitch pads rows for aligned access
    CUDA_CHECK(cudaMallocPitch(&d_frame, &d_pitch, static_cast<size_t>(width) * 3, height));

    // Two pinned host frames: the CPU decodes frame N+1 into one while the
    // GPU is still copying / processing frame N from the other.
    const size_t frame_bytes = static_cast<size_t>(width) * height * 3;
    uint8_t* h_pinned[2] = {nullptr, nullptr};
    cv::Mat host_frame[2];
    for (int i = 0; i < 2; ++i) {
        CUDA_CHECK(cudaHostAlloc(&h_pinned[i], frame_bytes, cudaHostAllocDefault));
        host_frame[i] = cv::Mat(height, width, CV_8UC3, h_pinned[i]);
    }

    cudaEvent_t ev[6];
    for (auto& e : ev) CUDA_CHECK(cudaEventCreate(&e));

    // ---------------------------------------------------------------- output
    // A file (--output / config) or a custom GStreamer egress (--gst-sink), or both off.
    std::unique_ptr<sc::FrameSink> sink;
    if (!cfg.output.empty() || !args.gst.sink_pipeline.empty()) {
        if (!cfg.output.empty() && fs::path(cfg.output).has_parent_path())
            fs::create_directories(fs::path(cfg.output).parent_path());
        sink = sc::make_sink(args.backend, args.gst);
        if (!sink || !sink->open(cfg.output, width, height, video_fps)) {
            std::cerr << "[warn] cannot open video output, continuing without it\n";
            sink.reset();
        }
    }
    const size_t host_stride = static_cast<size_t>(width) * 3;
    fs::create_directories(cfg.violations_dir);
    std::ofstream csv(fs::path(cfg.violations_dir) / "violations.csv");
    csv << "frame,time_sec,track_id,class,light,x1,y1,x2,y2,snapshot\n";

    // ---------------------------------------------------------------- main loop
    double pts[2] = {-1, -1};  // presentation time of the frame in each buffer
    bool first_ok = false;
    if (gpu_in) {
#ifdef SC_HAVE_GST_CUDA
        first_ok = gpu_source->acquire(gf[0]);
        pts[0] = gf[0].pts_sec;
#endif
    } else {
        first_ok = source->read(h_pinned[0], host_stride, pts[0]);
    }
    if (!first_ok) {
        std::cerr << "video has no frames\n";
        return 1;
    }

    constexpr int kWarmupFrames = 10;  // excluded from the timing report
    StageStats stats;
    sc::HudInfo hud;
    int cur = 0;
    long frame_index = 0;
    double fps_smooth = 0.0;
    long loops = 0;
    double first_pts = -1;
    bool sink_ok = static_cast<bool>(sink);
    const auto t_start = Clock::now();
    auto t_prev = t_start;
    // Real-time pacing only for files: a live stream already delivers frames at camera speed.
    const bool pace = args.realtime && !is_stream(cfg.video);
    const auto frame_period = std::chrono::duration_cast<Clock::duration>(
        std::chrono::duration<double>(1.0 / video_fps));
    if (pace) std::cout << "[live] real-time pacing at " << video_fps << " fps\n";
    if (!args.preview.empty() && fs::path(args.preview).has_parent_path())
        fs::create_directories(fs::path(args.preview).parent_path());

    // ---------------------------------------------------------------- CUDA graph
    // Everything after "frame is in d_frame" uses fixed buffers and fixed sizes,
    // so it can be recorded once and replayed. (The frame-into-d_frame step stays
    // outside: in zero-copy mode NVDEC hands us a different surface each frame.)
    auto enqueue_preprocess = [&]() {
        sc::launch_preprocess(d_frame, width, height, d_pitch, engine.input(), lb, stream);
        if (light_clf) light_clf->enqueue(d_frame, width, height, d_pitch, stream);
    };
    bool graph_on = args.cuda_graph;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    size_t graph_nodes = 0;
    auto capture_graph = [&]() -> bool {
        // ThreadLocal: GStreamer's threads may make CUDA calls at the same time;
        // they must not be affected by (or break) this capture.
        if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        enqueue_preprocess();
        const bool trt_ok = engine.enqueue(stream);
        post.enqueue(engine.output(), lb, width, height, stream);
        cudaError_t e = cudaStreamEndCapture(stream, &graph);
        if (!trt_ok || e != cudaSuccess || !graph) {
            std::cerr << "[graph] capture failed: "
                      << (trt_ok ? cudaGetErrorString(e) : "TensorRT enqueue failed") << "\n";
            cudaGetLastError();
            if (graph) cudaGraphDestroy(std::exchange(graph, nullptr));
            return false;
        }
        cudaGraphGetNodes(graph, nullptr, &graph_nodes);
        e = cudaGraphInstantiate(&graph_exec, graph, 0);
        if (e != cudaSuccess) {
            std::cerr << "[graph] instantiate failed: " << cudaGetErrorString(e) << "\n";
            cudaGetLastError();
            cudaGraphDestroy(std::exchange(graph, nullptr));
            graph_exec = nullptr;
            return false;
        }
        return true;
    };

    while (true) {
        SC_RANGE("frame", 0xFF808080);
        // ---- queue all GPU work for frame `cur` (nothing here blocks the CPU)
        SC_PUSH("queue GPU work", 0xFF9050E0);
        const auto t_loop = Clock::now();
        auto lap = [](Clock::time_point& t) {  // ms since t, and restart t
            const auto now = Clock::now();
            const double ms = std::chrono::duration<double, std::milli>(now - t).count();
            t = now;
            return ms;
        };
        auto t_mark = t_loop;
        CUDA_CHECK(cudaEventRecord(ev[0], stream));
        if (gpu_in) {
#ifdef SC_HAVE_GST_CUDA
            // Zero-copy: NVDEC's NV12 surface (device pointers) -> BGR d_frame.
            sc::launch_nv12_to_bgr(gf[cur].y, gf[cur].y_pitch, gf[cur].uv, gf[cur].uv_pitch, width,
                                   height, d_frame, d_pitch, yuv, stream);
#endif
        } else {
            CUDA_CHECK(cudaMemcpy2DAsync(d_frame, d_pitch, h_pinned[cur], host_stride, host_stride,
                                         height, cudaMemcpyHostToDevice, stream));
        }
        CUDA_CHECK(cudaEventRecord(ev[1], stream));
        // TensorRT does lazy set-up on its first enqueue, so frame 0 always runs
        // normally; the graph is recorded on frame 1 and replayed from then on.
        if (graph_on && frame_index >= 1 && !graph_exec) {
            if (capture_graph()) {
                std::cout << "[graph] recorded preprocess + light + TensorRT + NMS as a CUDA graph ("
                          << graph_nodes << " nodes)" << std::endl;
            } else {
                std::cout << "[graph] capture not possible, continuing without CUDA graph" << std::endl;
                graph_on = false;
            }
        }
        if (graph_exec) {
            CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));  // the whole frame in one call
            CUDA_CHECK(cudaEventRecord(ev[2], stream));
            CUDA_CHECK(cudaEventRecord(ev[3], stream));
        } else {
            enqueue_preprocess();
            CUDA_CHECK(cudaEventRecord(ev[2], stream));
            if (!engine.enqueue(stream)) {
                std::cerr << "TensorRT enqueue failed\n";
                return 1;
            }
            CUDA_CHECK(cudaEventRecord(ev[3], stream));
            post.enqueue(engine.output(), lb, width, height, stream);
        }
        CUDA_CHECK(cudaEventRecord(ev[4], stream));
        // GPU input: bring the picture back only if something will draw on it.
        const bool want_preview = !args.preview.empty() && frame_index % args.preview_every == 0;
        const bool need_image = !gpu_in || sink_ok || want_preview;
        if (gpu_in && need_image)
            CUDA_CHECK(cudaMemcpy2DAsync(h_pinned[cur], host_stride, d_frame, d_pitch, host_stride,
                                         height, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaEventRecord(ev[5], stream));

        // ---- meanwhile, the CPU decodes the next frame into the other buffer
        SC_POP();
        const double enqueue_ms = lap(t_mark);
        SC_PUSH("get next frame", 0xFF0090FF);
        const long loops_before = loops;
        const auto t_read = Clock::now();
        bool more = args.max_frames < 0 || frame_index + 1 < args.max_frames;
        if (more && gpu_in) {
#ifdef SC_HAVE_GST_CUDA
            more = read_next_gpu(*gpu_source, cfg.video, args.loop, gf[1 - cur], loops);
            pts[1 - cur] = gf[1 - cur].pts_sec;
#endif
        } else if (more) {
            more = read_next(*source, cfg.video, args.loop, h_pinned[1 - cur], host_stride,
                             pts[1 - cur], loops);
        }
        const double read_ms =
            std::chrono::duration<double, std::milli>(Clock::now() - t_read).count();
        if (args.duration_sec > 0 &&
            std::chrono::duration<double>(Clock::now() - t_start).count() >= args.duration_sec)
            more = false;

        SC_POP();
        t_mark = Clock::now();
        SC_PUSH("wait for GPU", 0xFFE04040);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        SC_POP();
        const double sync_ms = lap(t_mark);
#ifdef SC_HAVE_GST_CUDA
        if (gpu_in) gpu_source->release(gf[cur]);  // our kernels are done: NVDEC may reuse it
#endif

        // ---- CPU logic on the results of frame `cur`
        SC_PUSH("track + rules", 0xFF30B030);
        const std::vector<sc::Detection> dets = post.collect();
        const sc::LightState light = light_clf ? light_clf->update() : sc::LightState::Unknown;
        std::vector<sc::Track>& tracks = tracker.update(dets);
        // Files: frame number / fps (the video's own clock, stable across loops).
        // Live streams: the camera's timestamps, since frames can be dropped.
        double t_sec = frame_index / video_fps;
        if (is_stream(cfg.video) && pts[cur] >= 0) {
            if (first_pts < 0) first_pts = pts[cur];
            t_sec = pts[cur] - first_pts;
        }
        std::vector<sc::ViolationEvent> events;
        if (monitor)
            events = monitor->update(tracks, tracker.min_hits(), light, cfg.yellow_is_violation,
                                     static_cast<int>(frame_index), t_sec);

        SC_POP();
        const double logic_ms = lap(t_mark);
        float ms[5];
        for (int i = 0; i < 5; ++i) CUDA_CHECK(cudaEventElapsedTime(&ms[i], ev[i], ev[i + 1]));
        const double gpu_ms = ms[0] + ms[1] + ms[2] + ms[3] + ms[4];

        // ---- draw + write
        cv::Mat& frame = host_frame[cur];
        SC_PUSH("draw", 0xFFE0A000);
        // GPU input without output: draw only when a violation needs a snapshot.
        // d_frame still holds this frame (nothing new is queued yet), so copy it now.
        if (gpu_in && !need_image && !events.empty())
            CUDA_CHECK(cudaMemcpy2D(h_pinned[cur], host_stride, d_frame, d_pitch, host_stride,
                                    height, cudaMemcpyDeviceToHost));
        if (need_image || !events.empty()) {
            sc::draw_scene(frame, cfg, light);
            sc::draw_tracks(frame, tracks, tracker.min_hits());
            hud.frame_index = static_cast<int>(frame_index);
            hud.gpu_ms = gpu_ms;
            hud.light = light;
            hud.crossings = monitor ? monitor->total_crossings() : 0;
            hud.violations = monitor ? monitor->total_violations() : 0;
            hud.fps = fps_smooth;
            sc::draw_hud(frame, hud);
        }
        SC_POP();
        const double draw_ms = lap(t_mark);

        for (const auto& e : events) {
            std::ostringstream name;
            name << "violation_f" << std::setw(6) << std::setfill('0') << e.frame_index << "_id"
                 << e.track_id << ".jpg";
            const fs::path snap = fs::path(cfg.violations_dir) / name.str();
            cv::imwrite(snap.string(), frame);
            csv << e.frame_index << "," << std::fixed << std::setprecision(2) << e.time_sec << ","
                << e.track_id << "," << sc::coco_name(e.class_id) << "," << sc::to_string(e.light)
                << "," << e.box.x << "," << e.box.y << "," << e.box.x + e.box.width << ","
                << e.box.y + e.box.height << "," << snap.filename().string() << "\n";
            std::cout << "[VIOLATION] frame " << e.frame_index << " t=" << std::setprecision(2)
                      << e.time_sec << "s track #" << e.track_id << " ("
                      << sc::coco_name(e.class_id) << ") crossed on " << sc::to_string(e.light)
                      << "\n";
        }
        double events_ms = lap(t_mark);
        double write_ms = 0;
        if (sink_ok) {
            const auto t_write = Clock::now();
            SC_RANGE("hand frame to encoder", 0xFF00B0B0);
            sink_ok = sink->write(h_pinned[cur], host_stride);
            write_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_write).count();
        }
        t_mark = Clock::now();
        if (!args.preview.empty() && (frame_index % args.preview_every == 0 || !events.empty()))
            write_preview(frame, args.preview);
        if (!events.empty()) csv.flush();
        events_ms += lap(t_mark);

        // ---- live mode: wait so frames are processed at the camera's own speed
        if (pace) std::this_thread::sleep_until(t_start + frame_period * (frame_index + 1));

        // ---- timing
        const auto t_now = Clock::now();
        const double wall_ms = std::chrono::duration<double, std::milli>(t_now - t_prev).count();
        t_prev = t_now;
        const double inst_fps = wall_ms > 0 ? 1000.0 / wall_ms : 0.0;
        fps_smooth = fps_smooth == 0.0 ? inst_fps : 0.9 * fps_smooth + 0.1 * inst_fps;
        if (frame_index >= kWarmupFrames) {
            stats.upload += ms[0];
            stats.preprocess += ms[1];
            stats.inference += ms[2];
            stats.postprocess += ms[3];
            stats.download += ms[4];
            stats.gpu_total += gpu_ms;
            stats.wall += wall_ms;
            stats.enqueue += enqueue_ms;
            stats.read += read_ms;
            stats.sync_wait += sync_ms;
            stats.logic += logic_ms;
            stats.draw += draw_ms;
            stats.events += events_ms;
            stats.write += write_ms;
            stats.frames++;
        }
        if (frame_index % 100 == 0)
            std::cout << "[frame " << frame_index << "] dets=" << dets.size()
                      << " tracks=" << tracks.size() << " light=" << sc::to_string(light)
                      << " gpu=" << std::setprecision(2) << gpu_ms << "ms fps=" << fps_smooth
                      << "\n";

        ++frame_index;
        if (!more) break;
        // The video restarted: old tracks must not be matched to the first frame
        // again (that could look like a car jumping across the line).
        if (loops != loops_before) tracker.reset();
        cur = 1 - cur;
    }

    if (sink) sink->close();  // finishes the MP4 (GStreamer: EOS -> mp4mux index)

    // ---------------------------------------------------------------- report
    std::ostringstream rep;
    rep << std::fixed << std::setprecision(3);
    rep << "## Timing report\n\n"
        << "GPU: " << prop.name << "  \nVideo: " << width << "x" << height << ", " << frame_index
        << " frames (first " << kWarmupFrames << " excluded)"
        << (pace ? ", real-time pacing ON (wall time includes waiting)" : "")
        << (loops > 0 ? ", looped " + std::to_string(loops) + "x" : "")
        << "  \nVideo I/O: " << in_name << " in, "
        << (sink ? sink->name() : std::string("no output")) << " out"
        << "  \nModel: " << cfg.onnx
        << (cfg.fp16 ? " (TensorRT FP16)" : " (TensorRT FP32)")
        << (graph_exec ? ", replayed as a CUDA graph" : "") << "\n\n";
    if (stats.frames > 0) {
        const double n = static_cast<double>(stats.frames);
        rep << "| Stage | Avg ms / frame |\n|---|---|\n"
            << (gpu_in ? "| Frame into d_frame: NV12->BGR kernel (zero-copy, no upload) | "
                       : "| Frame into d_frame: H2D upload (pinned) | ")
            << stats.upload / n << " |\n";
        if (graph_exec) {
            rep << "| Preprocess + light + TensorRT + NMS (one CUDA graph, " << graph_nodes
                << " nodes) | " << (stats.preprocess + stats.inference + stats.postprocess) / n
                << " |\n";
        } else {
            rep << "| Preprocess + light kernels | " << stats.preprocess / n << " |\n"
                << "| TensorRT inference | " << stats.inference / n << " |\n"
                << "| Decode + sort + NMS kernels | " << stats.postprocess / n << " |\n";
        }
        rep
            << "| Frame back to CPU for drawing (D2H, gst-cuda only) | " << stats.download / n
            << " |\n"
            << "| **GPU total** | **" << stats.gpu_total / n << "** |\n"
            << "| End-to-end wall time (incl. decode/encode) | " << stats.wall / n << " |\n\n"
            << "End-to-end FPS: **" << std::setprecision(1) << 1000.0 * n / stats.wall
            << "**  \nGPU-only throughput: " << 1000.0 * n / stats.gpu_total << " FPS\n\n";

        // Where the main thread spends each frame. The GPU runs while the CPU
        // reads the next frame; "wait for GPU" is only the part not hidden by that.
        struct Row { const char* name; double ms; };
        const Row rows[] = {
            {"Queue GPU work (enqueue)", stats.enqueue / n},
            {"Get next decoded frame (overlaps GPU)", stats.read / n},
            {"Wait for GPU to finish (not hidden)", stats.sync_wait / n},
            {"Tracker + light + stop-line rule", stats.logic / n},
            {"Draw boxes, line, HUD", stats.draw / n},
            {"Hand frame to encoder", stats.write / n},
            {"Snapshots, CSV, preview", stats.events / n},
        };
        double sum = 0;
        const Row* top = &rows[0];
        for (const Row& r : rows) {
            sum += r.ms;
            if (r.ms > top->ms) top = &r;
        }
        const double wall = stats.wall / n;
        rep << std::setprecision(3) << "### Main thread, per frame\n\n"
            << "| Step | ms | share |\n|---|---|---|\n";
        for (const Row& r : rows)
            rep << "| " << r.name << " | " << r.ms << " | " << std::setprecision(1)
                << 100.0 * r.ms / wall << "% |\n" << std::setprecision(3);
        rep << "| Other (loop, logging) | " << std::max(0.0, wall - sum) << " | " << std::setprecision(1)
            << 100.0 * std::max(0.0, wall - sum) / wall << "% |\n" << std::setprecision(3)
            << "| **Wall time** | **" << wall << "** | 100% |\n\n";
        // The rows above are main-thread (CPU) time. The GPU works in parallel with
        // them; if it is busy for most of the frame, the GPU itself is the limit.
        const double gpu_share = stats.gpu_total / stats.wall;
        if (!pace && gpu_share >= 0.9)
            rep << "Bottleneck: **GPU** (busy " << std::setprecision(0) << 100.0 * gpu_share
                << "% of each frame: " << std::setprecision(3) << stats.gpu_total / n << " ms of "
                << wall << " ms)\n\n";
        else
            rep << "Bottleneck: **" << top->name << "** (" << top->ms << " ms of " << wall
                << " ms per frame; GPU busy " << std::setprecision(0) << 100.0 * gpu_share << "%)"
                << (pace ? " - real-time pacing ON: wall time includes waiting" : "") << "\n\n"
                << std::setprecision(3);
    }
    if (monitor)
        rep << "Stop-line crossings: " << monitor->total_crossings()
            << "  \nRed-light violations: " << monitor->total_violations() << "  \n";
    rep << "Frames copied once more on the CPU into pinned memory: "
        << (gpu_in ? 0L : source->extra_copies())
        << "\n";
    std::cout << "\n" << rep.str();
    std::ofstream(fs::path(cfg.violations_dir) / "timings.md") << rep.str();

    for (auto& e : ev) cudaEventDestroy(e);
#ifdef SC_HAVE_GST_CUDA
    if (gpu_in) {
        gpu_source->release(gf[0]);
        gpu_source->release(gf[1]);
    }
#endif
    if (graph_exec) cudaGraphExecDestroy(graph_exec);
    if (graph) cudaGraphDestroy(graph);
    for (auto* p : h_pinned) cudaFreeHost(p);
    cudaFree(d_frame);
    cudaStreamDestroy(stream);
    return 0;
}
