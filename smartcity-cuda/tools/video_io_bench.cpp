// CPU-only test of the video input/output layer (no CUDA needed: runs on a Mac).
// Reads a video with the chosen backend, draws the frame number on each frame
// (like the real app's overlay), writes it out, and times both sides.
//
//   video_io_bench --video data/car-detection.mp4 --backend gst    --output out_gst.mp4
//   video_io_bench --video data/car-detection.mp4 --backend opencv --output out_cv.mp4
//   video_io_bench --video data/car-detection.mp4 --loops 2        (tests rewinding)
//   video_io_bench --video rtsp://... --max-frames 300 --no-output
//   video_io_bench --video x.mp4 --gst-sink "videoconvert ! autovideosink"   (show on screen)

#include <opencv2/imgproc.hpp>

#include <chrono>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "video/frame_io.hpp"

using Clock = std::chrono::steady_clock;

int main(int argc, char** argv) {
    std::string video, output, backend_s = sc::gstreamer_available() ? "gst" : "opencv";
    sc::GstOptions gopt;
    long max_frames = -1;
    int loops = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto val = [&]() { return i + 1 < argc ? std::string(argv[++i]) : std::string(); };
        if (k == "--video") video = val();
        else if (k == "--output") output = val();
        else if (k == "--no-output") output.clear();
        else if (k == "--backend") backend_s = val();
        else if (k == "--max-frames") max_frames = std::stol(val());
        else if (k == "--loops") loops = std::stoi(val());
        else if (k == "--gst-source") gopt.source_pipeline = val();
        else if (k == "--gst-sink") gopt.sink_pipeline = val();
        else if (k == "--gst-encoder") gopt.encoder = val();
        else {
            std::cerr << "usage: video_io_bench --video <path|uri> [--backend gst|opencv] "
                         "[--output out.mp4] [--max-frames N] [--loops N]\n"
                         "       [--gst-source PIPE] [--gst-sink PIPE] [--gst-encoder ENC]\n";
            return 1;
        }
    }
    sc::VideoBackend backend;
    if (video.empty() || !sc::parse_backend(backend_s, backend)) {
        std::cerr << "need --video and --backend gst|opencv\n";
        return 1;
    }

    auto src = sc::make_source(backend, gopt);
    if (!src || !src->open(video)) return 1;
    const int w = src->width(), h = src->height();
    const double fps = src->fps() > 0 ? src->fps() : 25.0;
    std::cout << "[in ] " << src->name() << ": " << w << "x" << h << " @ " << fps << " fps\n";

    std::unique_ptr<sc::FrameSink> sink;
    if (!output.empty() || !gopt.sink_pipeline.empty()) {
        const std::filesystem::path out_dir = std::filesystem::path(output).parent_path();
        if (!out_dir.empty()) std::filesystem::create_directories(out_dir);
        sink = sc::make_sink(backend, gopt);
        if (!sink || !sink->open(output, w, h, fps)) return 1;
        std::cout << "[out] " << sink->name() << "\n";
    }

    // Packed BGR buffer, as in the app (there it is pinned memory).
    const size_t stride = static_cast<size_t>(w) * 3;
    std::vector<uint8_t> buf(stride * h);
    cv::Mat frame(h, w, CV_8UC3, buf.data(), stride);

    double read_ms = 0, write_ms = 0, first_pts = -1, last_pts = -1;
    long n = 0, done_loops = 0;
    const auto t0 = Clock::now();
    while (max_frames < 0 || n < max_frames) {
        double pts = -1;
        auto a = Clock::now();
        bool ok = src->read(buf.data(), stride, pts);
        if (!ok && done_loops < loops) {
            ++done_loops;
            std::cout << "[in ] end of video after " << n << " frames, rewinding (" << done_loops
                      << ")\n";
            ok = src->restart() && src->read(buf.data(), stride, pts);
        }
        read_ms += std::chrono::duration<double, std::milli>(Clock::now() - a).count();
        if (!ok) break;
        if (first_pts < 0) first_pts = pts;
        last_pts = pts;

        cv::putText(frame, "frame " + std::to_string(n), {20, 40}, cv::FONT_HERSHEY_SIMPLEX, 1.0,
                    {0, 0, 255}, 2);
        if (sink) {
            a = Clock::now();
            if (!sink->write(buf.data(), stride)) break;
            write_ms += std::chrono::duration<double, std::milli>(Clock::now() - a).count();
        }
        ++n;
    }
    const auto a = Clock::now();
    if (sink) sink->close();
    const double close_ms = std::chrono::duration<double, std::milli>(Clock::now() - a).count();
    const double total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();

    std::cout << std::fixed << std::setprecision(3) << "frames:            " << n << "\n"
              << "loops:             " << done_loops << "\n"
              << "pts first/last:    " << first_pts << " / " << last_pts << " s\n"
              << "read  ms/frame:    " << (n ? read_ms / n : 0) << "  (wait for decoded frame + copy)\n"
              << "write ms/frame:    " << (n ? write_ms / n : 0) << "  (hand frame to encoder)\n"
              << "close (finish) ms: " << close_ms << "\n"
              << "total ms:          " << total_ms << "  -> " << std::setprecision(1)
              << (total_ms > 0 ? 1000.0 * n / total_ms : 0) << " fps end to end\n"
              << "extra CPU copies:  " << src->extra_copies() << "\n";
    return n > 0 ? 0 : 1;
}
