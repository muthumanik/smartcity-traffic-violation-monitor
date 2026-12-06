// Step 8: NVDEC zero-copy input.
//
// The frame is decoded by NVDEC and never leaves GPU memory:
//   GStreamer (nvh264dec, CUDA memory, NV12)  --device pointers-->  nv12_to_bgr kernel  -->  d_frame
//
// Compared with the Stage 1 path, this removes per frame:
//   NVDEC -> CPU copy, CPU colour conversion (videoconvert), memcpy into pinned
//   memory, and the 2.76 MB cudaMemcpy2DAsync upload.
//
// --compare also reads every frame through the Stage 1 path (GStreamer ->
// videoconvert -> BGR on the CPU) and reports how different the two BGR
// frames are, to prove the GPU conversion is correct.
//
//   step8_nvdec_zero_copy --video data/video4.mp4 --compare --save 2

#include <cuda_runtime.h>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "cuda/cuda_utils.hpp"
#include "cuda/nv12.hpp"
#include "video/frame_io.hpp"
#include "video/gst_cuda_source.hpp"

using Clock = std::chrono::steady_clock;

int main(int argc, char** argv) {
    std::string video = "data/video4.mp4";
    long max_frames = -1;
    int save = 0;
    bool compare = false;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        if (k == "--video" && i + 1 < argc) video = argv[++i];
        else if (k == "--frames" && i + 1 < argc) max_frames = std::stol(argv[++i]);
        else if (k == "--save" && i + 1 < argc) save = std::stoi(argv[++i]);
        else if (k == "--compare") compare = true;
        else {
            std::cerr << "usage: step8_nvdec_zero_copy [--video f.mp4] [--frames N] [--save K] [--compare]\n";
            return 1;
        }
    }

    // 1. CUDA first: GStreamer will be handed this same context.
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaFree(nullptr));

    // 2. GPU source.
    sc::GstCudaFrameSource src;
    if (!src.open(video)) return 1;
    const int w = src.width(), h = src.height();
    const sc::ColourInfo& col = src.colour();
    std::cout << "[step8] " << w << "x" << h << " @ " << src.fps() << " fps, colour " << col.name
              << " (Kr=" << col.kr << ", Kb=" << col.kb
              << (col.full_range ? ", full range)" : ", limited range)") << "\n";
    const sc::YuvToRgb coef = sc::make_yuv_to_rgb(col.kr, col.kb, col.full_range);

    // 3. Same pitched BGR buffer the app uses (d_frame).
    uint8_t* d_bgr = nullptr;
    size_t d_pitch = 0;
    CUDA_CHECK(cudaMallocPitch(&d_bgr, &d_pitch, static_cast<size_t>(w) * 3, h));
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    const size_t host_stride = static_cast<size_t>(w) * 3;
    uint8_t* h_gpu = nullptr;  // pinned, to look at the GPU result
    CUDA_CHECK(cudaMallocHost(&h_gpu, host_stride * h));

    // 4. Optional reference: the Stage 1 CPU path.
    std::unique_ptr<sc::FrameSource> ref;
    std::vector<uint8_t> h_ref;
    if (compare) {
        ref = sc::make_source(sc::VideoBackend::GStreamer, sc::GstOptions{});
        if (!ref || !ref->open(video) || ref->width() != w || ref->height() != h) {
            std::cerr << "cannot open the reference path\n";
            return 1;
        }
        h_ref.resize(host_stride * h);
    }

    double acquire_ms = 0, kernel_ms = 0, diff_sum = 0;
    double worst_frame_diff = 0;
    long frames = 0, big_diff_px = 0, compared = 0;
    int max_diff = 0;
    const auto t_start = Clock::now();
    while (max_frames < 0 || frames < max_frames) {
        sc::GpuFrame f;
        const auto a = Clock::now();
        if (!src.acquire(f)) break;
        acquire_ms += std::chrono::duration<double, std::milli>(Clock::now() - a).count();
        if (frames == 0)
            std::cout << "[step8] decoder: " << src.decoders() << "\n[step8] first frame: Y="
                      << static_cast<const void*>(f.y) << " pitch " << f.y_pitch
                      << ", UV=" << static_cast<const void*>(f.uv) << " pitch " << f.uv_pitch
                      << "  (device pointers)\n";

        CUDA_CHECK(cudaEventRecord(e0, stream));
        sc::launch_nv12_to_bgr(f.y, f.y_pitch, f.uv, f.uv_pitch, w, h, d_bgr, d_pitch, coef, stream);
        CUDA_CHECK(cudaEventRecord(e1, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        src.release(f);  // our kernel has finished reading: give the surface back
        float ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        if (frames >= 10) kernel_ms += ms;  // skip warm-up

        const bool want_host = compare || frames < save;
        if (want_host)
            CUDA_CHECK(cudaMemcpy2D(h_gpu, host_stride, d_bgr, d_pitch, host_stride, h,
                                    cudaMemcpyDeviceToHost));
        if (compare) {
            double pts = -1;
            if (!ref->read(h_ref.data(), host_stride, pts)) {
                std::cerr << "reference path ended early\n";
                break;
            }
            long sum = 0;
            for (size_t i = 0; i < host_stride * h; ++i) {
                const int d = std::abs(int(h_gpu[i]) - int(h_ref[i]));
                sum += d;
                if (d > max_diff) max_diff = d;
                if (d > 16) ++big_diff_px;
            }
            const double mean = double(sum) / (host_stride * h);
            diff_sum += mean;
            if (mean > worst_frame_diff) worst_frame_diff = mean;
            ++compared;
        }
        if (frames < save) {
            const cv::Mat gpu(h, w, CV_8UC3, h_gpu, host_stride);
            std::string name = "step8_gpu_frame" + std::to_string(frames) + ".png";
            if (compare) {  // left: GPU path, right: CPU path
                cv::Mat both;
                cv::hconcat(gpu, cv::Mat(h, w, CV_8UC3, h_ref.data(), host_stride), both);
                name = "step8_gpu_vs_cpu_frame" + std::to_string(frames) + ".png";
                cv::imwrite(name, both);
            } else {
                cv::imwrite(name, gpu);
            }
            std::cout << "[step8] saved " << name << "\n";
        }
        ++frames;
    }
    const double total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();

    std::cout << std::fixed << std::setprecision(3) << "\nframes:                     " << frames
              << "\nacquire ms/frame (CPU):     " << (frames ? acquire_ms / frames : 0)
              << "   wait for NVDEC + map device pointer (no copy)"
              << "\nnv12_to_bgr kernel ms:      " << (frames > 10 ? kernel_ms / (frames - 10) : 0)
              << "   (GPU events, first 10 frames skipped)"
              << "\nframes per second:          " << std::setprecision(1)
              << (total_ms > 0 ? 1000.0 * frames / total_ms : 0)
              << (compare ? "   (includes the slow CPU reference + compare)" : "") << "\n";
    if (compared) {
        std::cout << std::setprecision(3) << "\ncompared with the CPU path (" << compared << " frames):"
                  << "\n  mean |GPU - CPU| per channel: " << diff_sum / compared << " (0-255 scale)"
                  << "\n  worst frame mean:            " << worst_frame_diff
                  << "\n  largest single difference:   " << max_diff
                  << "\n  values differing by > 16:    " << std::setprecision(4)
                  << 100.0 * big_diff_px / (double(host_stride) * h * compared) << " %\n";
    }

    cudaFreeHost(h_gpu);
    cudaFree(d_bgr);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaStreamDestroy(stream);
    return frames > 0 ? 0 : 1;
}
