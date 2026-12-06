// Step 3 playground: pinned memory, CUDA streams, and CPU/GPU overlap.
// Needs an NVIDIA GPU (run on Kaggle). Only CUDA + OpenCV, no TensorRT.
//
// Build & run (from the repo root):
//   nvcc -O2 -std=c++17 -arch=sm_75 -Isrc examples/step3_streams.cu src/cuda/preprocess.cu \
//        -o step3 $(pkg-config --cflags --libs opencv4)
//   ./step3 <video.mp4> [frames=300] [gpu_work=100]
//
// gpu_work = how many times the preprocess kernel runs per frame. 100 x ~0.035 ms
// is about 3.5 ms, roughly what YOLOv8n will cost later - so we can study the
// pipeline now, before TensorRT is added. Try gpu_work=1 too.
//
// Part 1: copy speed CPU -> GPU, pageable (normal malloc) vs pinned memory
// Part 2: the same video pipeline, written two ways:
//   SERIAL     : read frame -> copy -> GPU work -> wait -> next frame
//   OVERLAPPED : GPU works on frame N while the CPU already decodes frame N+1

#include <cuda_runtime.h>

#include <opencv2/videoio.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "cuda/cuda_utils.hpp"
#include "cuda/preprocess.hpp"

using Clock = std::chrono::steady_clock;

static double ms_since(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

// Decode straight into a pinned buffer (copy only if OpenCV insists on its own buffer).
static bool read_into(cv::VideoCapture& cap, cv::Mat& dst) {
    cv::Mat view = dst;
    if (!cap.read(view) || view.empty()) return false;
    if (view.data != dst.data) {
        if (view.size() != dst.size() || view.type() != dst.type()) return false;
        view.copyTo(dst);
    }
    return true;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: step3 <video> [frames=300] [gpu_work=100]\n");
        return 1;
    }
    const std::string video = argv[1];
    const int max_frames = argc > 2 ? std::atoi(argv[2]) : 300;
    const int gpu_work = argc > 3 ? std::atoi(argv[3]) : 100;

    cv::VideoCapture probe(video);
    if (!probe.isOpened()) {
        std::printf("cannot open %s\n", video.c_str());
        return 1;
    }
    const int W = static_cast<int>(probe.get(cv::CAP_PROP_FRAME_WIDTH));
    const int H = static_cast<int>(probe.get(cv::CAP_PROP_FRAME_HEIGHT));
    probe.release();
    const size_t row = static_cast<size_t>(W) * 3;
    const size_t bytes = row * H;
    const sc::LetterboxInfo lb = sc::compute_letterbox(W, H, 640, 640);

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    // =====================================================================
    // Part 1: copy bandwidth, pageable vs pinned
    // =====================================================================
    uint8_t* h_pageable = static_cast<uint8_t*>(std::malloc(bytes));  // normal memory
    uint8_t* h_pinned = nullptr;
    CUDA_CHECK(cudaHostAlloc(&h_pinned, bytes, cudaHostAllocDefault));  // page-locked memory
    std::memset(h_pageable, 1, bytes);
    std::memset(h_pinned, 1, bytes);
    uint8_t* d_flat = nullptr;
    CUDA_CHECK(cudaMalloc(&d_flat, bytes));

    auto copy_ms = [&](const uint8_t* src) {
        const int reps = 50;
        CUDA_CHECK(cudaMemcpyAsync(d_flat, src, bytes, cudaMemcpyHostToDevice, stream));  // warm-up
        CUDA_CHECK(cudaStreamSynchronize(stream));
        sc::GpuTimer t;
        t.start(stream);
        for (int i = 0; i < reps; ++i)
            CUDA_CHECK(cudaMemcpyAsync(d_flat, src, bytes, cudaMemcpyHostToDevice, stream));
        t.stop(stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return t.elapsed_ms() / reps;
    };
    const float pageable_ms = copy_ms(h_pageable);
    const float pinned_ms = copy_ms(h_pinned);

    std::printf("=== Part 1: copy one %dx%d frame (%.2f MB) CPU -> GPU ===\n", W, H, bytes / 1e6);
    std::printf("pageable (malloc)       : %.3f ms  (%.1f GB/s)\n", pageable_ms, bytes / 1e6 / pageable_ms);
    std::printf("pinned (cudaHostAlloc)  : %.3f ms  (%.1f GB/s)  -> %.1fx faster\n\n", pinned_ms,
                bytes / 1e6 / pinned_ms, pageable_ms / pinned_ms);

    // GPU buffers for Part 2
    uint8_t* d_frame = nullptr;
    size_t pitch = 0;
    CUDA_CHECK(cudaMallocPitch(&d_frame, &pitch, row, H));
    float* d_tensor = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tensor, 3ull * 640 * 640 * sizeof(float)));

    auto enqueue_gpu_work = [&]() {
        for (int k = 0; k < gpu_work; ++k)
            sc::launch_preprocess(d_frame, W, H, pitch, d_tensor, lb, stream);
    };

    // =====================================================================
    // Part 2a: SERIAL pipeline - every step waits for the previous one
    // =====================================================================
    double s_decode = 0, s_copy = 0, s_gpu = 0;
    int s_frames = 0;
    {
        cv::VideoCapture cap(video);
        cv::Mat frame;  // normal (pageable) memory
        const auto t_all = Clock::now();
        while (s_frames < max_frames) {
            auto t = Clock::now();
            if (!cap.read(frame)) break;
            s_decode += ms_since(t);

            t = Clock::now();
            CUDA_CHECK(cudaMemcpy2D(d_frame, pitch, frame.data, frame.step, row, H,
                                    cudaMemcpyHostToDevice));  // blocking copy
            s_copy += ms_since(t);

            t = Clock::now();
            enqueue_gpu_work();
            CUDA_CHECK(cudaStreamSynchronize(stream));  // CPU sits idle here
            s_gpu += ms_since(t);
            ++s_frames;
        }
        const double total = ms_since(t_all);
        std::printf("=== Part 2: %d frames, GPU work per frame = %d kernel launches ===\n", s_frames,
                    gpu_work);
        std::printf("SERIAL     : decode %.2f + copy %.2f + GPU %.2f  = %.2f ms/frame  -> %.1f FPS\n",
                    s_decode / s_frames, s_copy / s_frames, s_gpu / s_frames, total / s_frames,
                    1000.0 * s_frames / total);
    }

    // =====================================================================
    // Part 2b: OVERLAPPED pipeline - double buffering with pinned memory
    //   GPU: [copy+work frame 0] [copy+work frame 1] [copy+work frame 2] ...
    //   CPU:        [decode frame 1]   [decode frame 2]   [decode frame 3] ...
    // =====================================================================
    {
        uint8_t* h_buf[2];
        cv::Mat buf[2];
        for (int i = 0; i < 2; ++i) {
            CUDA_CHECK(cudaHostAlloc(&h_buf[i], bytes, cudaHostAllocDefault));
            buf[i] = cv::Mat(H, W, CV_8UC3, h_buf[i]);
        }
        cv::VideoCapture cap(video);
        int frames = 0, cur = 0;
        const auto t_all = Clock::now();
        bool have = read_into(cap, buf[0]);
        while (have && frames < max_frames) {
            // 1. queue GPU work for frame `cur` - these calls return immediately
            CUDA_CHECK(cudaMemcpy2DAsync(d_frame, pitch, h_buf[cur], row, row, H,
                                         cudaMemcpyHostToDevice, stream));
            enqueue_gpu_work();
            // 2. while the GPU is busy, the CPU decodes the NEXT frame into the other buffer
            have = (frames + 1 < max_frames) && read_into(cap, buf[1 - cur]);
            // 3. now wait for the GPU (often it is already finished)
            CUDA_CHECK(cudaStreamSynchronize(stream));
            ++frames;
            cur = 1 - cur;
        }
        const double total = ms_since(t_all);
        const double serial_ms = (s_decode + s_copy + s_gpu) / s_frames;
        std::printf("OVERLAPPED : %.2f ms/frame  -> %.1f FPS\n", total / frames, 1000.0 * frames / total);
        std::printf("\nSerial cost  ~ decode + copy + GPU      = %.2f ms\n", serial_ms);
        std::printf("Overlap cost ~ max(decode, copy + GPU)  = %.2f ms (ideal)\n",
                    std::max(s_decode / s_frames, (s_copy + s_gpu) / s_frames));
        for (auto* p : h_buf) cudaFreeHost(p);
    }

    std::free(h_pageable);
    cudaFreeHost(h_pinned);
    cudaFree(d_flat);
    cudaFree(d_frame);
    cudaFree(d_tensor);
    cudaStreamDestroy(stream);
    return 0;
}
