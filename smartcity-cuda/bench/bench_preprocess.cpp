// Benchmark: fused CUDA preprocess kernel vs. the usual OpenCV CPU chain
//   resize -> copyMakeBorder -> cvtColor -> convertTo(/255) -> split to CHW
// Also checks that both produce (almost) the same tensor.
//
// Usage: bench_preprocess [--video in.mp4 | --size 1920x1080] [--iters 200] [--net 640]

#include <cuda_runtime.h>

#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "cuda/cuda_utils.hpp"
#include "cuda/preprocess.hpp"

using Clock = std::chrono::steady_clock;

namespace {

void cpu_preprocess(const cv::Mat& bgr, const sc::LetterboxInfo& lb, std::vector<float>& out) {
    cv::Mat resized, padded, rgb, f32;
    cv::resize(bgr, resized, cv::Size(lb.new_w, lb.new_h), 0, 0, cv::INTER_LINEAR);
    cv::copyMakeBorder(resized, padded, lb.pad_y, lb.dst_h - lb.new_h - lb.pad_y, lb.pad_x,
                       lb.dst_w - lb.new_w - lb.pad_x, cv::BORDER_CONSTANT,
                       cv::Scalar(114, 114, 114));
    cv::cvtColor(padded, rgb, cv::COLOR_BGR2RGB);
    rgb.convertTo(f32, CV_32FC3, 1.0 / 255.0);
    const int plane = lb.dst_w * lb.dst_h;
    out.resize(3 * plane);
    std::vector<cv::Mat> ch = {cv::Mat(lb.dst_h, lb.dst_w, CV_32F, out.data()),
                               cv::Mat(lb.dst_h, lb.dst_w, CV_32F, out.data() + plane),
                               cv::Mat(lb.dst_h, lb.dst_w, CV_32F, out.data() + 2 * plane)};
    cv::split(f32, ch);
}

}  // namespace

int main(int argc, char** argv) {
    std::string video;
    int w = 1920, h = 1080, iters = 200, net = 640;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        if (k == "--video" && i + 1 < argc) video = argv[++i];
        else if (k == "--size" && i + 1 < argc) std::sscanf(argv[++i], "%dx%d", &w, &h);
        else if (k == "--iters" && i + 1 < argc) iters = std::stoi(argv[++i]);
        else if (k == "--net" && i + 1 < argc) net = std::stoi(argv[++i]);
    }

    cv::Mat frame;
    if (!video.empty()) {
        cv::VideoCapture cap(video);
        if (!cap.read(frame)) {
            std::cerr << "cannot read " << video << "\n";
            return 1;
        }
        w = frame.cols;
        h = frame.rows;
    } else {
        frame.create(h, w, CV_8UC3);
        cv::randu(frame, 0, 255);
    }
    const sc::LetterboxInfo lb = sc::compute_letterbox(w, h, net, net);

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::cout << "GPU: " << prop.name << " | input " << w << "x" << h << " -> " << net << "x"
              << net << " | " << iters << " iterations\n\n";

    // ---- CPU
    std::vector<float> cpu_out;
    cpu_preprocess(frame, lb, cpu_out);  // warm-up
    auto t0 = Clock::now();
    for (int i = 0; i < iters; ++i) cpu_preprocess(frame, lb, cpu_out);
    const double cpu_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / iters;

    // ---- GPU
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    uint8_t *h_pinned = nullptr, *d_src = nullptr;
    size_t pitch = 0;
    float* d_dst = nullptr;
    const size_t bytes = static_cast<size_t>(w) * h * 3;
    CUDA_CHECK(cudaHostAlloc(&h_pinned, bytes, cudaHostAllocDefault));
    std::memcpy(h_pinned, frame.data, bytes);
    CUDA_CHECK(cudaMallocPitch(&d_src, &pitch, static_cast<size_t>(w) * 3, h));
    CUDA_CHECK(cudaMalloc(&d_dst, 3ull * net * net * sizeof(float)));

    auto upload = [&] {
        CUDA_CHECK(cudaMemcpy2DAsync(d_src, pitch, h_pinned, static_cast<size_t>(w) * 3,
                                     static_cast<size_t>(w) * 3, h, cudaMemcpyHostToDevice, stream));
    };
    upload();
    sc::launch_preprocess(d_src, w, h, pitch, d_dst, lb, stream);  // warm-up
    CUDA_CHECK(cudaStreamSynchronize(stream));

    sc::GpuTimer timer;
    timer.start(stream);
    for (int i = 0; i < iters; ++i) sc::launch_preprocess(d_src, w, h, pitch, d_dst, lb, stream);
    timer.stop(stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const double kernel_ms = timer.elapsed_ms() / iters;

    timer.start(stream);
    for (int i = 0; i < iters; ++i) {
        upload();
        sc::launch_preprocess(d_src, w, h, pitch, d_dst, lb, stream);
    }
    timer.stop(stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const double upload_kernel_ms = timer.elapsed_ms() / iters;

    // ---- correctness
    std::vector<float> gpu_out(3ull * net * net);
    CUDA_CHECK(cudaMemcpy(gpu_out.data(), d_dst, gpu_out.size() * sizeof(float),
                          cudaMemcpyDeviceToHost));
    double max_diff = 0, sum_diff = 0;
    for (size_t i = 0; i < gpu_out.size(); ++i) {
        const double d = std::fabs(gpu_out[i] - cpu_out[i]);
        max_diff = std::max(max_diff, d);
        sum_diff += d;
    }

    // Effective bandwidth of the kernel: bytes read (source) + bytes written (tensor).
    const double gb = (static_cast<double>(bytes) + 3.0 * net * net * 4.0) / 1e9;
    std::cout << std::fixed << std::setprecision(3)
              << "| Method | ms / frame | Speed-up vs CPU |\n|---|---|---|\n"
              << "| OpenCV CPU (5 passes) | " << cpu_ms << " | 1.0x |\n"
              << "| CUDA fused kernel | " << kernel_ms << " | " << std::setprecision(1)
              << cpu_ms / kernel_ms << "x |\n"
              << std::setprecision(3) << "| CUDA upload (pinned) + kernel | " << upload_kernel_ms
              << " | " << std::setprecision(1) << cpu_ms / upload_kernel_ms << "x |\n\n"
              << std::setprecision(1) << "Kernel effective bandwidth: " << gb / (kernel_ms / 1e3)
              << " GB/s\n"
              << std::setprecision(5) << "Max |GPU - CPU| = " << max_diff
              << ", mean = " << sum_diff / gpu_out.size()
              << "  (small differences come from resize rounding)\n";

    cudaFree(d_dst);
    cudaFree(d_src);
    cudaFreeHost(h_pinned);
    cudaStreamDestroy(stream);
    return 0;
}
