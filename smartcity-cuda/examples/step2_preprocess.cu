// Step 2 playground: your first CUDA kernel - YOLO preprocessing.
// Needs an NVIDIA GPU (run on Kaggle). Only CUDA + OpenCV, no TensorRT.
//
// Build & run (from the repo root):
//   nvcc -O2 -std=c++17 -arch=sm_75 -Isrc examples/step2_preprocess.cu src/cuda/preprocess.cu \
//        -o step2 $(pkg-config --cflags --libs opencv4)
//   ./step2                      # uses a generated test image (1280x720)
//   ./step2 my_photo.jpg         # or any image / the first frame of a video
//
// It writes:
//   step2_input.png   - the original image
//   step2_output.png  - the 640x640 tensor the kernel produced, converted back to
//                       an image so you can SEE the letterbox (grey bars) and resize

#include <cuda_runtime.h>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "cuda/cuda_utils.hpp"
#include "cuda/preprocess.hpp"

// ---------------------------------------------------------------------------
// Part 1: "who am I?" kernel - every thread prints its own coordinates.
// Launched with a tiny grid so you can see how blockIdx / threadIdx map to x, y.
// ---------------------------------------------------------------------------
__global__ void who_am_i_kernel() {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    printf("block(%d,%d) thread(%d,%d) -> pixel x=%d y=%d\n", blockIdx.x, blockIdx.y, threadIdx.x,
           threadIdx.y, x, y);
}

static cv::Mat make_test_image(int w, int h) {
    cv::Mat img(h, w, CV_8UC3);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            img.at<cv::Vec3b>(y, x) = cv::Vec3b(static_cast<uchar>(255 * x / w),   // B grows right
                                                static_cast<uchar>(255 * y / h),   // G grows down
                                                128);                              // R constant
    cv::circle(img, {w / 2, h / 2}, h / 4, {0, 0, 255}, -1);  // red circle (BGR!)
    cv::putText(img, "CUDA step 2", {40, 80}, cv::FONT_HERSHEY_SIMPLEX, 2.0, {255, 255, 255}, 4);
    return img;
}

int main(int argc, char** argv) {
    // ---------------- Part 1: thread indexing
    std::printf("=== Part 1: grid(2,2) x block(4,2) = 32 threads ===\n");
    who_am_i_kernel<<<dim3(2, 2), dim3(4, 2)>>>();
    CUDA_CHECK(cudaDeviceSynchronize());  // wait so the printf output appears now

    // ---------------- Part 2: load an image on the CPU (host)
    cv::Mat src;
    if (argc > 1) {
        src = cv::imread(argv[1]);
        if (src.empty()) {  // maybe it's a video: take the first frame
            cv::VideoCapture cap(argv[1]);
            cap.read(src);
        }
        if (src.empty()) {
            std::fprintf(stderr, "cannot read %s\n", argv[1]);
            return 1;
        }
    } else {
        src = make_test_image(1280, 720);
    }
    cv::imwrite("step2_input.png", src);
    const int W = src.cols, H = src.rows;
    const int NET = 640;

    const sc::LetterboxInfo lb = sc::compute_letterbox(W, H, NET, NET);
    std::printf("\n=== Part 2: letterbox %dx%d -> %dx%d ===\n", W, H, NET, NET);
    std::printf("scale=%.4f  resized=%dx%d  pad_x=%d  pad_y=%d\n", lb.scale, lb.new_w, lb.new_h,
                lb.pad_x, lb.pad_y);

    // ---------------- Part 3: copy image CPU -> GPU
    uint8_t* d_src = nullptr;
    size_t pitch = 0;
    CUDA_CHECK(cudaMallocPitch(&d_src, &pitch, W * 3, H));  // rows padded for alignment
    std::printf("row bytes=%d  GPU pitch=%zu (padding %zu bytes/row)\n", W * 3, pitch,
                pitch - W * 3);
    CUDA_CHECK(cudaMemcpy2D(d_src, pitch, src.data, src.step, W * 3, H, cudaMemcpyHostToDevice));

    float* d_dst = nullptr;
    const size_t out_count = 3ull * NET * NET;
    CUDA_CHECK(cudaMalloc(&d_dst, out_count * sizeof(float)));

    // ---------------- Part 4: run the kernel and time it
    sc::launch_preprocess(d_src, W, H, pitch, d_dst, lb, 0);  // warm-up (first launch is slow)
    CUDA_CHECK(cudaDeviceSynchronize());

    const int iters = 100;
    sc::GpuTimer timer;
    timer.start(0);
    for (int i = 0; i < iters; ++i) sc::launch_preprocess(d_src, W, H, pitch, d_dst, lb, 0);
    timer.stop(0);
    CUDA_CHECK(cudaDeviceSynchronize());
    const float gpu_ms = timer.elapsed_ms() / iters;

    // ---------------- Part 5: same work on the CPU with OpenCV, for comparison
    auto cpu_once = [&](std::vector<float>& out) {
        cv::Mat resized, padded, rgb, f32;
        cv::resize(src, resized, {lb.new_w, lb.new_h});
        cv::copyMakeBorder(resized, padded, lb.pad_y, NET - lb.new_h - lb.pad_y, lb.pad_x,
                           NET - lb.new_w - lb.pad_x, cv::BORDER_CONSTANT, {114, 114, 114});
        cv::cvtColor(padded, rgb, cv::COLOR_BGR2RGB);
        rgb.convertTo(f32, CV_32FC3, 1 / 255.0);
        out.resize(out_count);
        std::vector<cv::Mat> planes;
        for (int c = 0; c < 3; ++c) planes.emplace_back(NET, NET, CV_32F, out.data() + c * NET * NET);
        cv::split(f32, planes);
    };
    std::vector<float> cpu_out;
    cpu_once(cpu_out);
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) cpu_once(cpu_out);
    const double cpu_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;

    // ---------------- Part 6: copy result GPU -> CPU and check it
    std::vector<float> gpu_out(out_count);
    CUDA_CHECK(cudaMemcpy(gpu_out.data(), d_dst, out_count * sizeof(float), cudaMemcpyDeviceToHost));
    double max_diff = 0;
    for (size_t i = 0; i < out_count; ++i)
        max_diff = std::max(max_diff, static_cast<double>(std::fabs(gpu_out[i] - cpu_out[i])));

    std::printf("\n=== Part 3: results ===\n");
    std::printf("CPU OpenCV : %.3f ms\n", cpu_ms);
    std::printf("GPU kernel : %.3f ms   (%.1fx faster)\n", gpu_ms, cpu_ms / gpu_ms);
    std::printf("max |GPU-CPU| = %.5f  (%s)\n", max_diff, max_diff < 0.02 ? "OK" : "CHECK!");

    // Show a few tensor values: centre pixel, and a pixel in the grey padding.
    auto val = [&](int c, int y, int x) { return gpu_out[c * NET * NET + y * NET + x]; };
    std::printf("centre pixel (320,320): R=%.3f G=%.3f B=%.3f\n", val(0, 320, 320), val(1, 320, 320),
                val(2, 320, 320));
    std::printf("padding pixel (320,5) : R=%.3f G=%.3f B=%.3f  (114/255 = %.3f)\n", val(0, 5, 320),
                val(1, 5, 320), val(2, 5, 320), 114 / 255.0);

    // ---------------- Part 7: turn the CHW float tensor back into a picture
    cv::Mat r(NET, NET, CV_32F, gpu_out.data());
    cv::Mat g(NET, NET, CV_32F, gpu_out.data() + NET * NET);
    cv::Mat b(NET, NET, CV_32F, gpu_out.data() + 2 * NET * NET);
    cv::Mat merged, out8;
    cv::merge(std::vector<cv::Mat>{b, g, r}, merged);  // OpenCV wants BGR to save
    merged.convertTo(out8, CV_8UC3, 255.0);
    cv::imwrite("step2_output.png", out8);
    std::printf("\nwrote step2_input.png and step2_output.png\n");

    cudaFree(d_src);
    cudaFree(d_dst);
    return 0;
}
