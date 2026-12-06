// Step 4 playground: the traffic-light colour kernel (warp vote + shared memory + atomics).
// Needs an NVIDIA GPU (run on Kaggle). Only CUDA + OpenCV.
//
// Build (from the repo root):
//   nvcc -O2 -std=c++17 -arch=sm_75 -Isrc examples/step4_light.cu src/cuda/light_state.cu \
//        -o step4 $(pkg-config --cflags --libs opencv4)
//
// Run:
//   ./step4                                   Part 1 + 2 only (warp vote demo, synthetic lights)
//   ./step4 video.mp4                         + saves step4_grid.png (frame with a coordinate grid)
//                                               so you can read where the traffic light is
//   ./step4 video.mp4 X Y W H [seconds]       + classifies the light in box (X,Y,W,H) over the video
//                                               and prints every change RED / YELLOW / GREEN

#include <cuda_runtime.h>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include <array>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "cuda/cuda_utils.hpp"
#include "cuda/light_state.hpp"

// ---------------------------------------------------------------------------
// Part 1: what does __ballot_sync do?
// 64 threads = 2 warps. Each thread asks "is my number even?".
// __ballot_sync returns a 32-bit mask: bit i = answer of lane i in this warp.
// __popc counts the 1-bits = how many threads in the warp said yes.
// ---------------------------------------------------------------------------
__global__ void ballot_demo_kernel(const int* values) {
    const int tid = threadIdx.x;
    const int lane = tid % 32;   // position inside the warp (0..31)
    const int warp = tid / 32;   // which warp
    const bool even = (values[tid] % 2) == 0;

    const unsigned int mask = __ballot_sync(0xffffffffu, even);  // all 32 lanes vote
    const int count = __popc(mask);

    if (lane == 0)  // one thread per warp reports
        printf("warp %d: mask = 0x%08x -> %d of 32 threads voted yes\n", warp, mask, count);
}

// Draws a 3-lamp traffic light. lit: 0 = red, 1 = yellow, 2 = green, -1 = all off.
static cv::Mat make_light(int lit) {
    cv::Mat img(240, 120, CV_8UC3, cv::Scalar(30, 30, 30));
    const cv::Scalar on[3] = {{40, 40, 255}, {0, 200, 255}, {120, 255, 60}};  // BGR
    const cv::Scalar off(50, 50, 50);
    for (int i = 0; i < 3; ++i)
        cv::circle(img, {60, 45 + i * 75}, 28, i == lit ? on[i] : off, -1, cv::LINE_AA);
    return img;
}

// Uploads a BGR image and runs the classifier once on the whole image.
static sc::LightState classify_image(const cv::Mat& img, const unsigned int** counts_out,
                                     sc::LightStateClassifier& clf, uint8_t* d_img, size_t pitch,
                                     cudaStream_t s) {
    CUDA_CHECK(cudaMemcpy2D(d_img, pitch, img.data, img.step, img.cols * 3, img.rows,
                            cudaMemcpyHostToDevice));
    clf.enqueue(d_img, img.cols, img.rows, pitch, s);
    CUDA_CHECK(cudaStreamSynchronize(s));
    *counts_out = clf.last_counts();
    return clf.update();
}

int main(int argc, char** argv) {
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    // ======================= Part 1 =======================
    std::printf("=== Part 1: __ballot_sync demo (64 threads = 2 warps) ===\n");
    int h_vals[64];
    for (int i = 0; i < 64; ++i) h_vals[i] = (i < 32) ? i : (i < 40 ? 2 : 1);  // warp 1: 8 evens
    int* d_vals = nullptr;
    CUDA_CHECK(cudaMalloc(&d_vals, sizeof(h_vals)));
    CUDA_CHECK(cudaMemcpy(d_vals, h_vals, sizeof(h_vals), cudaMemcpyHostToDevice));
    ballot_demo_kernel<<<1, 64>>>(d_vals);
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaFree(d_vals);

    // ======================= Part 2 =======================
    std::printf("\n=== Part 2: synthetic traffic lights ===\n");
    {
        uint8_t* d_img = nullptr;
        size_t pitch = 0;
        CUDA_CHECK(cudaMallocPitch(&d_img, &pitch, 120 * 3, 240));
        const char* names[4] = {"all off", "RED lit", "YELLOW lit", "GREEN lit"};
        for (int lit = -1; lit <= 2; ++lit) {
            sc::LightStateClassifier::Params p;
            p.roi_w = 120;
            p.roi_h = 240;
            p.smoothing_frames = 1;  // no smoothing: show the raw answer
            sc::LightStateClassifier clf(p);
            const cv::Mat img = make_light(lit);
            const unsigned int* c = nullptr;
            const sc::LightState s = classify_image(img, &c, clf, d_img, pitch, stream);
            std::printf("%-10s -> red=%5u yellow=%5u green=%5u total=%5u  => %s\n", names[lit + 1],
                        c[0], c[1], c[2], c[3], sc::to_string(s));
            cv::imwrite("step4_synthetic_" + std::to_string(lit + 1) + ".png", img);
        }
        cudaFree(d_img);
    }

    if (argc < 2) return 0;

    // ======================= Part 3 =======================
    const std::string video = argv[1];
    cv::VideoCapture cap(video);
    cv::Mat frame;
    if (!cap.read(frame)) {
        std::printf("cannot read %s\n", video.c_str());
        return 1;
    }
    const double fps = cap.get(cv::CAP_PROP_FPS) > 0 ? cap.get(cv::CAP_PROP_FPS) : 25.0;
    const int W = frame.cols, H = frame.rows;

    // Frame with a coordinate grid, so you can read the light's position.
    {
        cv::Mat grid = frame.clone();
        for (int x = 0; x < W; x += 100) {
            cv::line(grid, {x, 0}, {x, H}, {0, 255, 255}, 1);
            cv::putText(grid, std::to_string(x), {x + 2, 15}, cv::FONT_HERSHEY_SIMPLEX, 0.45,
                        {0, 255, 255}, 1);
        }
        for (int y = 0; y < H; y += 100) {
            cv::line(grid, {0, y}, {W, y}, {0, 255, 255}, 1);
            cv::putText(grid, std::to_string(y), {2, y - 3}, cv::FONT_HERSHEY_SIMPLEX, 0.45,
                        {0, 255, 255}, 1);
        }
        cv::imwrite("step4_grid.png", grid);
        std::printf("\n=== Part 3: video %dx%d @ %.1f fps ===\nwrote step4_grid.png\n", W, H, fps);
    }
    if (argc < 6) {
        std::printf("Find the traffic light in step4_grid.png, then run:\n"
                    "  ./step4 %s X Y W H\n", video.c_str());
        return 0;
    }

    sc::LightStateClassifier::Params p;
    p.roi_x = std::atoi(argv[2]);
    p.roi_y = std::atoi(argv[3]);
    p.roi_w = std::atoi(argv[4]);
    p.roi_h = std::atoi(argv[5]);
    p.smoothing_frames = 5;
    const double max_sec = argc > 6 ? std::atof(argv[6]) : 1e9;
    sc::LightStateClassifier clf(p);
    const cv::Rect roi(p.roi_x, p.roi_y, p.roi_w, p.roi_h);

    {
        cv::Mat boxed = frame.clone();
        cv::rectangle(boxed, roi, {0, 255, 255}, 2);
        cv::imwrite("step4_roi.png", boxed);
        std::printf("ROI %d,%d %dx%d (wrote step4_roi.png - check the box is on the light)\n",
                    roi.x, roi.y, roi.width, roi.height);
    }

    uint8_t* d_frame = nullptr;
    size_t pitch = 0;
    CUDA_CHECK(cudaMallocPitch(&d_frame, &pitch, W * 3, H));
    sc::GpuTimer timer;
    double kernel_ms = 0;
    std::array<int, 4> frames_in{};
    sc::LightState last = sc::LightState::Unknown;
    int idx = 0, changes = 0;
    bool first = true;
    do {
        const double t = idx / fps;
        if (t > max_sec) break;
        CUDA_CHECK(cudaMemcpy2D(d_frame, pitch, frame.data, frame.step, W * 3, H,
                                cudaMemcpyHostToDevice));
        timer.start(stream);
        clf.enqueue(d_frame, W, H, pitch, stream);
        timer.stop(stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        kernel_ms += timer.elapsed_ms();
        const sc::LightState s = clf.update();
        frames_in[static_cast<int>(s)]++;
        if (first || s != last) {
            const unsigned int* c = clf.last_counts();
            std::printf("t=%6.2fs frame %5d -> %-7s (red=%u yellow=%u green=%u of %u px)\n", t, idx,
                        sc::to_string(s), c[0], c[1], c[2], c[3]);
            if (changes < 8) {  // save an enlarged crop of the light at each change
                cv::Mat crop;
                cv::resize(frame(roi & cv::Rect(0, 0, W, H)), crop, {}, 4, 4, cv::INTER_NEAREST);
                cv::imwrite("step4_change_" + std::to_string(changes) + "_" + sc::to_string(s) + ".png",
                            crop);
            }
            ++changes;
            last = s;
            first = false;
        }
        ++idx;
    } while (cap.read(frame));

    std::printf("\nframes: %d | UNKNOWN %d, RED %d, YELLOW %d, GREEN %d | state changes: %d\n", idx,
                frames_in[0], frames_in[1], frames_in[2], frames_in[3], changes);
    std::printf("avg GPU time (memset + kernel + copy back): %.4f ms/frame\n", kernel_ms / idx);
    cudaFree(d_frame);
    cudaStreamDestroy(stream);
    return 0;
}
