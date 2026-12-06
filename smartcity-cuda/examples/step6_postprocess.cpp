// Step 6 playground: YOLO post-processing on the GPU vs the CPU.
// Needs an NVIDIA GPU + TensorRT (run on Kaggle after scripts/setup_kaggle.sh).
//
// Build (from the repo root):
//   nvcc -O2 -std=c++17 -arch=sm_75 -Isrc examples/step6_postprocess.cpp src/infer/trt_engine.cpp \
//        src/cuda/preprocess.cu src/cuda/postprocess.cu -o step6 \
//        -lnvinfer -lnvonnxparser $(pkg-config --cflags --libs opencv4)
// Run:
//   ./step6 models/yolov8n.onnx models/yolov8n_fp16.engine <video> [frames=200]
//
// For every frame: preprocess + TensorRT, then post-process the SAME network
// output twice:
//   CPU : copy 84 x 8400 floats to the host, decode, sort, greedy NMS
//   GPU : decode kernel (atomics) -> CUB radix sort -> NMS mask kernel
//         (shared-memory tiles) -> NMS reduce kernel -> copy only the final boxes
// and checks both give the same boxes.

#include <cuda_runtime.h>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "core/coco.hpp"
#include "core/types.hpp"
#include "cuda/cuda_utils.hpp"
#include "cuda/postprocess.hpp"
#include "cuda/preprocess.hpp"
#include "infer/trt_engine.hpp"

using Clock = std::chrono::steady_clock;

namespace {

constexpr float kConf = 0.35f;
constexpr float kNms = 0.5f;

float iou(const sc::Detection& a, const sc::Detection& b) {
    const float iw = std::max(0.f, std::min(a.x2, b.x2) - std::max(a.x1, b.x1));
    const float ih = std::max(0.f, std::min(a.y2, b.y2) - std::max(a.y1, b.y1));
    const float inter = iw * ih;
    const float uni = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
    return uni > 0 ? inter / uni : 0.f;
}

// Same rules as the GPU version: all 80 classes, class-agnostic NMS.
std::vector<sc::Detection> cpu_postprocess(const std::vector<float>& out, int channels, int anchors,
                                           const sc::LetterboxInfo& lb, int W, int H) {
    const int nc = channels - 4;
    auto at = [&](int r, int c) { return out[static_cast<size_t>(r) * anchors + c]; };
    std::vector<sc::Detection> cand;
    for (int a = 0; a < anchors; ++a) {
        int cls = -1;
        float s = 0;
        for (int c = 0; c < nc; ++c)
            if (at(4 + c, a) > s) s = at(4 + c, a), cls = c;
        if (s < kConf) continue;
        const float cx = at(0, a), cy = at(1, a), w = at(2, a), h = at(3, a);
        sc::Detection d;
        d.x1 = std::clamp((cx - w / 2 - lb.pad_x) / lb.scale, 0.f, W - 1.f);
        d.y1 = std::clamp((cy - h / 2 - lb.pad_y) / lb.scale, 0.f, H - 1.f);
        d.x2 = std::clamp((cx + w / 2 - lb.pad_x) / lb.scale, 0.f, W - 1.f);
        d.y2 = std::clamp((cy + h / 2 - lb.pad_y) / lb.scale, 0.f, H - 1.f);
        d.score = s;
        d.class_id = cls;
        cand.push_back(d);
    }
    std::stable_sort(cand.begin(), cand.end(), [](auto& a, auto& b) { return a.score > b.score; });
    std::vector<sc::Detection> kept;
    for (const auto& d : cand) {
        bool keep = true;
        for (const auto& k : kept)
            if (iou(k, d) > kNms) { keep = false; break; }
        if (keep) kept.push_back(d);
    }
    return kept;
}

// Two results match if every CPU box has a GPU box of the same class with IoU > 0.95.
bool same_result(const std::vector<sc::Detection>& a, const std::vector<sc::Detection>& b) {
    if (a.size() != b.size()) return false;
    for (const auto& x : a) {
        bool found = false;
        for (const auto& y : b)
            if (x.class_id == y.class_id && iou(x, y) > 0.95f) { found = true; break; }
        if (!found) return false;
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::printf("usage: step6 <model.onnx> <model.engine> <video> [frames=200]\n");
        return 1;
    }
    const int max_frames = argc > 4 ? std::atoi(argv[4]) : 200;

    sc::TrtEngine engine;
    if (!engine.load_or_build(argv[1], argv[2], true)) return 1;
    const int net_h = static_cast<int>(engine.input_dims().d[2]);
    const int net_w = static_cast<int>(engine.input_dims().d[3]);
    const int channels = static_cast<int>(engine.output_dims().d[1]);
    const int anchors = static_cast<int>(engine.output_dims().d[2]);

    cv::VideoCapture cap(argv[3]);
    cv::Mat frame;
    if (!cap.read(frame)) {
        std::printf("cannot read %s\n", argv[3]);
        return 1;
    }
    const int W = frame.cols, H = frame.rows;
    const sc::LetterboxInfo lb = sc::compute_letterbox(W, H, net_w, net_h);

    sc::YoloPostprocessor::Params pp;
    pp.conf_threshold = kConf;
    pp.nms_threshold = kNms;
    pp.agnostic_nms = true;  // classes empty = all 80, same as the CPU version
    sc::YoloPostprocessor post(channels - 4, anchors, pp);

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    uint8_t* d_frame = nullptr;
    size_t pitch = 0;
    CUDA_CHECK(cudaMallocPitch(&d_frame, &pitch, W * 3, H));
    float* h_out = nullptr;  // pinned, for the CPU path's big copy
    const size_t out_count = static_cast<size_t>(channels) * anchors;
    CUDA_CHECK(cudaMallocHost(&h_out, out_count * sizeof(float)));
    std::vector<float> out_vec(out_count);

    sc::GpuTimer gpu_timer;
    double cpu_total = 0, gpu_total = 0;
    int frames = 0, matches = 0;
    size_t total_boxes = 0;
    std::vector<sc::Detection> last_gpu;
    cv::Mat last_frame;

    do {
        CUDA_CHECK(cudaMemcpy2DAsync(d_frame, pitch, frame.data, frame.step, W * 3, H,
                                     cudaMemcpyHostToDevice, stream));
        sc::launch_preprocess(d_frame, W, H, pitch, engine.input(), lb, stream);
        engine.enqueue(stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));  // network output ready

        // ---- GPU post-process (kernels + copy of the final boxes only)
        gpu_timer.start(stream);
        post.enqueue(engine.output(), lb, W, H, stream);
        gpu_timer.stop(stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const std::vector<sc::Detection> gpu_dets = post.collect();
        if (frames > 0) gpu_total += gpu_timer.elapsed_ms();  // frame 0 = warm-up

        // ---- CPU post-process (copy the whole 84 x 8400 output, then loop)
        const auto t = Clock::now();
        CUDA_CHECK(cudaMemcpy(h_out, engine.output(), out_count * sizeof(float),
                              cudaMemcpyDeviceToHost));
        std::copy(h_out, h_out + out_count, out_vec.begin());
        const std::vector<sc::Detection> cpu_dets =
            cpu_postprocess(out_vec, channels, anchors, lb, W, H);
        if (frames > 0) cpu_total += std::chrono::duration<double, std::milli>(Clock::now() - t).count();

        if (same_result(cpu_dets, gpu_dets)) {
            ++matches;
        } else if (frames - matches < 3) {
            std::printf("frame %d differs: CPU %zu boxes, GPU %zu boxes\n", frames, cpu_dets.size(),
                        gpu_dets.size());
        }
        total_boxes += gpu_dets.size();
        last_gpu = gpu_dets;
        last_frame = frame.clone();
        ++frames;
    } while (frames < max_frames && cap.read(frame));

    const int timed = std::max(1, frames - 1);
    std::printf("\n=== Step 6: %d frames, avg %.1f objects per frame ===\n", frames,
                static_cast<double>(total_boxes) / frames);
    std::printf("CPU decode + NMS (incl. 2.7 MB copy) : %.3f ms/frame\n", cpu_total / timed);
    std::printf("GPU kernels + small copy             : %.3f ms/frame  (%.1fx faster)\n",
                gpu_total / timed, cpu_total / gpu_total);
    std::printf("CPU and GPU gave the same boxes on %d / %d frames\n", matches, frames);

    for (const auto& d : last_gpu) {
        const cv::Rect r(cv::Point(static_cast<int>(d.x1), static_cast<int>(d.y1)),
                         cv::Point(static_cast<int>(d.x2), static_cast<int>(d.y2)));
        cv::rectangle(last_frame, r, {0, 200, 255}, 2);
        cv::putText(last_frame, sc::coco_name(d.class_id), r.tl() + cv::Point(0, -5),
                    cv::FONT_HERSHEY_SIMPLEX, 0.55, {0, 200, 255}, 2);
    }
    cv::imwrite("step6_gpu_detections.png", last_frame);
    std::printf("wrote step6_gpu_detections.png (last frame, GPU boxes)\n");

    cudaFreeHost(h_out);
    cudaFree(d_frame);
    cudaStreamDestroy(stream);
    return 0;
}
