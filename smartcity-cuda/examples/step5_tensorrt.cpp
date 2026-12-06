// Step 5 playground: TensorRT + YOLOv8n - first real detections.
// Needs an NVIDIA GPU + TensorRT (run on Kaggle after scripts/setup_kaggle.sh).
//
// Build (from the repo root):
//   nvcc -O2 -std=c++17 -arch=sm_75 -Isrc examples/step5_tensorrt.cpp src/infer/trt_engine.cpp \
//        src/cuda/preprocess.cu -o step5 -lnvinfer -lnvonnxparser $(pkg-config --cflags --libs opencv4)
// Run:
//   ./step5 models/yolov8n.onnx models/yolov8n_fp16.engine <video> [frame_index=60]
//
// What it does:
//   1. builds (first time, a few minutes) or loads the TensorRT FP16 engine
//   2. takes one video frame -> your CUDA preprocess kernel -> TensorRT inference
//   3. prints what YOLOv8's raw output looks like
//   4. decodes boxes + simple NMS on the CPU (Step 6 moves this to the GPU)
//   5. saves step5_detections.png and times inference

#include <cuda_runtime.h>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "core/coco.hpp"
#include "core/types.hpp"
#include "cuda/cuda_utils.hpp"
#include "cuda/preprocess.hpp"
#include "infer/trt_engine.hpp"

namespace {

float iou(const sc::Detection& a, const sc::Detection& b) {
    const float iw = std::max(0.f, std::min(a.x2, b.x2) - std::max(a.x1, b.x1));
    const float ih = std::max(0.f, std::min(a.y2, b.y2) - std::max(a.y1, b.y1));
    const float inter = iw * ih;
    const float uni = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
    return uni > 0 ? inter / uni : 0.f;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::printf("usage: step5 <model.onnx> <model.engine> <video> [frame_index=60]\n");
        return 1;
    }
    const std::string onnx = argv[1], engine_path = argv[2], video = argv[3];
    const int frame_index = argc > 4 ? std::atoi(argv[4]) : 60;

    // ------------------------------------------------------------ 1. engine
    std::printf("=== 1. TensorRT engine ===\n");
    const auto t0 = std::chrono::steady_clock::now();
    sc::TrtEngine engine;
    if (!engine.load_or_build(onnx, engine_path, /*fp16=*/true)) return 1;
    std::printf("ready in %.1f s\n\n",
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());

    const nvinfer1::Dims in = engine.input_dims(), out = engine.output_dims();
    const int net_h = static_cast<int>(in.d[2]), net_w = static_cast<int>(in.d[3]);
    const int channels = static_cast<int>(out.d[1]);  // 4 box values + 80 class scores = 84
    const int anchors = static_cast<int>(out.d[2]);   // 8400 candidate positions
    const int num_classes = channels - 4;

    // ------------------------------------------------------------ 2. one frame
    cv::VideoCapture cap(video);
    cv::Mat frame;
    cap.set(cv::CAP_PROP_POS_FRAMES, frame_index);
    if (!cap.read(frame)) {
        std::printf("cannot read frame %d of %s\n", frame_index, video.c_str());
        return 1;
    }
    const int W = frame.cols, H = frame.rows;
    const sc::LetterboxInfo lb = sc::compute_letterbox(W, H, net_w, net_h);

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    uint8_t* d_frame = nullptr;
    size_t pitch = 0;
    CUDA_CHECK(cudaMallocPitch(&d_frame, &pitch, W * 3, H));
    CUDA_CHECK(cudaMemcpy2D(d_frame, pitch, frame.data, frame.step, W * 3, H, cudaMemcpyHostToDevice));

    // Your Step 2 kernel writes straight into TensorRT's input buffer - no extra copy.
    sc::launch_preprocess(d_frame, W, H, pitch, engine.input(), lb, stream);
    if (!engine.enqueue(stream)) return 1;
    CUDA_CHECK(cudaStreamSynchronize(stream));

    // Timing: inference only, averaged.
    sc::GpuTimer timer;
    const int reps = 100;
    timer.start(stream);
    for (int i = 0; i < reps; ++i) engine.enqueue(stream);
    timer.stop(stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const float infer_ms = timer.elapsed_ms() / reps;

    std::vector<float> h_out(static_cast<size_t>(channels) * anchors);
    CUDA_CHECK(cudaMemcpy(h_out.data(), engine.output(), h_out.size() * sizeof(float),
                          cudaMemcpyDeviceToHost));

    // ------------------------------------------------------------ 3. raw output
    std::printf("=== 2. Raw YOLOv8 output: [1, %d, %d] ===\n", channels, anchors);
    std::printf("row 0-3 = box (cx, cy, w, h) in %dx%d network pixels\n", net_w, net_h);
    std::printf("row 4-%d = score for each of the %d COCO classes\n", channels - 1, num_classes);
    std::printf("column  = one of %d candidate positions (80x80 + 40x40 + 20x20 grids)\n\n", anchors);
    auto at = [&](int row, int col) { return h_out[static_cast<size_t>(row) * anchors + col]; };

    int best_a = 0, best_c = 0;
    float best_s = 0;
    for (int a = 0; a < anchors; ++a)
        for (int c = 0; c < num_classes; ++c)
            if (at(4 + c, a) > best_s) best_s = at(4 + c, a), best_a = a, best_c = c;
    std::printf("strongest column %d: cx=%.1f cy=%.1f w=%.1f h=%.1f  best class=%s (%.3f)\n\n",
                best_a, at(0, best_a), at(1, best_a), at(2, best_a), at(3, best_a),
                sc::coco_name(best_c), best_s);

    // ------------------------------------------------------------ 4. decode + NMS (CPU)
    const float conf_thr = 0.35f, nms_thr = 0.5f;
    std::vector<sc::Detection> cand;
    for (int a = 0; a < anchors; ++a) {
        int cls = -1;
        float s = 0;
        for (int c = 0; c < num_classes; ++c)
            if (at(4 + c, a) > s) s = at(4 + c, a), cls = c;
        if (s < conf_thr) continue;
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
    std::sort(cand.begin(), cand.end(), [](auto& a, auto& b) { return a.score > b.score; });
    std::vector<sc::Detection> kept;
    for (const auto& d : cand) {
        bool keep = true;
        for (const auto& k : kept)
            if (k.class_id == d.class_id && iou(k, d) > nms_thr) keep = false;
        if (keep) kept.push_back(d);
    }

    std::printf("=== 3. Detections (conf >= %.2f) ===\n", conf_thr);
    std::printf("%zu columns above threshold -> %zu objects after NMS\n", cand.size(), kept.size());
    for (const auto& d : kept)
        std::printf("  %-12s %.2f  box (%4.0f,%4.0f)-(%4.0f,%4.0f)\n", sc::coco_name(d.class_id),
                    d.score, d.x1, d.y1, d.x2, d.y2);

    cv::Mat vis = frame.clone();
    for (const auto& d : kept) {
        const cv::Rect r(cv::Point(static_cast<int>(d.x1), static_cast<int>(d.y1)),
                         cv::Point(static_cast<int>(d.x2), static_cast<int>(d.y2)));
        cv::rectangle(vis, r, {255, 160, 0}, 2);
        char label[64];
        std::snprintf(label, sizeof(label), "%s %.2f", sc::coco_name(d.class_id), d.score);
        cv::putText(vis, label, r.tl() + cv::Point(0, -5), cv::FONT_HERSHEY_SIMPLEX, 0.55,
                    {255, 160, 0}, 2);
    }
    cv::imwrite("step5_detections.png", vis);

    std::printf("\n=== 4. Speed ===\nTensorRT FP16 inference: %.3f ms  (%.0f FPS for the model alone)\n",
                infer_ms, 1000.0 / infer_ms);
    std::printf("wrote step5_detections.png\n");

    cudaFree(d_frame);
    cudaStreamDestroy(stream);
    return 0;
}
