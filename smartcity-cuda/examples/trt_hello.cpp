// trt_hello.cpp - the smallest complete program that talks to a TensorRT engine.
//
// Only TensorRT + CUDA runtime (+ OpenCV just to load an image). No project code.
//
// Build (Linux with CUDA, TensorRT 10 and OpenCV installed, e.g. Kaggle after setup_kaggle.sh):
//   g++ -O2 -std=c++17 trt_hello.cpp -o trt_hello
//       -I/usr/local/cuda/include -L/usr/local/cuda/lib64
//       -lnvinfer -lnvonnxparser -lcudart $(pkg-config --cflags --libs opencv4)
//   (one command; written on three lines here)
//
// Run:
//   ./trt_hello yolov8n.onnx yolov8n_fp16.engine              # grey test input
//   ./trt_hello yolov8n.onnx yolov8n_fp16.engine street.jpg   # a real picture
//
// The 8 steps of talking to TensorRT are numbered in main().

#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <cuda_runtime.h>

#include <opencv2/dnn/dnn.hpp>
#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

using namespace nvinfer1;

// TensorRT reports everything through a logger you provide.
class Logger : public ILogger {
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING) std::printf("[TensorRT] %s\n", msg);
    }
};

#define CHECK(call)                                                                   \
    do {                                                                              \
        cudaError_t e = (call);                                                       \
        if (e != cudaSuccess) {                                                       \
            std::printf("CUDA error %s at line %d: %s\n", #call, __LINE__,            \
                        cudaGetErrorString(e));                                       \
            std::exit(1);                                                             \
        }                                                                             \
    } while (0)

static const char* kCoco[80] = {
    "person","bicycle","car","motorcycle","airplane","bus","train","truck","boat","traffic light",
    "fire hydrant","stop sign","parking meter","bench","bird","cat","dog","horse","sheep","cow",
    "elephant","bear","zebra","giraffe","backpack","umbrella","handbag","tie","suitcase","frisbee",
    "skis","snowboard","sports ball","kite","baseball bat","baseball glove","skateboard","surfboard",
    "tennis racket","bottle","wine glass","cup","fork","knife","spoon","bowl","banana","apple",
    "sandwich","orange","broccoli","carrot","hot dog","pizza","donut","cake","chair","couch",
    "potted plant","bed","dining table","toilet","tv","laptop","mouse","remote","keyboard",
    "cell phone","microwave","oven","toaster","sink","refrigerator","book","clock","vase",
    "scissors","teddy bear","hair drier","toothbrush"};

static std::vector<char> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<char>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

static size_t volume(const Dims& d) {
    size_t v = 1;
    for (int i = 0; i < d.nbDims; ++i) v *= static_cast<size_t>(d.d[i]);
    return v;
}

static std::string shape(const Dims& d) {
    std::string s = "[";
    for (int i = 0; i < d.nbDims; ++i) s += (i ? ", " : "") + std::to_string(d.d[i]);
    return s + "]";
}

// ONNX -> optimised engine file. Runs only when the engine file does not exist yet.
static bool build_engine(const std::string& onnx, const std::string& engine_path, Logger& logger) {
    std::printf("Building engine from %s (FP16). This takes a few minutes, once...\n", onnx.c_str());
    std::unique_ptr<IBuilder> builder(createInferBuilder(logger));
    std::unique_ptr<INetworkDefinition> network(builder->createNetworkV2(0));
    std::unique_ptr<nvonnxparser::IParser> parser(nvonnxparser::createParser(*network, logger));
    if (!parser->parseFromFile(onnx.c_str(), static_cast<int>(ILogger::Severity::kWARNING))) {
        std::printf("Could not parse %s\n", onnx.c_str());
        return false;
    }
    std::unique_ptr<IBuilderConfig> config(builder->createBuilderConfig());
    config->setMemoryPoolLimit(MemoryPoolType::kWORKSPACE, 1ULL << 30);  // 1 GiB scratch
    config->setFlag(BuilderFlag::kFP16);
    std::unique_ptr<IHostMemory> plan(builder->buildSerializedNetwork(*network, *config));
    if (!plan) return false;
    std::ofstream(engine_path, std::ios::binary)
        .write(static_cast<const char*>(plan->data()), static_cast<std::streamsize>(plan->size()));
    std::printf("Saved %s (%zu MB)\n\n", engine_path.c_str(), plan->size() >> 20);
    return true;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::printf("usage: trt_hello <model.onnx> <model.engine> [image.jpg]\n");
        return 1;
    }
    const std::string onnx = argv[1], engine_path = argv[2];
    Logger logger;

    // ---- STEP 1: get an engine file (build it from ONNX the first time) --------------
    if (!std::ifstream(engine_path).good() && !build_engine(onnx, engine_path, logger)) return 1;

    // ---- STEP 2: load it: runtime -> engine -> execution context ---------------------
    std::vector<char> bytes = read_file(engine_path);
    std::unique_ptr<IRuntime> runtime(createInferRuntime(logger));
    std::unique_ptr<ICudaEngine> engine(runtime->deserializeCudaEngine(bytes.data(), bytes.size()));
    if (!engine) { std::printf("Engine failed to load (built for another GPU/TensorRT?)\n"); return 1; }
    std::unique_ptr<IExecutionContext> context(engine->createExecutionContext());
    std::printf("STEP 2  engine loaded (%zu MB)\n", bytes.size() >> 20);

    // ---- STEP 3: ask the engine what it expects: names, input/output, type, shape ----
    std::string in_name, out_name;
    for (int i = 0; i < engine->getNbIOTensors(); ++i) {
        const char* name = engine->getIOTensorName(i);
        const bool is_input = engine->getTensorIOMode(name) == TensorIOMode::kINPUT;
        Dims d = engine->getTensorShape(name);
        if (is_input) {
            for (int k = 0; k < d.nbDims; ++k)          // dynamic dims (-1): fix to 1x3x640x640
                if (d.d[k] < 0) d.d[k] = (k == 0 ? 1 : k == 1 ? 3 : 640);
            context->setInputShape(name, d);
            in_name = name;
        } else {
            out_name = name;
        }
        std::printf("STEP 3  %-6s tensor '%s' %s float32=%s\n", is_input ? "input" : "output", name,
                    shape(context->getTensorShape(name)).c_str(),
                    engine->getTensorDataType(name) == DataType::kFLOAT ? "yes" : "no");
    }
    const Dims in_dims = context->getTensorShape(in_name.c_str());
    const Dims out_dims = context->getTensorShape(out_name.c_str());
    const size_t in_count = volume(in_dims), out_count = volume(out_dims);

    // ---- STEP 4: allocate memory: one GPU buffer per tensor, plus CPU copies ---------
    float *d_in = nullptr, *d_out = nullptr;
    CHECK(cudaMalloc(&d_in, in_count * sizeof(float)));
    CHECK(cudaMalloc(&d_out, out_count * sizeof(float)));
    std::vector<float> h_in(in_count), h_out(out_count);
    std::printf("STEP 4  GPU buffers: input %.1f MB, output %.1f MB\n", in_count * 4 / 1e6,
                out_count * 4 / 1e6);

    // ---- STEP 5: prepare the input on the CPU and copy it to the GPU -----------------
    const int H = static_cast<int>(in_dims.d[2]), W = static_cast<int>(in_dims.d[3]);
    if (argc > 3) {
        cv::Mat img = cv::imread(argv[3]);
        if (img.empty()) { std::printf("cannot read %s\n", argv[3]); return 1; }
        // blobFromImage = resize to WxH + BGR->RGB + /255 + HWC->CHW (what our CUDA kernel does)
        cv::Mat blob = cv::dnn::blobFromImage(img, 1.0 / 255.0, cv::Size(W, H), cv::Scalar(),
                                              /*swapRB=*/true, /*crop=*/false);
        std::copy(blob.ptr<float>(), blob.ptr<float>() + in_count, h_in.begin());
        std::printf("STEP 5  input = %s (%dx%d) resized to %dx%d\n", argv[3], img.cols, img.rows, W, H);
    } else {
        std::fill(h_in.begin(), h_in.end(), 114.f / 255.f);   // plain grey: expect no detections
        std::printf("STEP 5  input = plain grey test image (0.447)\n");
    }
    CHECK(cudaMemcpy(d_in, h_in.data(), in_count * sizeof(float), cudaMemcpyHostToDevice));

    // ---- STEP 6: tell the context where each tensor lives --------------------------
    context->setTensorAddress(in_name.c_str(), d_in);
    context->setTensorAddress(out_name.c_str(), d_out);

    // ---- STEP 7: run it on a stream (and time it) ----------------------------------
    cudaStream_t stream;
    CHECK(cudaStreamCreate(&stream));
    context->enqueueV3(stream);                      // warm-up run
    CHECK(cudaStreamSynchronize(stream));
    cudaEvent_t t0, t1;
    CHECK(cudaEventCreate(&t0));
    CHECK(cudaEventCreate(&t1));
    const int runs = 50;
    CHECK(cudaEventRecord(t0, stream));
    for (int i = 0; i < runs; ++i) context->enqueueV3(stream);   // queue the whole network
    CHECK(cudaEventRecord(t1, stream));
    CHECK(cudaStreamSynchronize(stream));          // wait for the GPU
    float ms = 0;
    CHECK(cudaEventElapsedTime(&ms, t0, t1));
    std::printf("STEP 7  enqueueV3: %.3f ms per run (%d runs)\n", ms / runs, runs);

    // ---- STEP 8: copy the output back and read it ----------------------------------
    CHECK(cudaMemcpy(h_out.data(), d_out, out_count * sizeof(float), cudaMemcpyDeviceToHost));
    std::printf("STEP 8  output %s, first values: %.2f %.2f %.2f %.2f\n", shape(out_dims).c_str(),
                h_out[0], h_out[1], h_out[2], h_out[3]);

    // YOLOv8 output [1, 4+C, N]: rows 0-3 = cx, cy, w, h; rows 4.. = class scores.
    if (out_dims.nbDims == 3 && out_dims.d[1] < out_dims.d[2]) {
        const int rows = static_cast<int>(out_dims.d[1]), n = static_cast<int>(out_dims.d[2]);
        auto at = [&](int r, int c) { return h_out[static_cast<size_t>(r) * n + c]; };
        struct Best { float score; int cls, col; };
        std::vector<Best> best;
        for (int c = 0; c < n; ++c) {
            Best b{0.f, -1, c};
            for (int k = 4; k < rows; ++k)
                if (at(k, c) > b.score) b = {at(k, c), k - 4, c};
            best.push_back(b);
        }
        std::partial_sort(best.begin(), best.begin() + 5, best.end(),
                          [](const Best& a, const Best& b) { return a.score > b.score; });
        std::printf("\nTop 5 columns (before NMS, in %dx%d input pixels):\n", W, H);
        for (int i = 0; i < 5; ++i) {
            const Best& b = best[i];
            std::printf("  column %4d  %-13s %.3f  box centre (%.0f, %.0f) size %.0fx%.0f\n", b.col,
                        b.cls >= 0 && b.cls < 80 ? kCoco[b.cls] : "?", b.score, at(0, b.col),
                        at(1, b.col), at(2, b.col), at(3, b.col));
        }
    }

    cudaEventDestroy(t0);
    cudaEventDestroy(t1);
    cudaStreamDestroy(stream);
    cudaFree(d_in);
    cudaFree(d_out);
    return 0;   // context, engine, runtime are freed by unique_ptr in reverse order
}
