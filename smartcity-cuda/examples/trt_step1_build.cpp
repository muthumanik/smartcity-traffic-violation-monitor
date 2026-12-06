// trt_step1_build.cpp - Step 1 alone: turn an ONNX model into a TensorRT engine file.
//
// Build (one command):
//   g++ -O2 -std=c++17 trt_step1_build.cpp -o trt_step1_build
//       -I/usr/local/cuda/include -L/usr/local/cuda/lib64 -lnvinfer -lnvonnxparser -lcudart
// Run:
//   ./trt_step1_build yolov8n.onnx yolov8n_fp16.engine          (FP16)
//   ./trt_step1_build yolov8n.onnx yolov8n_fp32.engine fp32     (FP32, to compare)

#include <NvInfer.h>
#include <NvOnnxParser.h>

#include <chrono>
#include <cstdio>
#include <fstream>
#include <memory>
#include <string>

using namespace nvinfer1;

// (a) The logger: TensorRT's only way to talk back to you.
class Logger : public ILogger {
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING) std::printf("    [TensorRT] %s\n", msg);
    }
};

static std::string shape(const Dims& d) {
    std::string s = "[";
    for (int i = 0; i < d.nbDims; ++i) s += (i ? ", " : "") + std::to_string(d.d[i]);
    return s + "]";
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::printf("usage: trt_step1_build <model.onnx> <output.engine> [fp32]\n");
        return 1;
    }
    const std::string onnx = argv[1], engine_path = argv[2];
    const bool fp16 = !(argc > 3 && std::string(argv[3]) == "fp32");
    Logger logger;
    std::printf("TensorRT version %d.%d.%d\n\n", NV_TENSORRT_MAJOR, NV_TENSORRT_MINOR, NV_TENSORRT_PATCH);

    // (b) The builder: the factory that creates everything else.
    std::unique_ptr<IBuilder> builder(createInferBuilder(logger));
    if (!builder) { std::printf("createInferBuilder failed (is a GPU visible?)\n"); return 1; }
    std::printf("(b) builder created\n");

    // (c) An empty network definition. Flag 0 = explicit batch (the only mode in TensorRT 10).
    std::unique_ptr<INetworkDefinition> network(builder->createNetworkV2(0));
    std::printf("(c) empty network: %d layers\n", network->getNbLayers());

    // (d) The ONNX parser fills the empty network from the .onnx file.
    std::unique_ptr<nvonnxparser::IParser> parser(nvonnxparser::createParser(*network, logger));
    if (!parser->parseFromFile(onnx.c_str(), static_cast<int>(ILogger::Severity::kWARNING))) {
        std::printf("(d) could not parse %s:\n", onnx.c_str());
        for (int i = 0; i < parser->getNbErrors(); ++i) std::printf("    %s\n", parser->getError(i)->desc());
        return 1;
    }
    std::printf("(d) parsed %s: %d layers\n", onnx.c_str(), network->getNbLayers());
    for (int i = 0; i < network->getNbInputs(); ++i)
        std::printf("    input  '%s' %s\n", network->getInput(i)->getName(),
                    shape(network->getInput(i)->getDimensions()).c_str());
    for (int i = 0; i < network->getNbOutputs(); ++i)
        std::printf("    output '%s' %s\n", network->getOutput(i)->getName(),
                    shape(network->getOutput(i)->getDimensions()).c_str());

    // (e) The build settings.
    std::unique_ptr<IBuilderConfig> config(builder->createBuilderConfig());
    config->setMemoryPoolLimit(MemoryPoolType::kWORKSPACE, 1ULL << 30);   // up to 1 GiB scratch
    if (fp16) config->setFlag(BuilderFlag::kFP16);                          // allow FP16 kernels
    std::printf("(e) config: workspace 1 GiB, precision %s\n", fp16 ? "FP16 allowed" : "FP32 only");

    // (f) Build: fuse layers, pick precisions, time kernel options on THIS GPU. Slow, once.
    std::printf("(f) building... (a few minutes; TensorRT is timing kernel options on your GPU)\n");
    const auto t0 = std::chrono::steady_clock::now();
    std::unique_ptr<IHostMemory> plan(builder->buildSerializedNetwork(*network, *config));
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!plan) { std::printf("(f) build failed\n"); return 1; }
    std::printf("(f) built in %.1f s, engine size %.1f MB\n", sec, plan->size() / 1e6);

    // (g) Save the engine ("plan") bytes to disk. Steps 2-8 load this file.
    std::ofstream out(engine_path, std::ios::binary);
    out.write(static_cast<const char*>(plan->data()), static_cast<std::streamsize>(plan->size()));
    if (!out) { std::printf("(g) cannot write %s\n", engine_path.c_str()); return 1; }
    std::printf("(g) saved %s\n", engine_path.c_str());
    return 0;
}
