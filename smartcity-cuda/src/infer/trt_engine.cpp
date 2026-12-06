#include "infer/trt_engine.hpp"

#include <NvOnnxParser.h>

#include <fstream>
#include <iostream>
#include <iterator>

#include "cuda/cuda_utils.hpp"

namespace sc {
namespace {

constexpr int kDefaultInput = 640;  // used if the ONNX model has dynamic H/W

int64_t volume(const nvinfer1::Dims& d) {
    int64_t v = 1;
    for (int i = 0; i < d.nbDims; ++i) v *= d.d[i];
    return v;
}

std::string dims_str(const nvinfer1::Dims& d) {
    std::string s = "[";
    for (int i = 0; i < d.nbDims; ++i) s += (i ? ", " : "") + std::to_string(d.d[i]);
    return s + "]";
}

bool file_exists(const std::string& p) { return std::ifstream(p).good(); }

}  // namespace

void TrtLogger::log(Severity severity, const char* msg) noexcept {
    if (severity <= Severity::kWARNING) std::cerr << "[TensorRT] " << msg << "\n";
}

TrtEngine::~TrtEngine() {
    context_.reset();
    engine_.reset();
    runtime_.reset();
    if (d_input_) cudaFree(d_input_);
    if (d_output_) cudaFree(d_output_);
}

bool TrtEngine::load_or_build(const std::string& onnx_path, const std::string& engine_path,
                              bool fp16) {
    if (file_exists(engine_path)) {
        std::cout << "[engine] loading cached engine " << engine_path << "\n";
        if (load(engine_path)) return setup_io();
        std::cerr << "[engine] cached engine failed to load (different GPU/TensorRT?), rebuilding\n";
    }
    if (!build(onnx_path, engine_path, fp16)) return false;
    return load(engine_path) && setup_io();
}

bool TrtEngine::build(const std::string& onnx_path, const std::string& engine_path, bool fp16) {
    using namespace nvinfer1;
    std::cout << "[engine] building from " << onnx_path << (fp16 ? " (FP16)" : " (FP32)")
              << " - this can take a few minutes...\n";

    std::unique_ptr<IBuilder> builder(createInferBuilder(logger_));
    if (!builder) return false;

    uint32_t flags = 0;
#if NV_TENSORRT_MAJOR < 10
    flags = 1U << static_cast<uint32_t>(NetworkDefinitionCreationFlag::kEXPLICIT_BATCH);
#endif
    std::unique_ptr<INetworkDefinition> network(builder->createNetworkV2(flags));
    std::unique_ptr<nvonnxparser::IParser> parser(nvonnxparser::createParser(*network, logger_));
    if (!parser->parseFromFile(onnx_path.c_str(), static_cast<int>(ILogger::Severity::kWARNING))) {
        std::cerr << "[engine] failed to parse ONNX: " << onnx_path << "\n";
        for (int i = 0; i < parser->getNbErrors(); ++i)
            std::cerr << "  " << parser->getError(i)->desc() << "\n";
        return false;
    }

    std::unique_ptr<IBuilderConfig> config(builder->createBuilderConfig());
    config->setMemoryPoolLimit(MemoryPoolType::kWORKSPACE, 1ULL << 30);  // 1 GiB
    if (fp16) config->setFlag(BuilderFlag::kFP16);

    // Dynamic-shape ONNX (exported with dynamic=True): fix it to 1x3x640x640.
    ITensor* in = network->getInput(0);
    Dims d = in->getDimensions();
    bool dynamic = false;
    for (int i = 0; i < d.nbDims; ++i) dynamic |= d.d[i] < 0;
    if (dynamic) {
        IOptimizationProfile* profile = builder->createOptimizationProfile();
        Dims4 fixed(1, 3, kDefaultInput, kDefaultInput);
        profile->setDimensions(in->getName(), OptProfileSelector::kMIN, fixed);
        profile->setDimensions(in->getName(), OptProfileSelector::kOPT, fixed);
        profile->setDimensions(in->getName(), OptProfileSelector::kMAX, fixed);
        config->addOptimizationProfile(profile);
    }

    std::unique_ptr<IHostMemory> plan(builder->buildSerializedNetwork(*network, *config));
    if (!plan) {
        std::cerr << "[engine] build failed\n";
        return false;
    }
    std::ofstream f(engine_path, std::ios::binary);
    if (!f) {
        std::cerr << "[engine] cannot write " << engine_path << "\n";
        return false;
    }
    f.write(static_cast<const char*>(plan->data()), static_cast<std::streamsize>(plan->size()));
    std::cout << "[engine] saved " << engine_path << " (" << plan->size() / (1024 * 1024)
              << " MiB)\n";
    return true;
}

bool TrtEngine::load(const std::string& engine_path) {
    std::ifstream f(engine_path, std::ios::binary);
    std::vector<char> data((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (data.empty()) return false;

    context_.reset();
    engine_.reset();
    runtime_.reset(nvinfer1::createInferRuntime(logger_));
    if (!runtime_) return false;
    engine_.reset(runtime_->deserializeCudaEngine(data.data(), data.size()));
    if (!engine_) return false;
    context_.reset(engine_->createExecutionContext());
    return context_ != nullptr;
}

bool TrtEngine::setup_io() {
    using namespace nvinfer1;
    if (engine_->getNbIOTensors() != 2) {
        std::cerr << "[engine] expected 1 input + 1 output, got " << engine_->getNbIOTensors()
                  << " tensors\n";
        return false;
    }
    for (int i = 0; i < engine_->getNbIOTensors(); ++i) {
        const char* name = engine_->getIOTensorName(i);
        if (engine_->getTensorDataType(name) != DataType::kFLOAT) {
            std::cerr << "[engine] tensor " << name << " is not float32\n";
            return false;
        }
        if (engine_->getTensorIOMode(name) == TensorIOMode::kINPUT) {
            input_name_ = name;
            Dims d = engine_->getTensorShape(name);
            for (int k = 0; k < d.nbDims; ++k)
                if (d.d[k] < 0) d.d[k] = (k == 0) ? 1 : (k == 1 ? 3 : kDefaultInput);
            context_->setInputShape(name, d);
        } else {
            output_name_ = name;
        }
    }
    input_dims_ = context_->getTensorShape(input_name_.c_str());
    output_dims_ = context_->getTensorShape(output_name_.c_str());
    std::cout << "[engine] input  " << input_name_ << " " << dims_str(input_dims_) << "\n"
              << "[engine] output " << output_name_ << " " << dims_str(output_dims_) << "\n";

    if (d_input_) cudaFree(d_input_);
    if (d_output_) cudaFree(d_output_);
    CUDA_CHECK(cudaMalloc(&d_input_, volume(input_dims_) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_output_, volume(output_dims_) * sizeof(float)));
    return context_->setTensorAddress(input_name_.c_str(), d_input_) &&
           context_->setTensorAddress(output_name_.c_str(), d_output_);
}

bool TrtEngine::enqueue(cudaStream_t stream) { return context_->enqueueV3(stream); }

}  // namespace sc
