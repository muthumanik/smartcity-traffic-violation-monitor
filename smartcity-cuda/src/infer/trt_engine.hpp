#pragma once
#include <NvInfer.h>
#include <cuda_runtime.h>

#include <memory>
#include <string>
#include <vector>

namespace sc {

class TrtLogger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override;
};

// Minimal TensorRT wrapper for a single-input / single-output network.
//  - First run: parses the ONNX file, builds an optimised engine (FP16 if
//    asked) and saves it to `engine_path` (takes a few minutes on a T4).
//  - Later runs: loads the saved engine directly (a few hundred ms).
// Engines are specific to the GPU model and TensorRT version, so they are
// never committed to git.
class TrtEngine {
public:
    TrtEngine() = default;
    ~TrtEngine();
    TrtEngine(const TrtEngine&) = delete;
    TrtEngine& operator=(const TrtEngine&) = delete;

    bool load_or_build(const std::string& onnx_path, const std::string& engine_path, bool fp16);

    // Queue inference on `stream` (asynchronous).
    bool enqueue(cudaStream_t stream);

    float* input() const { return d_input_; }
    float* output() const { return d_output_; }
    const nvinfer1::Dims& input_dims() const { return input_dims_; }
    const nvinfer1::Dims& output_dims() const { return output_dims_; }

private:
    bool build(const std::string& onnx_path, const std::string& engine_path, bool fp16);
    bool load(const std::string& engine_path);
    bool setup_io();

    TrtLogger logger_;
    // Destruction order matters: context, then engine, then runtime.
    std::unique_ptr<nvinfer1::IRuntime> runtime_;
    std::unique_ptr<nvinfer1::ICudaEngine> engine_;
    std::unique_ptr<nvinfer1::IExecutionContext> context_;

    std::string input_name_, output_name_;
    nvinfer1::Dims input_dims_{}, output_dims_{};
    float* d_input_ = nullptr;
    float* d_output_ = nullptr;
};

}  // namespace sc
