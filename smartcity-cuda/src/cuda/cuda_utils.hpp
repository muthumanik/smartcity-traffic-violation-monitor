#pragma once
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

// Abort with file/line info on any CUDA error. Every CUDA call in this
// project goes through this macro.
#define CUDA_CHECK(call)                                                                  \
    do {                                                                                  \
        cudaError_t err__ = (call);                                                       \
        if (err__ != cudaSuccess) {                                                       \
            std::fprintf(stderr, "CUDA error '%s' at %s:%d\n  %s\n", #call, __FILE__,     \
                         __LINE__, cudaGetErrorString(err__));                            \
            std::exit(EXIT_FAILURE);                                                      \
        }                                                                                 \
    } while (0)

// Checks for errors from the last kernel launch (launch config errors).
#define CUDA_CHECK_LAST() CUDA_CHECK(cudaGetLastError())

namespace sc {

inline int div_up(int a, int b) { return (a + b - 1) / b; }

// Measures GPU time between two points on a stream with CUDA events.
// Events are recorded asynchronously, so timing does not stall the pipeline;
// read elapsed_ms() only after the stream has been synchronised.
class GpuTimer {
public:
    GpuTimer() {
        CUDA_CHECK(cudaEventCreate(&start_));
        CUDA_CHECK(cudaEventCreate(&stop_));
    }
    ~GpuTimer() {
        cudaEventDestroy(start_);
        cudaEventDestroy(stop_);
    }
    GpuTimer(const GpuTimer&) = delete;
    GpuTimer& operator=(const GpuTimer&) = delete;

    void start(cudaStream_t s) { CUDA_CHECK(cudaEventRecord(start_, s)); }
    void stop(cudaStream_t s) { CUDA_CHECK(cudaEventRecord(stop_, s)); }
    float elapsed_ms() const {
        float ms = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start_, stop_));
        return ms;
    }

private:
    cudaEvent_t start_{}, stop_{};
};

}  // namespace sc
