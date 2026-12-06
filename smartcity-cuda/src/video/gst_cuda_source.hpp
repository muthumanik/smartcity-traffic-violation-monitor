#pragma once
// Zero-copy GPU input: NVDEC decodes, and the frame stays in GPU memory.
//
//   uridecodebin ! cudaupload ! [cudaconvert !] video/x-raw(memory:CUDAMemory),format=NV12 ! appsink
//
// With an H.264/H.265 file and NVDEC available, uridecodebin picks nvh264dec,
// which already outputs CUDA memory in NV12, so cudaupload passes the buffer
// through untouched (cudaconvert is used only if this GStreamer build has it). (For a codec NVDEC cannot decode, the CPU decodes and
// cudaupload copies the frame to the GPU once: slower, but it still works.)
//
// GStreamer is given OUR CUDA context (the CUDA runtime's primary context), so
// the device pointers it returns are valid in our kernels.
//
// Usage per frame:
//   GpuFrame f;  src.acquire(f);   // f.y / f.uv are device pointers
//   ... launch kernels reading f.y / f.uv on `stream` ...
//   cudaStreamSynchronize(stream);  // our kernels are done with it
//   src.release(f);                 // the decoder may now reuse that memory

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace sc {

struct GpuFrame {
    const uint8_t* y = nullptr;   // device pointer, Y plane
    const uint8_t* uv = nullptr;  // device pointer, interleaved UV plane
    size_t y_pitch = 0, uv_pitch = 0;
    double pts_sec = -1;
    void* handle = nullptr;       // internal: the mapped GStreamer buffer
};

struct ColourInfo {
    float kr = 0.2126f, kb = 0.0722f;  // BT.709 unless the stream says otherwise
    bool full_range = false;
    std::string name = "bt709 limited";
};

class GstCudaFrameSource {
public:
    GstCudaFrameSource();
    ~GstCudaFrameSource();
    GstCudaFrameSource(const GstCudaFrameSource&) = delete;
    GstCudaFrameSource& operator=(const GstCudaFrameSource&) = delete;

    // custom_pipeline: optional, must end in
    //   "video/x-raw(memory:CUDAMemory),format=NV12 ! appsink name=sink"
    // Call after the CUDA runtime is initialised on `cuda_device`.
    bool open(const std::string& uri, int cuda_device = 0, const std::string& custom_pipeline = "");

    int width() const;
    int height() const;
    double fps() const;
    const ColourInfo& colour() const;
    std::string decoders() const;  // elements GStreamer picked, e.g. "nvh264dec"

    bool acquire(GpuFrame& f);  // false at end of stream / error
    void release(GpuFrame& f);  // safe on an empty frame
    bool restart();             // rewind a file (live: rebuild the pipeline)

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace sc
