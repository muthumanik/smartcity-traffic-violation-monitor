# Architecture

Real-time red-light violation detection: one C++ process, one CUDA stream, video through
GStreamer, detection with TensorRT, hand-written CUDA kernels around it, tracking and the
traffic rule on the CPU.

## 1. Data flow (default: `--backend gst-cuda --cuda-graph`)

```mermaid
flowchart TD
    SRC["Video file / RTSP / HLS"] --> GIN["GStreamer ingest<br/>uridecodebin → nvh264dec (NVDEC)<br/>memory:CUDAMemory, NV12"]
    GIN -->|"device pointers (no copy)"| NV12["K0 nv12_to_bgr kernel<br/>→ d_frame (BGR, pitched)"]
    subgraph GRAPH["CUDA graph: 177 nodes, one cudaGraphLaunch per frame"]
        PRE["K1 letterbox + BGR→RGB + /255 + CHW<br/>→ TensorRT input 1×3×640×640"]
        LIGHT["K2 traffic-light colour vote<br/>(warp ballot + atomics) → 4 counters"]
        TRT["TensorRT YOLOv8n FP16<br/>→ 1×84×8400"]
        POST["K3 init, K4 decode (atomic compaction),<br/>CUB radix sort, K5 NMS bitmask, K6 NMS reduce"]
        PRE --> TRT --> POST
    end
    NV12 --> PRE
    NV12 --> LIGHT
    POST -->|"≤300 boxes, 7.2 KB"| CPU["CPU: IoU tracker → stop-line rule<br/>→ violation events, CSV, snapshot"]
    LIGHT -->|"16 B"| CPU
    NV12 -.->|"only if drawing: D2H 2.76 MB"| DRAW["CPU: draw boxes, line, HUD"]
    CPU --> DRAW
    DRAW --> GOUT["GStreamer egress<br/>appsrc → videoconvert → x264enc → mp4mux<br/>(or any --gst-sink pipeline)"]
```

## 2. Source layout

| Directory | Contents |
|---|---|
| `src/app/` | `main.cpp`: the frame loop, timing, report, CUDA graph capture |
| `src/video/` | `FrameSource` / `FrameSink` interface; GStreamer (`gst_io`), zero-copy GPU source (`gst_cuda_source`), OpenCV fallback (`opencv_io`) |
| `src/cuda/` | Kernels: `preprocess.cu` (K1), `light_state.cu` (K2), `postprocess.cu` (K3–K6 + CUB), `nv12.cu` (K0); `cuda_utils.hpp` (error checks, timers) |
| `src/infer/` | `trt_engine`: build engine from ONNX or load the cached one, bind I/O, `enqueueV3` |
| `src/tracking/` | IoU tracker (greedy matching, bottom-centre anchor) |
| `src/violations/` | Stop-line monitor: side-of-line crossing, once per track, red → violation |
| `src/core/` | Types, YAML config, drawing, NVTX helpers |
| `tools/`, `tests/`, `bench/`, `examples/` | Calibration tool, logic tests, kernel benchmark, step-by-step learning programs |

## 3. Threads

| Thread | Owner | Work |
|---|---|---|
| Main | our code | Queue GPU work, take next frame, wait for GPU, tracker + rule, draw, hand frame to encoder |
| Decode | GStreamer | Demux, parse, NVDEC decode (and for `gst`: copy to CPU + `videoconvert`) into `appsink` (≤ 4 queued frames; for live sources ≤ 2 and the oldest is dropped) |
| Encode | GStreamer | `appsrc` → colour conversion → x264 (its own worker threads) → mux → file |

The main thread never decodes or encodes; it only exchanges buffers with GStreamer. The GPU work
of a frame overlaps with taking the next frame from `appsink`.

## 4. One frame on the main thread

```
cudaEventRecord(ev0)
K0 nv12_to_bgr(NVDEC surface → d_frame)            // or cudaMemcpy2DAsync upload (opencv / gst)
cudaEventRecord(ev1)
cudaGraphLaunch(K1, K2, TensorRT, K3–K6, copies)   // or the same calls one by one without --cuda-graph
cudaEventRecord(ev2..ev4)
[if drawing] cudaMemcpy2DAsync(d_frame → pinned host frame)
cudaEventRecord(ev5)
acquire next frame (pointer from appsink)          // overlaps the GPU work
cudaStreamSynchronize(stream)                       // the only CPU-GPU sync per frame
release the NVDEC surface
tracker, stop-line rule, (draw, encode, snapshot)
```

## 5. GPU memory (allocated once, nothing allocated per frame)

| Buffer | Size | Notes |
|---|---|---|
| `d_frame` | 4096 × 720 B = 2.95 MB | BGR, rows padded to 4096 B (`cudaMallocPitch`) |
| TensorRT input | 1×3×640×640 float = 4.92 MB | written by K1, read by TensorRT (same address every frame) |
| TensorRT output | 1×84×8400 float = 2.82 MB | read by K4 |
| NMS work buffers | < 1 MB | ≤ 1024 candidates, 64-bit masks, CUB temp storage |
| Pinned host | 2 × 2.76 MB frame + boxes + counters | frame buffers only used when drawing (or for upload in `opencv` / `gst`) |

## 6. Synchronisation and ownership rules

- **One stream** (`cudaStreamNonBlocking`) carries all of our GPU work in order; one
  `cudaStreamSynchronize` per frame.
- **NVDEC surfaces**: GStreamer's decoder writes on its own stream; `acquire()` calls
  `gst_cuda_memory_sync` before our kernel reads it, and the surface is released only after our
  stream has finished with it. Two surfaces are held at most (current + next).
- **Shared CUDA context**: GStreamer is given the CUDA runtime's primary context
  (`gst_cuda_context_new_wrapped`), so its device pointers are valid in our kernels.
- **Graph capture** uses `cudaStreamCaptureModeThreadLocal`, so CUDA calls from GStreamer's
  threads during capture are neither captured nor rejected. TensorRT runs once normally (frame 0)
  before capture, as TensorRT recommends. All captured buffers have fixed addresses and sizes.
- **Encoder hand-off**: `FrameSink::write` copies the frame into a new `GstBuffer` with a PTS,
  because our pinned buffer is reused while the encoder may still be working on the old frame.
  `close()` sends EOS and waits for it so `mp4mux` writes a playable file.

## 7. Video backends

| `--backend` | Frame path | Extra CPU work per frame |
|---|---|---|
| `opencv` | FFmpeg decode (CPU) → pinned → upload | decode on the main thread, MPEG-4 encode on the main thread |
| `gst` | NVDEC → copy to CPU → `videoconvert` → pinned → upload | 1 copy + CPU colour conversion (in GStreamer's thread) |
| `gst-cuda` | NVDEC surface → K0 → `d_frame` | none on input; one D2H copy only if drawing |

## 8. Known limits

- One camera, one stream; batching several cameras into one inference is future work.
- Drawing and x264 run on the CPU, so with video output the frame returns to the CPU (0.22 ms)
  and the encoder hand-off is the bottleneck. Planned: GPU overlay kernel + NVENC.
- The loop is serial (the CPU waits for frame N's boxes before drawing it); frame pipelining is
  the next optimisation.
- GPU NMS uses atomics, so equal-score ties can order differently between runs (194/200 frames
  identical to the CPU reference in step 6); results are equivalent.
- The stop line and light position are calibrated per camera (`tools/calibrate`, YAML).
