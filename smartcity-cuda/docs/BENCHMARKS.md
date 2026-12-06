# Benchmarks: where the time goes, and how the bottleneck moved

All numbers: Kaggle, Tesla T4 (sm_75), driver 580, CUDA 13.0, TensorRT 10.14 (FP16),
GStreamer 1.24.2, OpenCV 4.6. Clip `configs/video4.yaml`: 1280x720, 30 FPS, 536 frames,
first 10 frames excluded. Raw data: `scripts/bench_video_io.sh` (12 runs, alternating order,
GPU SM clock sampled every 100 ms) and `scripts/profile.sh` (Nsight Systems).
All three backends report the same violation (frame 328, truck #12, RED).

## 1. The three video paths

| Backend | Decode | How the frame reaches `d_frame` | Output encode |
|---|---|---|---|
| `opencv` | FFmpeg on the CPU, main thread | CPU BGR → pinned → `cudaMemcpy2DAsync` (2.76 MB) | MPEG-4 Part 2, main thread |
| `gst` | NVDEC (`nvh264dec`, picked by `uridecodebin`) → copied to CPU → `videoconvert` NV12→BGR on the CPU | memcpy into pinned → upload (2.76 MB) | x264 in GStreamer threads |
| `gst-cuda` | NVDEC → stays in GPU memory (`memory:CUDAMemory`, NV12) | `nv12_to_bgr` kernel reads NVDEC's surface directly (no upload) | x264 in GStreamer threads; frame copied back only to draw |

## 2. Results (average of 2 runs each)

| Backend | Output | End-to-end FPS | Wall ms / frame | Bottleneck |
|---|---|---|---|---|
| opencv | MP4 | 94.8 | 10.55 | Encoder on the main thread (6.5 ms) |
| gst | MP4 | 130.3 | 7.68 | Encoder hand-off (2.8 ms) |
| **gst-cuda** | MP4 | **156.8** | **6.38** | Encoder hand-off (2.3 ms) |
| opencv | none | 316.1 | 3.16 | CPU: TensorRT launch + decode |
| gst | none | 237.0 | 4.22 | CPU colour conversion after NVDEC (2.5 ms) |
| **gst-cuda** | none | **515.0** | **1.94** | **GPU (busy ~97 % of the frame)** |

Speed-up of zero-copy: **1.65x** over OpenCV with video output, **1.63x** without.

## 3. Main-thread breakdown (ms per frame, run averages)

| Step | opencv MP4 | gst MP4 | gst-cuda MP4 | opencv none | gst none | gst-cuda none |
|---|---|---|---|---|---|---|
| Get next decoded frame | 1.07 | 0.97 | **0.10** | 1.10 | **2.46** | **0.03** |
| Frame into GPU (GPU time) | 0.25 upload | 0.24 upload | **0.05 kernel** | 0.26 upload | 0.26 upload | **0.04 kernel** |
| Frame back to CPU (GPU time) | - | - | 0.22 | - | - | - |
| Wait for GPU (not hidden) | 1.12 | 0.69 | 0.94 | 0.10 | 0.03 | 0.86 |
| Draw | 0.73 | 1.33 | 1.08 | 0.77 | 0.65 | **0.005** (skipped) |
| Hand frame to encoder | 6.51 | 2.78 | 2.29 | - | - | - |
| Queue GPU work (≈ TensorRT `enqueueV3`) + snapshots/CSV | 1.11 | 1.90 | 1.96 | 1.19 | 1.07 | 1.05 |

The last row is wall time minus the other rows (the summary table does not list `enqueue`
separately); it also contains the violation snapshot / CSV time, about 0.2 ms per frame on
average in the gst-cuda MP4 run. With GStreamer output the launch time rises from ~1.1 to
~1.7 ms; the likely reason is that x264's encoder threads compete with the main thread for
the CPU cores (not yet verified).

## 4. What the numbers show

1. **Moving the encoder off the main thread** is the first win (OpenCV → GStreamer, +37 % with
   output). `cv::VideoWriter` encodes before the loop continues; GStreamer copies the frame into a
   `GstBuffer` and returns while `x264enc` works in its own threads.
2. **GPU decoding alone made the no-output case slower** (OpenCV 316 → GStreamer 237 FPS). NVDEC
   decodes on the GPU, but GStreamer then copies the frame to the CPU and `videoconvert` turns
   NV12 into BGR on one core (2.5 ms). The expensive part was the colour conversion, not the decode.
3. **Keeping the frame on the GPU fixes that** (515 FPS): a 0.04 ms CUDA kernel replaces the
   CPU conversion, the pinned-memory copy and the 2.76 MB upload. Nsight Systems confirms
   **2 host-to-device copies in 300 frames** (both at start-up) versus one per frame before.
4. **Without output the GPU is now the limit**: GPU time 1.86 ms per frame vs 1.91 ms wall time.
   TensorRT is ~1.7 ms of it; our own kernels (NV12, preprocess, light, decode + NMS) are under 0.2 ms.
5. **The GPU clock explains the "different TensorRT speed" between backends.**

   | Runs | Avg SM clock | TensorRT |
   |---|---|---|
   | opencv + MP4 (GPU idles while the CPU encodes) | 604–906 MHz | 2.55–3.12 ms |
   | gst / gst-cuda + MP4 | 1061–1115 MHz | 2.44–2.63 ms |
   | any backend, no output (GPU busy) | 1158–1258 MHz | 1.49–1.78 ms |

   An idle GPU lowers its clock, so the same engine takes up to 2x longer. Benchmarks must report
   the clock (or lock it) to be comparable.
6. **The TensorRT launch costs 1–2 ms of CPU per frame** (more while x264 also uses the CPU). Nsight Systems shows the
   `ExecutionContext::enqueueV3` NVTX range is ~90 % of `queue GPU work` (median 1.5 ms with
   OpenCV, 2.3 ms with zero-copy under tracing). YOLOv8n runs as many small kernels per frame,
   e.g. 46 `generatedNativePointwise` and ~27 reformat-copy launches, and each launch costs the
   CPU a few microseconds. With video output the CPU is the limit, so this is the next target:
   **CUDA Graphs** (capture the frame's GPU work once, replay it with one launch).

## 5. CUDA Graph (`--cuda-graph`, version 1.4.0)

Everything after "frame is in `d_frame`" (preprocess, light kernel, TensorRT, decode + sort +
NMS, the small copies back) is recorded once with stream capture on frame 1
(`cudaStreamCaptureModeThreadLocal`, so GStreamer's threads are unaffected) and replayed with one
`cudaGraphLaunch` per frame: **177 graph nodes**. The frame-into-`d_frame` step stays outside,
because NVDEC hands over a different surface every frame.

Second benchmark session (16 runs, same method; absolute numbers are a few percent higher than
in the first session for every backend, so compare within this table):

| Variant | FPS with MP4 | FPS without output | Queue GPU work, with / without output | GPU ms / frame with MP4 |
|---|---|---|---|---|
| opencv | 101.6 | 346.6 | 0.97 / 1.03 | 3.13 |
| gst | 146.8 | 257.8 | 1.82 / 0.93 | 2.68 |
| gst-cuda | 172.0 | 521.0 | 1.82 / 0.87 | 2.70 |
| **gst-cuda + graph** | **178.2** | 511.7 | **0.23 / 0.11** | **2.33** |

What it shows:

1. **CPU launch time −87 %** (1.82 → 0.23 ms with output, 0.87 → 0.11 ms without).
2. **With output, GPU time per frame drops 2.70 → 2.33 ms**: without the graph the GPU had small
   idle gaps waiting for the CPU to launch the next kernel; replayed from a graph, the kernels run
   back to back. Result: **+3.6 % FPS**.
3. **Without output, no change** (within noise): the GPU was already busy the whole frame
   (the report's bottleneck line says `GPU`), so cheaper launches cannot help.
4. **The freed CPU time becomes waiting time** ("wait for GPU" 0.84 → 2.1 ms with output). The
   loop is serial: the CPU cannot draw frame N before the GPU has its boxes. To turn the freed time
   into FPS the loop must overlap frames (GPU works on frame N while the CPU draws and encodes
   frame N−1): **frame pipelining**, the next optimisation. Ideal frame time then becomes
   max(CPU, GPU) instead of their sum.
5. The Nsight Systems report shrinks from 4.6 MB to 0.9 MB for 300 frames: one graph launch per
   frame instead of 177 traced operations.

## 6. Next optimisations (measured against these numbers)

| Idea | Expected effect | Where it helps |
|---|---|---|
| ~~CUDA Graph for preprocess + TensorRT + NMS~~ | done (section 5): launch −87 %, +3.6 % FPS with output | |
| Frame pipelining (GPU on frame N, CPU on N−1) | frame time → max(CPU, GPU) | With output |
| GPU drawing kernel + NVENC (`nvcudah264enc`) | removes the 0.22 ms copy back, CPU drawing and x264 | With output |
| INT8 TensorRT engine (calibrated) | TensorRT ~1.7 ms → lower | Without output (GPU-bound) |
| Batch several cameras per inference | higher GPU utilisation per launch | Multi-camera |

## 7. Profiling notes

- Nsight Systems works on Kaggle (`scripts/profile.sh`); timelines in `out/prof/*.nsys-rep`.
- Nsight Compute does not: Kaggle blocks GPU performance counters (`ERR_NVGPUCTRPERM`).
  Kernel-level metrics need a machine where the driver allows profiling.
- Times measured under Nsight tracing are higher than in the benchmark (tracing adds cost
  to every CUDA call); compare traced runs with each other only.
