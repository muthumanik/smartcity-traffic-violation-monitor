# smartcity_traffic_violation_monitor

A C++ / CUDA / TensorRT / GStreamer pipeline that watches a traffic junction camera and flags
**red-light violations**: vehicles that cross the stop line while the signal is red.
It is the first module of a larger *smart city* video-analytics project.

Every per-pixel and per-box step around the neural network runs in a **hand-written
CUDA kernel**, and every stage is measured on a real GPU.

**Results on a Tesla T4** (1280x720, YOLOv8n FP16, same violation found in every configuration):

| | FPS, no video output | FPS, annotated MP4 output |
|---|---|---|
| OpenCV video I/O (baseline) | 316 | 95 |
| GStreamer, NVDEC frames kept in GPU memory (zero-copy) | **515** | 157 |
| + CUDA graph (measured in session 2 against 521 / 172 without it) | 512 (GPU-bound, unchanged) | **178** (+3.6 %) |

How each step was found and measured: [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) ·
design: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) · Nsight Systems: [`docs/PROFILING.md`](docs/PROFILING.md)

---

## Pipeline

```
 file / RTSP / HLS ─▶ GStreamer: uridecodebin → nvh264dec (NVDEC) → NV12 in GPU memory → appsink
      │  device pointers, no copy (GStreamer and our kernels share one CUDA context)
      ▼
 ┌──────────────────────────── GPU (one CUDA stream) ─────────────────────────────┐
 │ [K0] NV12 → BGR         NVDEC surface → d_frame (replaces the 2.76 MB upload)   │
 │ ┌─────────────── one CUDA graph, 177 nodes, one launch per frame ────────────┐ │
 │ │ [K1] fused preprocess  letterbox + bilinear + BGR→RGB + /255 + HWC→CHW      │ │
 │ │ [K2] traffic light     HSV colour vote in ROI, warp ballot + atomics        │ │
 │ │ [TRT] YOLOv8n          TensorRT FP16 engine                                 │ │
 │ │ [K3-K4] decode         one thread / anchor, best class, atomic compaction   │ │
 │ │ [CUB] radix sort       candidates by score                                  │ │
 │ │ [K5] NMS mask          64×64 tiles in shared memory → 64-bit masks          │ │
 │ │ [K6] NMS reduce        single block, shared-memory bitset                   │ │
 │ └─────────────────────────────────────────────────────────────────────────────┘ │
 └─────────────────────────────────────────────────────────────────────────────────┘
      │  async D2H of the final boxes only (pinned)
      ▼
 IoU tracker → stop-line crossing check → violation snapshot + CSV → overlay (CPU)
      │
      ▼
 GStreamer: appsrc ! videoconvert ! queue ! x264enc ! h264parse ! mp4mux ! filesink
            (or your own chain: RTSP/UDP stream, on-screen display, NVENC)
```

Video input and output go through a small `FrameSource` / `FrameSink` interface
(`src/video/`). GStreamer is the default; `--backend opencv` switches back to
`cv::VideoCapture` / `cv::VideoWriter` for comparison.

## Results (Tesla T4 on Kaggle, CUDA 13.0, TensorRT 10.14)

Full pipeline, `configs/video4.yaml`, 1280x720, 536 frames (first 10 excluded):

| Stage | ms / frame |
|---|---|
| H2D upload (pinned) | 0.281 |
| Preprocess + traffic-light kernels | 0.043 |
| TensorRT YOLOv8n FP16 | 1.524 |
| Decode + CUB sort + NMS kernels | 0.056 |
| **GPU total** | **1.904** (525 FPS) |
| **End-to-end** (decode, track, draw; no video output) | **3.158 (316.6 FPS)** |
| End-to-end with annotated MP4 output (OpenCV video I/O, earlier run) | 10.685 (93.6 FPS) |

### Video path: OpenCV → GStreamer → GStreamer zero-copy

Same program and clip, only `--backend` changed; average of 2 runs each, all find the same
violation (frame 328). Details, per-step breakdown and GPU clocks: [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

| Backend | FPS with MP4 output | FPS without output | Frame into GPU |
|---|---|---|---|
| `opencv` (FFmpeg decode, encode on main thread) | 94.8 | 316.1 | 2.76 MB upload |
| `gst` (NVDEC, then CPU colour conversion; x264 in its own threads) | 130.3 | 237.0 | 2.76 MB upload |
| **`gst-cuda`** (NVDEC frame stays in GPU memory, NV12 kernel) | **156.8** | **515.0** | **none** (0.04 ms kernel) |
| `gst-cuda --cuda-graph` (session 2, where plain gst-cuda measured 172.0 / 521.0) | **178.2** | 511.7 | none |

- Encoding off the main thread is the first win (+37 % with output).
- GPU decoding alone made the no-output case *slower* (316 → 237 FPS): after NVDEC, GStreamer
  copied the frame back and converted NV12 → BGR on one CPU core (2.5 ms per frame).
- Keeping the frame on the GPU removes that: Nsight Systems shows 2 host-to-device copies in
  300 frames (start-up only). Without output the GPU is then busy ~97 % of each frame.
- Nsight Systems showed TensorRT's `enqueueV3` costs 1–2 ms of CPU per frame (many small kernel
  launches). Replaying the frame's 177 GPU operations as one **CUDA graph** cuts that by 87 % and
  removes the GPU's idle gaps between launches (+3.6 % FPS with output). The freed CPU time turns
  into waiting because the loop is serial, which makes frame pipelining the next step.

Kernel benchmarks:

| What | CPU | GPU | Speed-up |
|---|---|---|---|
| Preprocess, 1280x720 → 640x640 (OpenCV, 5 passes vs 1 fused kernel) | 2.50 ms | 0.035 ms | **71x** |
| YOLO decode + NMS (CPU incl. 2.7 MB copy vs GPU kernels) | 1.82 ms | 0.114 ms | **16x** |
| Frame upload, pageable vs pinned memory | 0.63 ms | 0.28 ms | **2.2x** |
| Serial vs double-buffered pipeline (YOLO-sized GPU load) | 5.56 ms | 4.06 ms | **+37% FPS** |

Notes from the measurements:
- The preprocess kernel moves ~7.7 MB in 0.035 ms ≈ 210 GB/s, about 65% of the T4's peak memory bandwidth.
- With MP4 output the pipeline is **CPU-bound** (the video encoder costs ~7.5 ms/frame).
- TensorRT measured 3.1 ms while the GPU idled between slow frames and 1.5 ms when kept busy:
  the T4 lowers its clock when idle, so benchmarks need warm-up and a busy GPU.
- GPU and CPU post-processing agree on 194/200 frames; the rest differ only in which of two
  boxes with **equal FP16 scores** is kept (atomic append order is not deterministic).

## CUDA techniques used

| Where | Technique |
|---|---|
| `src/cuda/preprocess.cu` | Kernel fusion, coalesced planar writes, pitched memory |
| `src/cuda/light_state.cu` | `__ballot_sync` + `__popc` warp vote, shared-memory atomics |
| `src/cuda/postprocess.cu` | `atomicAdd` stream compaction, CUB radix sort, shared-memory tiling, bitmask NMS |
| `src/app/main.cpp` | Pinned memory, async copies, CUDA events, CPU/GPU overlap (double buffering) |
| `src/infer/trt_engine.cpp` | TensorRT 10 C++ API, ONNX parser, FP16, engine caching |

## Learn it step by step

| Step | Program | Topic | Runs on |
|---|---|---|---|
| 1 | `examples/step1_playground.cpp` | IoU tracker + stop-line rule | Mac / any CPU |
| 2 | `examples/step2_preprocess.cu` | Threads, blocks, coalescing, fused kernel | GPU |
| 3 | `examples/step3_streams.cu` | Pinned memory, streams, CPU/GPU overlap | GPU |
| 4 | `examples/step4_light.cu` | Warp vote, shared memory, atomics | GPU |
| 5 | `examples/step5_tensorrt.cpp` | TensorRT engine, YOLOv8 output format | GPU + TensorRT |
| 6 | `examples/step6_postprocess.cpp` | GPU decode, CUB sort, bitmask NMS | GPU + TensorRT |

Two Kaggle guides, each with a matching notebook:
- **Run it:** [`docs/RUN_GUIDE.md`](docs/RUN_GUIDE.md) / `notebooks/run_project.ipynb`: two cells, then real-time violation detection.
- **Learn it:** [`docs/LEARN_GUIDE.md`](docs/LEARN_GUIDE.md) / `notebooks/learn_steps.ipynb`: every step with explanations, predictions, reference results and exercises.

## Repository layout

```
src/core/        config (YAML), shared types, drawing
src/cuda/        CUDA kernels: preprocess, traffic light, YOLO post-process + NMS
src/infer/       TensorRT engine wrapper
src/tracking/    IoU multi-object tracker
src/violations/  stop-line crossing + red-light rule
src/video/       video input/output: GStreamer (default) and OpenCV backends
src/app/         main pipeline (traffic_violation)
examples/        step-by-step learning programs (steps 1-6)
tools/           calibrate: mark stop line + light ROI; video_io_bench: test/time video I/O
                 (both CPU only, run on macOS)
bench/           preprocess benchmark CPU vs GPU
tests/           CPU unit tests for tracker / rules / config
configs/         per-junction YAML configs (demo.yaml template, video4.yaml)
scripts/         Kaggle setup, model export, video download
notebooks/       Kaggle notebooks: run_project, learn_steps
docs/            RUN_GUIDE.md (run it), LEARN_GUIDE.md (learn it), ARCHITECTURE.md,
                 BENCHMARKS.md, PROFILING.md
data/            test videos (not committed; see data/README.md)
```

## Quick start

### Kaggle (GPU)

See [`docs/RUN_GUIDE.md`](docs/RUN_GUIDE.md) (same cells as `notebooks/run_project.ipynb`).
One script prepares each session: newest code from the dataset, packages (cached between
sessions), model, videos, build:
```bash
bash <dataset>/smartcity-cuda/scripts/kaggle_session.sh <dataset>/smartcity-cuda
cd /kaggle/working/smartcity-cuda
./build/traffic_violation --config configs/video4.yaml --backend gst-cuda --output out/video4.mp4
bash scripts/bench_video_io.sh configs/video4.yaml 2     # OpenCV vs GStreamer vs zero-copy
bash scripts/install_profilers.sh && bash scripts/profile.sh   # Nsight Systems / Compute
```

### Any Linux machine with an NVIDIA GPU
```bash
bash scripts/setup_kaggle.sh            # OpenCV + GStreamer + TensorRT (apt, Ubuntu)
bash scripts/export_model.sh models     # yolov8n.pt -> yolov8n.onnx (one time)
bash scripts/get_videos.sh              # test videos into data/
cmake -S . -B build -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
cmake --build build -j
./build/traffic_violation --config configs/video4.yaml --backend gst-cuda
```

### Live mode (runs like a real camera)
```bash
# recorded video at real-time speed, looping forever, latest frame written to out/live.jpg
./build/traffic_violation --config configs/video4.yaml --realtime --loop --no-output \
                          --preview out/live.jpg --duration 60
# a real live stream (HLS or RTSP); reconnects if it drops
./build/traffic_violation --config configs/live_detection.yaml --video "https://.../playlist.m3u8" \
                          --loop --no-output --preview out/live.jpg
```
Violations are printed the moment they happen; the Kaggle notebooks show
`out/live.jpg` updating live.

### GStreamer options
```bash
# your own ingest pipeline (must end in BGR into "appsink name=sink"), e.g. an RTSP camera
./build/traffic_violation --config configs/live_detection.yaml --loop --no-output --gst-source \
  "rtspsrc location=rtsp://CAMERA latency=100 ! rtph264depay ! h264parse ! avdec_h264 ! videoconvert ! video/x-raw,format=BGR ! appsink name=sink"
# stream the annotated result over RTP/UDP instead of writing a file
./build/traffic_violation --config configs/video4.yaml --no-output --gst-sink \
  "videoconvert ! x264enc tune=zerolatency speed-preset=ultrafast ! rtph264pay ! udpsink host=127.0.0.1 port=5000"
# GPU encoder (if the nvcodec plugin is available) for the default MP4 output
./build/traffic_violation --config configs/video4.yaml --gst-encoder nvh264enc
# old OpenCV path, for comparison
./build/traffic_violation --config configs/video4.yaml --backend opencv
```
`--loop` rewinds a file with a flushing seek and rebuilds the pipeline when a live
stream drops. For RTSP/UDP sources the appsink keeps at most 2 frames and drops
the oldest, so a slow frame never builds up latency. Test the video layer alone,
without a GPU: `./build/video_io_bench --video data/car-detection.mp4 --output out.mp4`.

### macOS (no NVIDIA GPU): calibration, tests and Step 1
```bash
brew install opencv cmake gstreamer    # or -DSC_WITH_GSTREAMER=OFF to skip GStreamer
cmake -S . -B build -DSC_TOOLS_ONLY=ON && cmake --build build -j
./build/test_logic
./build/video_io_bench --video data/car-detection.mp4 --output out.mp4
./build/step1_playground --show
./build/calibrate --video your.mp4 --config configs/your.yaml --frame 100
```

## Configuration

See `configs/video4.yaml`. All coordinates are in original video pixels.
A vehicle **crosses** when the bottom-centre of its box moves from the approach side
to the far side of the stop line. A crossing while the signal is RED (optionally
YELLOW) is a **violation**: a snapshot and a CSV row go to `violations_dir`.

## Roadmap

- [x] M1: recorded video, YOLOv8n TensorRT, CUDA pre/post-processing, red-light rule
- [ ] M2: Nsight Systems / Nsight Compute profiles, multi-camera batching
- [x] GStreamer video input/output (file, RTSP, HLS; MP4 or network stream out)
- [ ] M3: keep NVDEC frames on the GPU (CUDAMemory NV12 into the kernels), GPU overlay + NVENC output
- [ ] M4: more rules: wrong-way driving, helmet detection, over-speed, illegal parking
- [ ] M5: ByteTrack tracker (fixes ID switches after occlusion), deterministic NMS tie-break,
      strongly-typed FP16 network (replaces the deprecated `kFP16` flag)

## Credits and licences

- Code: MIT (see `LICENSE`).
- YOLOv8 model and exporter: Ultralytics, AGPL-3.0. Weights, ONNX files and engines are
  not committed.
- Test videos: Tiago Silva, *Dataset for Traffic Evaluation*, Zenodo, 2024,
  DOI [10.5281/zenodo.14041920](https://doi.org/10.5281/zenodo.14041920), CC BY 4.0;
  Intel IoT DevKit sample videos, CC BY 4.0. Videos are not committed; see `data/README.md`.
