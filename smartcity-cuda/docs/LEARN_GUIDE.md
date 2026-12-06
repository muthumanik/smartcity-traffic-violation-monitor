# Learning guide: build a CUDA traffic system step by step

Seven steps, from CPU logic to a full GPU pipeline. Each step: **the idea → the code to read →
predict → run → what the result means → exercises**. Steps 2-6 run on a Kaggle T4; Step 1 also runs on a Mac.

| Step | Topic | Main file |
|---|---|---|
| 0 | Setup | `scripts/` |
| 1 | Tracker + stop-line rule (CPU) | `src/tracking/`, `src/violations/` |
| 2 | First CUDA kernel: fused preprocess | `src/cuda/preprocess.cu` |
| 3 | Pinned memory, streams, CPU/GPU overlap | `examples/step3_streams.cu`, `src/app/main.cpp` |
| 4 | Warp vote, shared memory, atomics: traffic-light colour | `src/cuda/light_state.cu` |
| 5 | TensorRT + YOLOv8n | `src/infer/trt_engine.cpp` |
| 6 | GPU decode, CUB sort, bitmask NMS | `src/cuda/postprocess.cu` |
| 7 | Full pipeline, calibration, live mode | `src/app/main.cpp`, `configs/` |

**Before you start (one time):**
1. Kaggle → **Create → New Dataset** → upload `smartcity-cuda.tar.gz` → name it `smartcity-cuda` → **Create**.
   (Already have it? Open the dataset → **New Version** → upload the new file.)
2. **Create → New Notebook** (or **File → Import Notebook** with the `.ipynb` from `notebooks/`).
3. Right panel: **Settings → Accelerator → GPU T4 x2** and **Settings → Internet → On**.
4. **+ Add Input → Your Datasets → smartcity-cuda** (latest version).

Every new Kaggle session: run the Step 0 cells again.

## Step 0: Setup

### 0.1 Check the GPU and CUDA

```python
!nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
!/usr/local/cuda/bin/nvcc --version | tail -2
```

Expect Tesla T4 and the CUDA release (13.0 at the time of writing).

### 0.2 Copy the project from the dataset

```bash
%%bash
cd /kaggle/working && rm -rf smartcity-cuda tmp_x
F=$(find /kaggle/input -path "*src/cuda/preprocess.cu" 2>/dev/null | head -1)
T=$(find /kaggle/input -name "smartcity-cuda*.tar.gz" 2>/dev/null | head -1)
if [ -n "$F" ]; then
  cp -r "$(dirname "$(dirname "$(dirname "$F")")")" smartcity-cuda      # Kaggle unpacked the archive
elif [ -n "$T" ]; then
  mkdir tmp_x && tar -xzf "$T" -C tmp_x && mv tmp_x/smartcity-cuda . && rm -rf tmp_x
else
  echo "Project not found - is the dataset added as input?"; find /kaggle/input -maxdepth 4 | head -40; exit 1
fi
chmod -R u+w smartcity-cuda
cd smartcity-cuda && ls && ls examples data
```

Expect the project folders, 6 step programs in `examples/`, and `data/car-detection.mp4`.

### 0.3 Install OpenCV, GStreamer and TensorRT (2-5 min)

```bash
%%bash
cd /kaggle/working/smartcity-cuda
bash scripts/setup_kaggle.sh 2>&1 | grep -v "^W:" | tail -15
```

The script picks the TensorRT build that matches the installed CUDA major version (CUDA 13 → `+cuda13.0`). Mixing them causes `held broken packages`.

### 0.4 Export YOLOv8n to ONNX

```bash
%%bash
cd /kaggle/working/smartcity-cuda
[ -f models/yolov8n.onnx ] || bash scripts/export_model.sh models 2>&1 | tail -3
ls -lh models/
```

The only Python step: Ultralytics turns `yolov8n.pt` into `yolov8n.onnx` (~13 MB). Everything at runtime is C++.

### 0.5 Download the test videos

```bash
%%bash
cd /kaggle/working/smartcity-cuda
bash scripts/get_videos.sh
```

video4 (main junction), video6, rlr_occasions (used in Step 4). Development only: don't publish frames from them.

### 0.6 Build everything with CMake

```bash
%%bash
cd /kaggle/working/smartcity-cuda
export PATH=/usr/local/cuda/bin:$PATH
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
      -DOpenCV_DIR=/usr/lib/x86_64-linux-gnu/cmake/opencv4 2>&1 | tail -3
cmake --build build -j4 2>&1 | grep -E "error|Built target"
```

Expect `Built target` for sc_core, calibrate, step1_playground, test_logic, sc_gpu, traffic_violation, bench_preprocess and step2-step6. `kFP16 is deprecated` warnings are harmless.

## Step 1: Tracker and stop-line rule (CPU)

**The idea.** YOLO sees one frame at a time and doesn't know that a car in frame 10 is the same car in
frame 11. A **tracker** gives each car an ID. A violation needs the same car **before** the line in one
frame and **past** it in the next, while the light is red.

**IoU** (intersection over union) = overlap area / total area of two boxes. At 25-30 FPS a car moves a
little, so its new box overlaps its old box a lot.

**The tracker** (`src/tracking/iou_tracker.cpp`), every frame: score all (track, detection) pairs by IoU,
keep pairs ≥ 0.3, match greedily best-first, unmatched tracks get `missed++` (deleted after 15),
unmatched detections become new tracks. A track is trusted after 2 hits (filters one-frame YOLO mistakes).
The car's position is the **bottom-centre** of its box, where the wheels touch the road.

**The rule** (`src/violations/red_light.cpp`): the side of the line from the 2D cross product
`(B−A).x·(P−A).y − (B−A).y·(P−A).x`; its sign compared with the **approach point** says "before" (+1) or
"past" (−1). A crossing = last side +1, now −1, inside the line's length, first time for this ID.
Crossing on RED = violation.

**Predict:** in the playground, which of the 4 objects (car A, car B, car C, ghost) gives a violation?

### 1.1 Unit tests and the playground

```bash
%%bash
cd /kaggle/working/smartcity-cuda
./build/test_logic
./build/step1_playground
```

Expect `All logic tests passed.` and `SUMMARY: crossings = 2, violations = 1`. On a Mac: `brew install opencv cmake`, `cmake -S . -B build -DSC_TOOLS_ONLY=ON && cmake --build build -j`, then `./build/step1_playground --show`.

**What it means.** Car B crosses on GREEN (legal), car A on RED (violation), car C passes outside the
line's length (ignored), the ghost appears once (never confirmed). In frame 7, car A comes back as a
**new ID**: hidden for one frame, it moved 24 px, IoU = 800/3200 = 0.25 < 0.3. That's the limit of a pure
IoU tracker; a Kalman filter (ByteTrack) predicts the motion.

**Exercises** (edit `examples/step1_playground.cpp`, rebuild with `cmake --build build`):
1. IoU threshold 0.3 → 0.2: does car A keep its ID?
2. `min_hits` 2 → 1: what happens to the ghost, and why is that risky?
3. Light turns red at frame 14 instead of 12: how many violations?
4. Approach point (280, 400) → (280, 100): what happens and why?

## Step 2: First CUDA kernel, fused preprocessing

**The idea.** YOLO needs 640x640, RGB, floats 0-1, planar (CHW). A video frame is any size, BGR,
uint8, interleaved (HWC). **Letterbox** keeps the shape: 1280x720 → 640x360 + grey bars (114) of 140 px.
OpenCV needs 5 passes over memory; our kernel does it in **one**.

**CUDA basics.** Host = CPU memory, device = GPU memory; copy between them with `cudaMemcpy`. A
`__global__` kernel runs once per thread. Threads form blocks (we use 32x8), blocks form a grid. Each
thread finds its pixel: `x = blockIdx.x * blockDim.x + threadIdx.x`.

**Read** `src/cuda/preprocess.cu`: boundary check → start grey → map to source with
`(rx + 0.5) * inv_scale − 0.5` → bilinear mix of 4 pixels → write 3 planes. 32 threads in x = one
**warp** writing 32 neighbouring floats = **coalesced** (one memory transaction).

**Predict:** how much faster than OpenCV on the CPU?

### 2.1 Run on a real frame

```python
!cd /kaggle/working/smartcity-cuda && ./build/step2_preprocess data/video4.mp4
```

Part 1 prints which thread handles which pixel (random order: threads really run in parallel). Then letterbox, pitch, CPU vs GPU time, max difference.

### 2.2 See input and output

```python
from IPython.display import Image, display
display(Image("/kaggle/working/smartcity-cuda/step2_input.png", width=600))
display(Image("/kaggle/working/smartcity-cuda/step2_output.png", width=400))
```

### 2.3 Memory safety check

```python
!cd /kaggle/working/smartcity-cuda && /usr/local/cuda/bin/compute-sanitizer ./build/step2_preprocess | tail -3
```

Expect `ERROR SUMMARY: 0 errors`.

**Reference results (T4):** 0.035 ms vs 2.5 ms CPU (**~71x**). The kernel moves ~7.7 MB in 0.035 ms ≈
210 GB/s, ~65% of the T4's peak bandwidth. Pitch 4096 vs 3840 bytes/row: `cudaMallocPitch` aligns rows.
Max difference ≈ 0.002 = half a colour level (OpenCV rounds to integers). The kernel's time depends on
frame size, not content.

**Exercises** (edit `examples/step2_preprocess.cu`, rebuild):
1. `dim3(4, 2)` → `dim3(8, 1)` in Part 1: which x, y values print?
2. Why is `pad_y = 140`?
3. Set `NET = 600`, then comment out `if (x >= dst_w || y >= dst_h) return;` in `src/cuda/preprocess.cu`
   and run `compute-sanitizer`: you'll see `Invalid __global__ write`. **Put the line back.**

## Step 3: Pinned memory, streams and CPU/GPU overlap

**Pinned memory.** Normal (pageable) memory can be moved or swapped by the OS, so the GPU's DMA engine
can't read it directly: the driver first copies it into a hidden pinned buffer (two copies). Pinned
(page-locked) memory from `cudaHostAlloc` stays put: one DMA copy, and `cudaMemcpyAsync` becomes truly
asynchronous. It's limited: allocate once, reuse.

**Streams.** A stream is a queue of GPU work: runs in order, calls return immediately,
`cudaStreamSynchronize` waits.

**Overlap (double buffering).** Serial: decode + copy + GPU per frame. Overlapped: the GPU works on frame N
from buffer A while the CPU decodes frame N+1 into buffer B → about max(decode, copy + GPU).

`gpu_work` repeats the kernel to imitate YOLO's cost (100 ≈ 3.5 ms).

**Predict:** with gpu_work = 1, will overlap help much? With gpu_work = 100?

### 3.1 Pageable vs pinned, serial vs overlapped

```bash
%%bash
cd /kaggle/working/smartcity-cuda
./build/step3_streams data/video4.mp4 300 100
for w in 1 100 300; do echo "--- gpu_work=$w"; ./build/step3_streams data/video4.mp4 300 $w | grep -E "SERIAL|OVERLAPPED"; done
```

**Reference results (T4):**

| gpu_work | Serial | Overlapped | Gain |
|---|---|---|---|
| 1 | 2.39 ms | 2.05 ms | +16% |
| 100 | 5.56 ms | 4.06 ms | **+37%** |
| 300 | 12.53 ms | 11.17 ms | +12% |

Overlap hides the **smaller** stage behind the bigger one, so the gain is biggest when CPU and GPU work
are similar. **The slowest stage sets the speed.** Pinned copies were ~2.2x faster than pageable.

**Exercise:** read the main loop in `src/app/main.cpp` and find the same 3 steps: queue GPU work, decode
the next frame into the other buffer, synchronize.

## Step 4: Traffic-light colour with a warp vote

**The idea.** For each pixel in the light's box: BGR → HSV. A **lit** lamp is bright (V ≥ 0.45) and
colourful (S ≥ 0.35); hue says red (< 20° or ≥ 330°), yellow (20-70°) or green (90-200°). Count votes;
most lit pixels wins; fewer than 2% lit → UNKNOWN (never guess).

**The CUDA problem: counting fast.** One `atomicAdd` per pixel makes thousands of threads queue on one
address. Three levels instead:
1. **Warp:** `__ballot_sync(0xffffffff, is_red)` → 32-bit mask of the votes; `__popc` counts the 1-bits.
2. **Block:** lane 0 of each warp does one `atomicAdd` on **shared memory**.
3. **Grid:** one thread per block adds the block total to global memory → 1 global atomic per block.

Every lane must join the ballot, so out-of-box threads vote "no" instead of `return`ing early.
A 5-frame majority vote smooths flicker.

**Predict:** warp 0 holds values 0-31 and votes "is even": the mask in hex? Warp 1 has only lanes 0-7 even?

### 4.1 Warp vote demo, synthetic lights, real light on video4

```python
!cd /kaggle/working/smartcity-cuda && ./build/step4_light data/video4.mp4 897 44 22 50
```

Expect masks `0x55555555` (16) and `0x000000ff` (8), each synthetic colour only in its own counter, then RED on video4.

### 4.2 Check the light box

```python
from IPython.display import Image, display
display(Image("/kaggle/working/smartcity-cuda/step4_roi.png", width=900))
display(Image("/kaggle/working/smartcity-cuda/step4_grid.png", width=900))
```

The grid image (lines every 100 px) is how you read coordinates for a new video.

### 4.3 Why a cut/compilation video fails

```python
!cd /kaggle/working/smartcity-cuda && ./build/step4_light data/rlr_occasions.mp4 534 150 22 40 | tail -8
```

The scene changes, the box loses the light → mostly UNKNOWN, plus a short false RED when something red passes through the box. A fixed camera is required.

**What to remember.** Small lamps + video compression smear red into orange, so red and "yellow" votes
mix (17 vs 13 on the compilation video). Keep the box **inside** the signal housing (its yellow paint
votes yellow). UNKNOWN when nothing is lit prevents false violations.

**Exercise:** read `classify_light_kernel` in `src/cuda/light_state.cu` and find the three counting levels.

## Step 5: TensorRT + YOLOv8n

**YOLO's output** is one table `[1, 84, 8400]`: 8400 columns = candidate positions from three grids
(80x80 + 40x40 + 20x20); rows 0-3 = box (cx, cy, w, h) in 640x640 pixels; rows 4-83 = one score per COCO
class. **Decode:** best class per column, keep ≥ 0.35, undo the letterbox. **NMS:** one object fires
several neighbouring columns; keep the best box, drop overlapping ones (IoU > 0.5).

**TensorRT** turns the ONNX file into an **engine** for this exact GPU: layer fusion, **FP16** (Tensor
Cores, half the memory traffic) and kernel auto-tuning. Building takes minutes once; the saved `.engine`
then loads in about a second. Engines only work on the same GPU model and TensorRT version.

Your Step 2 kernel writes straight into `engine.input()`: no extra copy.

**Predict:** how many columns pass 0.35 vs how many real objects? Inference time on a T4?

### 5.1 Build the engine and detect (first run ~4 min)

```python
!cd /kaggle/working/smartcity-cuda && ./build/step5_tensorrt models/yolov8n.onnx models/yolov8n_fp16.engine data/video4.mp4 60 2>&1 | grep -v -i deprecat
```

### 5.2 See the detections

```python
from IPython.display import Image, display
display(Image("/kaggle/working/smartcity-cuda/step5_detections.png", width=900))
```

### 5.3 Run again: the engine now loads from disk

```python
!cd /kaggle/working/smartcity-cuda && ./build/step5_tensorrt models/yolov8n.onnx models/yolov8n_fp16.engine data/video4.mp4 300 | head -5
```

**Reference results (T4):** build 249 s, engine 7 MiB (FP16 ≈ half the 13 MB ONNX), **2.0 ms** per
inference (495 FPS). 37 columns → 6 objects after NMS (4 cars + 2 traffic lights found by YOLO itself).
Strongest column 7194 is in the 40x40 grid (7194 − 6400 = 794 → row 19, col 34): each column predicts
near its own grid cell. cx = 520 → (520 − 0) / 0.5 = 1040 px = the car's box centre.

**Note:** `kFP16 is deprecated` (TensorRT 10.12+) still works; the newer way is a strongly-typed network.

## Step 6: Decode and NMS on the GPU

The CPU version copies the whole 2.7 MB output every frame and loops over 672,000 scores. On the GPU,
4 stages run on one stream and only the final boxes (a few hundred bytes) are copied back:

1. **Decode kernel**, one thread per column: `slot = atomicAdd(count, 1)` hands each passing candidate a
   unique slot (**stream compaction**). Reads are coalesced (`out[c * 8400 + i]`).
2. **CUB radix sort** by score. CUB's scratch memory is sized and allocated once, never per frame.
3. **NMS mask kernel**, 64x64 tiles: the 64 column boxes go into **shared memory** once; each thread
   builds a 64-bit "I suppress these" mask. Only the upper triangle (a box only suppresses lower scores).
4. **NMS reduce kernel**, one block: walk the sorted list, keep unsuppressed boxes, OR their masks into a
   shared bitset. Two `__syncthreads()` prevent a read/write race.

**Predict:** speed-up? Will CPU and GPU agree on every frame? (Hint: equal scores.)

### 6.1 GPU vs CPU post-processing

```python
!cd /kaggle/working/smartcity-cuda && ./build/step6_postprocess models/yolov8n.onnx models/yolov8n_fp16.engine data/video4.mp4 200
```

**Reference results (T4):** CPU 1.82 ms vs GPU 0.114 ms (**~16x**), from parallel work **and** not moving
2.7 MB across PCIe. Same boxes on 194/200 frames: the rest had **equal FP16 scores**; the CPU keeps the
lower column, the GPU keeps whichever thread won the `atomicAdd`. Both are valid, but **atomics make GPU
results non-deterministic**; the fix is a tie-breaker (sort by score, then column index).

**Exercise:** in `src/cuda/postprocess.cu`, find why `init_sort_kernel` sets unused keys to `-FLT_MAX`.

## Step 7: The full pipeline, calibration and live mode

Everything together, per frame: pinned upload → preprocess + light kernels → TensorRT → decode/sort/NMS →
tracker → stop-line rule → draw → output. CUDA events time every stage.

**Calibrating a camera** = 3 things in a YAML config: the stop line (2 points), an approach point (where
cars wait) and the light box. Read coordinates from `step4_grid.png`, or on a Mac run
`./build/calibrate --video your.mp4 --config configs/your.yaml` and click them.

### 7.1 Check the video4 config on a frame

```python
!cd /kaggle/working/smartcity-cuda && ./build/calibrate --check --config configs/video4.yaml --frame 60 --out video4_preview.png
from IPython.display import Image, display
display(Image("/kaggle/working/smartcity-cuda/video4_preview.png", width=900))
```

Line on the white stop line, dot in the near lanes, box on the right signal. UNKNOWN is normal here (the preview doesn't run the colour kernel).

### 7.2 Full run with annotated video, timings and snapshots

```python
!cd /kaggle/working/smartcity-cuda && ./build/traffic_violation --config configs/video4.yaml | tail -16
import glob
import pandas as pd
from IPython.display import Image, Video, Markdown, display
root = "/kaggle/working/smartcity-cuda/out/video4_violations"
display(Markdown(open(f"{root}/timings.md").read()))
display(pd.read_csv(f"{root}/violations.csv"))
display(Video("/kaggle/working/smartcity-cuda/out/video4_annotated.mp4", embed=True, width=900))
for p in sorted(glob.glob(f"{root}/*.jpg"))[:4]:
    print(p.split("/")[-1]); display(Image(p, width=800))
```

Expect `[VIOLATION] frame 328 ... track #12 (truck) crossed on RED` and the timing report.

### 7.3 Without writing the video

```python
!cd /kaggle/working/smartcity-cuda && ./build/traffic_violation --config configs/video4.yaml --no-output | tail -14
```

### 7.4 Why idle GPUs look slower: watch the clock

```bash
%%bash
cd /kaggle/working/smartcity-cuda
nvidia-smi --query-gpu=clocks.sm,power.draw --format=csv,noheader -lms 100 > clocks.log &
./build/traffic_violation --config configs/video4.yaml > /dev/null
./build/traffic_violation --config configs/video4.yaml --no-output > /dev/null
kill %1; sort clocks.log | uniq -c | sort -rn | head
```

**Reference results (T4):** with MP4 output 10.7 ms/frame (94 FPS, **CPU-bound**: the encoder costs
~7.5 ms); without it **3.16 ms (317 FPS)**, GPU total 1.9 ms. TensorRT measured 3.1 ms when the GPU idled
between slow frames and 1.5 ms when kept busy: an idle GPU lowers its clock. Benchmark with warm-up and a
busy GPU.

**Live mode** (`--realtime --loop --preview`): frames processed at camera speed, the video restarts like
a camera that never stops, and the latest annotated frame is written for the notebook to show.

### 7.5 Live viewer on video4

```python
import os, subprocess, time
from IPython.display import Image, Markdown, display

ROOT = "/kaggle/working/smartcity-cuda"

def run_live(extra_args, duration=60, config="configs/video4.yaml"):
    live, log = f"{ROOT}/out/live.jpg", f"{ROOT}/out/live.log"
    os.makedirs(f"{ROOT}/out", exist_ok=True)
    for f in (live, log):
        if os.path.exists(f):
            os.remove(f)
    cmd = [f"{ROOT}/build/traffic_violation", "--config", config, "--no-output",
           "--loop", "--duration", str(duration), "--preview", "out/live.jpg",
           "--preview-every", "3"] + extra_args
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=open(log, "w"), stderr=subprocess.STDOUT)
    img_view = display(Markdown("starting (loading the TensorRT engine)..."), display_id=True)
    txt_view = display(Markdown(""), display_id=True)
    try:
        while proc.poll() is None:
            if os.path.exists(live):
                with open(live, "rb") as f:
                    img_view.update(Image(data=f.read(), format="jpeg", width=900))
            lines = open(log).read().splitlines()
            events = [l for l in lines if l.startswith("[VIOLATION]")]
            status = [l for l in lines if l.startswith(("[frame", "[live]"))][-1:]
            txt_view.update(Markdown(f"**Violations so far: {len(events)}**  \n"
                                     + "  \n".join(events[-5:] + status)))
            time.sleep(0.2)
    except KeyboardInterrupt:
        print("stopping...")
        proc.terminate()
    finally:
        proc.wait()
    print("\n".join(open(log).read().splitlines()[-18:]))

run_live(["--realtime"], duration=60)
```

### 7.6 Find live public traffic cameras

```python
import json, random, urllib.request, subprocess, os
from IPython.display import Image, display
url = "https://raw.githubusercontent.com/AidanWelch/OpenTrafficCamMap/master/cameras/USA.json"
data = json.load(urllib.request.urlopen(url))
skip = ("I-", "I ", "HWY", "SR-", "SR ", "US-", "US ", "INTERSTATE", "RAMP", "MP ", "JCT",
        "FWY", "PKWY", "TURNPIKE", "ROUTE", "RT ", "RT-")
cams = [(s, d.get("description", ""), d["url"]) for s, cities in data.items() for c in cities.values()
        for d in c if d.get("format") == "M3U8"
        and ("@" in d.get("description", "") or " at " in d.get("description", "").lower())
        and not any(k in d.get("description", "").upper() for k in skip)]
random.seed(1)
pick = random.sample(cams, 8)
os.makedirs("/kaggle/working/cams", exist_ok=True)
for i, (s, desc, u) in enumerate(pick):
    out = f"/kaggle/working/cams/{i}.jpg"
    try:
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", u, "-frames:v", "1", out],
                       timeout=40, capture_output=True)
    except subprocess.TimeoutExpired:
        pass
    if os.path.exists(out):
        print(f"[{i}] LIVE  {s} | {desc}"); display(Image(out, width=480))
    else:
        print(f"[{i}] offline  {s} | {desc}")
```

### 7.7 Run live on a real camera (detection + tracking)

```python
CAM = 0   # <- number of a LIVE camera from the previous cell
print(pick[CAM][1])
run_live(["--video", pick[CAM][2]], duration=60, config="configs/live_detection.yaml")
```

To get violations on a live camera, calibrate it (stop line, approach point, light box) into its own config.

### 7.8 Preprocess benchmark

```python
!cd /kaggle/working/smartcity-cuda && ./build/bench_preprocess --video data/video4.mp4 --iters 300
```

## Step 8: Video input and output with GStreamer

The app no longer calls OpenCV to read or write video. `src/video/` has a small interface:

- `FrameSource::read(dst, stride, pts)`: copies the next decoded BGR frame into `dst` (in the app, a pinned buffer).
- `FrameSink::write(src, stride)`: hands an annotated frame to the encoder.

`GstFrameSource` builds `uridecodebin ! videoconvert ! video/x-raw,format=BGR ! appsink name=sink`.
Decoding runs in GStreamer's own threads; `read()` only pulls the next sample, maps it with
`gst_video_frame_map`, and copies it row by row using GStreamer's stride (which can be larger than
width × 3). `GstFrameSink` builds `appsrc ! videoconvert ! queue ! x264enc ! h264parse ! mp4mux ! filesink`.
Each frame is copied into a new `GstBuffer` with a timestamp (PTS); at the end `close()` sends
end-of-stream and waits for it, so `mp4mux` writes the index that makes the file playable.

### 8.1 Test the video layer alone (no GPU needed, also works on the Mac)

```python
!cd /kaggle/working/smartcity-cuda && ./build/video_io_bench --video data/video4.mp4 --backend gst --output out/io_gst.mp4
!cd /kaggle/working/smartcity-cuda && ./build/video_io_bench --video data/video4.mp4 --backend opencv --output out/io_cv.mp4
!cd /kaggle/working/smartcity-cuda && ./build/video_io_bench --video data/video4.mp4 --loops 2 --no-output
```

Predict before running: should both backends read the same number of frames? (Yes.) With `--loops 2`
you should see the frame count triple, with `rewinding` printed twice.

### 8.2 The full app with each backend

```python
import subprocess
R = "/kaggle/working/smartcity-cuda"
for b in ["opencv", "gst"]:
    subprocess.run([f"{R}/build/traffic_violation", "--config", "configs/video4.yaml",
                    "--backend", b, "--output", f"out/video4_{b}.mp4"], cwd=R, capture_output=True)
    print(f"===== --backend {b}")
    print(open(f"{R}/out/video4_violations/timings.md").read())
```

The GPU rows should match and both runs should report the same violation. The two new CPU rows show
where the backends differ. OpenCV writes MPEG-4 Part 2, GStreamer writes H.264 (more work, but the
browser can play it), so compare end-to-end FPS with that in mind.

### 8.3 Exercises

1. Write your own `--gst-source` for video4 using `filesrc ! qtdemux ! h264parse ! avdec_h264 ! ...`. Does the frame count change?
2. Use `--gst-sink "videoconvert ! jpegenc ! multifilesink location=out/f_%05d.jpg"` with `--max-frames 30`. What did you get?
3. Run `gst-inspect-1.0 nvh264dec`. If it exists, the next milestone is decoding on the GPU and changing the preprocess kernel to read NV12.

## What's next (milestone 2+)

- Profile with **Nsight Systems** (timeline of every kernel and copy) and **Nsight Compute** (one kernel in detail).
- Process several cameras at once (batching, several streams).
- GPU video decode in GStreamer (nvh264dec, NV12 preprocess kernel), ByteTrack, deterministic NMS tie-break, more violation types.
