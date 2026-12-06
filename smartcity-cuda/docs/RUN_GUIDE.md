# Run guide (Kaggle, Tesla T4)

Real-time red-light violation detection with GStreamer, CUDA and TensorRT.
Every session: **Cell 1 → Cell 2**, then whatever you want to run.

## One-time setup

1. **Dataset:** Kaggle → Create → New Dataset → upload `smartcity-cuda.tar.gz` → name it `smartcity-cuda`.
   For a new release: open the dataset → **New Version** → upload the new file.
2. **Notebook:** File → Import Notebook → `notebooks/run_project.ipynb` (inside the tarball), or copy the cells below.
3. **Notebook settings** (right panel):
   - Accelerator: **GPU T4 x2**
   - Internet: **On**
   - Persistence: **Files only** (keeps the build, model, engine, videos and package cache between sessions)
   - Input: **+ Add Input → Your Datasets → smartcity-cuda**, latest version

## Every session

### Cell 1: make the dataset visible (Python, one line of notebook glue)

```python
import kagglehub; print(kagglehub.dataset_download("muthumani1210/smartcity-cuda"))
```

Replace `muthumani1210` with your Kaggle user name if different.

### Cell 2: set up and build

```bash
%%bash
S=$(for f in $(find -L /kaggle/input -path "*smartcity-cuda/VERSION" 2>/dev/null); do echo "$(cat "$f") $(dirname "$f")"; done | sort -V | tail -1 | cut -d' ' -f2-)
if [ -z "$S" ]; then
  T=$(find -L /kaggle/input -name "smartcity-cuda*.tar.gz" 2>/dev/null | head -1)
  [ -n "$T" ] || { echo "Project not found: run Cell 1 and check Input"; exit 1; }
  rm -rf /tmp/sc_src && mkdir -p /tmp/sc_src && tar -xzf "$T" -C /tmp/sc_src && S=/tmp/sc_src/smartcity-cuda
fi
bash "$S/scripts/kaggle_session.sh" "$S"
```

It picks the newest project version among your inputs, copies the code to
`/kaggle/working/smartcity-cuda`, restores the package cache (about 1 min) or does the
full install (about 15 min, first time only), and builds. Expected end:

```
   built traffic_violation
   built step8_nvdec_zero_copy
   ...
   --backend gst-cuda: available
READY (... s). GPU: Tesla T4
```

### Cell 3: save the package cache (only after a full install)

Run this when Cell 2 said `no package cache: full install`. Then the next session is fast.

```bash
%%bash
cd /kaggle/working/smartcity-cuda && bash scripts/save_cache.sh
```

## Run

### Cell 4: detect violations, zero-copy GPU input, save the annotated video

```bash
%%bash
cd /kaggle/working/smartcity-cuda
./build/traffic_violation --config configs/video4.yaml --backend gst-cuda --output out/video4_gstcuda.mp4 \
  2>&1 | grep -vE "^\[frame"
```

Expect `[VIOLATION] frame 328 ... track #12 (truck) crossed on RED`, then the timing
report with the per-frame breakdown and the bottleneck. The first run in a fresh setup builds
the TensorRT engine (about 4 min).

Add `--cuda-graph` to replay preprocess + TensorRT + NMS as one CUDA graph per frame
(removes TensorRT's per-kernel CPU launch cost; the log prints `[graph] recorded ...`).

Video backends (`--backend`):

| Backend | Decode | Frame to GPU | Output encode |
|---|---|---|---|
| `opencv` | FFmpeg on CPU, main thread | memcpy + upload | MPEG-4 Part 2, main thread |
| `gst` | NVDEC, copied back to CPU, converted on CPU | memcpy + upload | x264 in GStreamer threads |
| `gst-cuda` | NVDEC, stays in GPU memory (NV12) | CUDA kernel, no upload | x264 in GStreamer threads (frame copied back only to draw) |

### Cell 5: benchmark all backends (about 6 min)

```bash
%%bash
cd /kaggle/working/smartcity-cuda && bash scripts/bench_video_io.sh configs/video4.yaml 2
```

12 runs: 3 backends × (MP4 output, no output) × 2 repeats in alternating order, with the GPU
clock sampled during each run. Table saved to `out/bench/summary.md`, full reports in `out/bench/`.

### Cell 6: Nsight profiling

```bash
%%bash
cd /kaggle/working/smartcity-cuda && bash scripts/install_profilers.sh && bash scripts/profile.sh configs/video4.yaml 300
```

Writes `out/prof/` (see `docs/PROFILING.md`). Download the `.nsys-rep` / `.ncu-rep` files from
the Output panel and open them in Nsight Systems / Nsight Compute on your computer.
If Nsight Compute reports `ERR_NVGPUCTRPERM`, Kaggle does not allow GPU counters; the
Nsight Systems timeline still works.

### Cell 7 (optional): zero-copy check with a GPU-vs-CPU pixel comparison

```bash
%%bash
cd /kaggle/working/smartcity-cuda && ./build/step8_nvdec_zero_copy --video data/video4.mp4 --compare --save 2
```

### Cell 8 (optional): watch the result (Python, notebook display only)

```python
from IPython.display import Video; Video("/kaggle/working/smartcity-cuda/out/video4_gstcuda.mp4", embed=True, width=900)
```

### Cell 9 (optional): live mode at camera speed, printed as it happens

```bash
%%bash
cd /kaggle/working/smartcity-cuda
./build/traffic_violation --config configs/video4.yaml --backend gst-cuda --realtime --loop --duration 60 --no-output \
  | grep -E "VIOLATION|\[video\]|\[live\]|FPS|Bottleneck"
```

## Before you stop

- After a full install: run Cell 3.
- Stop the session normally (power icon) so Kaggle saves `/kaggle/working`.

## Troubleshooting

| Problem | Fix |
|---|---|
| `Project not found` | Run Cell 1; check that the dataset is under Input; after uploading, select the newest version. |
| Cell 2 shows an old version number | Input → ⋮ → select the newest version, run Cell 1 again. |
| `no package cache` every session | Persistence was off when the last session stopped, or Cell 3 was not run. |
| `--backend gst-cuda: not available` | Look at the `GStreamer CUDA` and `nvh264dec` values printed by Cell 2 and paste them. |
| Any `[gst ...] ERROR` | Paste it; meanwhile use `--backend gst` or `--backend opencv`. |
| Build errors | Cell 2 prints the first error lines; full log in `/tmp/build.log`. |
