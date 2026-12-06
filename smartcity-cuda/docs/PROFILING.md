# Profiling with Nsight Systems and Nsight Compute

`scripts/profile.sh` produces everything:

| Output | Tool | What it shows |
|---|---|---|
| `out/prof/timeline_opencv.nsys-rep`, `timeline_gst.nsys-rep` | Nsight Systems | Timeline of CPU threads, CUDA API calls, kernels, copies and the NVTX ranges below |
| `out/prof/nsys_stats_<backend>.txt` | `nsys stats` | Time per NVTX range, per kernel, per CUDA API call, per memcpy |
| `out/prof/ncu_<kernel>.ncu-rep` | Nsight Compute | One launch of each hand-written kernel with the full metric set |
| `out/prof/ncu_summary.csv` | `ncu --page raw` | Duration, SM throughput %, DRAM throughput %, achieved occupancy, registers, grid/block |

NVTX ranges in `src/app/main.cpp` (one `frame` range per loop iteration contains):

| Range | Meaning |
|---|---|
| `queue GPU work` | `cudaMemcpy2DAsync`, kernel launches, `enqueueV3` (CPU side only) |
| `get next frame` | Waiting for the next decoded frame (overlaps the GPU work) |
| `wait for GPU` | `cudaStreamSynchronize`: GPU time not hidden behind the decode |
| `track + rules` | Box download result, light state, IoU tracker, stop-line rule |
| `draw` | Boxes, stop line, HUD on the CPU frame |
| `hand frame to encoder` | `FrameSink::write` |

## Installing the tools on Kaggle

The CUDA toolkit on Kaggle may not include the profilers. They come from NVIDIA's apt
repository, which `scripts/setup_kaggle.sh` already adds. Match the CUDA major/minor version
of `nvcc` (example for CUDA 13.0):

```bash
%%bash
V=$(nvcc --version | grep -oP 'release \K[0-9]+\.[0-9]+' | tr . -)
apt-get install -y -qq --no-install-recommends cuda-nsight-systems-$V cuda-nsight-compute-$V > /dev/null
ls /usr/local/cuda/bin | grep -E "^(nsys|ncu)$" ; ls -d /opt/nvidia/nsight-* 2>/dev/null
```

These package names are NVIDIA's usual naming and have not been checked on Kaggle yet.

## Known limitation: performance counters in containers

Nsight Compute reads GPU hardware counters. Inside a container the driver may refuse with
`ERR_NVGPUCTRPERM`. That is a host setting (`NVreg_RestrictProfilingToAdminUsers`, or the
container's capabilities) that a Kaggle notebook cannot change. If that happens:

- Nsight Systems still works (it does not need those counters), so the timeline is available.
- Run Nsight Compute on a machine you control (any NVIDIA GPU with a recent driver), or
  use the register / shared-memory numbers from `ptxas -v` plus the CUDA-event timings already
  in the timing report.

## Results on Kaggle (T4, 300 frames)

- Nsight Systems: works (`cuda-nsight-systems-13-0`, nsys 2025.3.2). Nsight Compute: blocked
  (`ERR_NVGPUCTRPERM`).
- NVTX, median CPU time per frame (tracing adds overhead; compare columns only):

  | Range | opencv | gst-cuda |
  |---|---|---|
  | queue GPU work | 1.67 ms | 2.49 ms |
  | of which `TensorRT:ExecutionContext::enqueueV3` | 1.51 ms | 2.27 ms |
  | hand frame to encoder | 6.25 ms | 2.49 ms |
  | get next frame | 1.05 ms | 0.05 ms |
  | draw | 0.68 ms | 0.99 ms |

- Memory operations, gst-cuda, 300 frames: host-to-device **2** (start-up only), device-to-host
  1,202 (boxes, counts, and the frame for drawing: max 222 µs), device-to-device 624
  (~6.6 µs each; likely NVDEC's surface copied into GStreamer's buffer pool, to be confirmed
  in the timeline).
- GPU kernels: TensorRT dominates (`generatedNativePointwise` 46 launches per frame,
  reformat copies ~27 per frame). The same TensorRT kernels run ~35 % faster in the gst-cuda run
  (higher GPU clock). Our kernels are not in the top list (< 0.2 ms per frame in total).

## Reading the results (what to look for)

- **Timeline:** in the GStreamer run, `get next frame` should be short and the decode should
  happen on GStreamer's threads; in the OpenCV run, decoding happens inside `get next frame`
  on the main thread. `hand frame to encoder` shows the biggest difference.
- **Kernels:** the preprocess kernel is memory-bound (high DRAM %, low SM %). The NMS kernels
  are tiny (latency-bound: few blocks). TensorRT dominates GPU time.
