#!/usr/bin/env bash
# Profiling for the README / interviews.
#
#   1. Nsight Systems (nsys): timeline of the whole pipeline, OpenCV and GStreamer
#      backends. NVTX ranges in main.cpp name the CPU steps (get next frame,
#      wait for GPU, track + rules, draw, hand frame to encoder).
#        out/prof/timeline_<backend>.nsys-rep   -> open in the Nsight Systems GUI
#        out/prof/nsys_stats_<backend>.txt      -> text summary (NVTX, kernels, CUDA API, memcpy)
#   2. Nsight Compute (ncu): one launch of each of our kernels, full metric set.
#        out/prof/ncu_<kernel>.ncu-rep          -> open in the Nsight Compute GUI
#        out/prof/ncu_summary.csv               -> time, SM %, DRAM %, occupancy per kernel
#
#   bash scripts/profile.sh [config] [frames]
set -uo pipefail
CONFIG=${1:-configs/video4.yaml}
FRAMES=${2:-300}
OUT=out/prof
BIN=./build/traffic_violation
mkdir -p "$OUT"
[ -x "$BIN" ] || { echo "build first: $BIN not found"; exit 1; }

find_tool() {  # find_tool nsys|ncu
  command -v "$1" 2>/dev/null && return
  for p in /usr/local/cuda/bin/$1 /opt/nvidia/nsight-systems/*/bin/$1 /opt/nvidia/nsight-compute/*/$1 \
           /usr/local/cuda/nsight-systems*/bin/$1 /usr/local/cuda/nsight-compute*/$1; do
    [ -x "$p" ] && { echo "$p"; return; }
  done
}
NSYS=$(find_tool nsys)
NCU=$(find_tool ncu)
echo "nsys: ${NSYS:-NOT FOUND}"
echo "ncu : ${NCU:-NOT FOUND}"

# ------------------------------------------------------------------ Nsight Systems
if [ -n "$NSYS" ]; then
  BACKENDS="opencv gst"
  "$BIN" --config "$CONFIG" --backend gst-cuda --no-output --max-frames 1 > /dev/null 2>&1 && BACKENDS="opencv gst gst-cuda"
  for b in $BACKENDS; do
    echo "== nsys: backend $b, $FRAMES frames"
    "$NSYS" profile -t cuda,nvtx,osrt -s none --cpuctxsw=none -f true -o "$OUT/timeline_$b" \
      "$BIN" --config "$CONFIG" --backend "$b" --output "$OUT/prof_$b.mp4" --max-frames "$FRAMES" \
      > "$OUT/nsys_run_$b.log" 2>&1 || { echo "nsys failed, see $OUT/nsys_run_$b.log"; tail -5 "$OUT/nsys_run_$b.log"; continue; }
    "$NSYS" stats -f column --force-export=true \
      -r nvtx_sum -r cuda_gpu_kern_sum -r cuda_api_sum -r cuda_gpu_mem_time_sum \
      "$OUT/timeline_$b.nsys-rep" > "$OUT/nsys_stats_$b.txt" 2>&1
    echo "   -> $OUT/timeline_$b.nsys-rep, $OUT/nsys_stats_$b.txt"
  done
else
  echo "Nsight Systems not installed: see docs/PROFILING.md"
fi

# ------------------------------------------------------------------ Nsight Compute
if [ -n "$NCU" ]; then
  KERNELS="letterbox_bgr_to_rgb_chw_kernel classify_light_kernel decode_yolov8_kernel nms_mask_kernel nms_reduce_kernel"
  METRICS="gpu__time_duration.sum,sm__throughput.avg.pct_of_peak_sustained_elapsed,dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active,launch__registers_per_thread,launch__grid_size,launch__block_size"
  echo "kernel,$METRICS" > "$OUT/ncu_summary.csv"
  for k in $KERNELS; do
    echo "== ncu: $k (launch 21, after warm-up)"
    if ! "$NCU" --set full -f -o "$OUT/ncu_$k" -k "regex:^$k" -s 20 -c 1 \
         "$BIN" --config "$CONFIG" --no-output --max-frames 40 > "$OUT/ncu_run_$k.log" 2>&1; then
      if grep -q "ERR_NVGPUCTRPERM" "$OUT/ncu_run_$k.log"; then
        echo "   ncu is not allowed to read GPU performance counters here (ERR_NVGPUCTRPERM)."
        echo "   This is a host/driver setting; see docs/PROFILING.md. Skipping ncu."
        break
      fi
      echo "   ncu failed:"; tail -5 "$OUT/ncu_run_$k.log"; continue
    fi
    row=$("$NCU" -i "$OUT/ncu_$k.ncu-rep" --page raw --csv --metrics "$METRICS" 2>/dev/null | tail -1)
    echo "$k,$row" >> "$OUT/ncu_summary.csv"
    "$NCU" -i "$OUT/ncu_$k.ncu-rep" --page details > "$OUT/ncu_$k.txt" 2>&1
    echo "   -> $OUT/ncu_$k.ncu-rep, $OUT/ncu_$k.txt"
  done
else
  echo "Nsight Compute not installed: see docs/PROFILING.md"
fi
echo "done: ls $OUT"
