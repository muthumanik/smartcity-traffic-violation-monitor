#!/usr/bin/env bash
# Benchmark: OpenCV vs GStreamer vs GStreamer zero-copy (gst-cuda) video I/O,
# with and without MP4 output.
# Runs every combination REPEATS times in alternating order, samples the GPU
# clock during each run, and writes one summary table:
#   out/bench/summary.md        (all numbers, one row per run)
#   out/bench/<run>.md          (full timing report of each run)
#
#   bash scripts/bench_video_io.sh [config] [repeats]
set -uo pipefail
CONFIG=${1:-configs/video4.yaml}
REPEATS=${2:-2}
BIN=./build/traffic_violation
OUT=out/bench
mkdir -p "$OUT"
[ -x "$BIN" ] || { echo "build first: $BIN not found"; exit 1; }

# One value from a timing report row:  value "<row label>" file
value() { grep -F "$1" "$2" | head -1 | awk -F'|' '{gsub(/[ *]/,"",$3); print $3}'; }

SUMMARY=$OUT/summary.md
{
  echo "## Video I/O benchmark ($(nvidia-smi --query-gpu=name --format=csv,noheader | head -1), $CONFIG)"
  echo
  echo "| Run | Backend | Output | End-to-end FPS | Wall ms | Queue GPU work | Get frame | Frame into GPU | Frame back to CPU | Wait GPU | Logic | Draw | Encoder hand-off | TensorRT ms (graph: whole graph) | GPU total ms | Avg SM clock MHz | Violations | Bottleneck |"
  echo "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"
} > "$SUMMARY"

# Variants: backend[:graph]  (":graph" adds --cuda-graph). Override with VARIANTS="..."
if [ -z "${VARIANTS:-}" ]; then
  VARIANTS="opencv gst"
  if "$BIN" --config "$CONFIG" --backend gst-cuda --no-output --max-frames 1 > /dev/null 2>&1; then
    VARIANTS="opencv gst gst-cuda gst-cuda:graph"
  else
    echo "(gst-cuda backend not available in this build: skipped)"
  fi
fi
BACKENDS=$VARIANTS
NB=$(echo $BACKENDS | wc -w)
run=0
for rep in $(seq 1 "$REPEATS"); do
  for variant in $BACKENDS; do
    backend=${variant%%:*}
    for output in mp4 none; do
      run=$((run + 1))
      name="r${rep}_${variant/:/_}_${output}"
      args=(--config "$CONFIG" --backend "$backend")
      [ "$variant" != "${variant%:graph}" ] && args+=(--cuda-graph)
      if [ "$output" = mp4 ]; then args+=(--output "$OUT/$name.mp4"); else args+=(--no-output); fi

      # Sample the SM clock every 100 ms while the program runs.
      nvidia-smi --query-gpu=clocks.sm --format=csv,noheader,nounits -i 0 -lms 100 > "$OUT/$name.clock" &
      SMI=$!
      "$BIN" "${args[@]}" > "$OUT/$name.log" 2>&1
      kill $SMI 2>/dev/null; wait $SMI 2>/dev/null

      report=$(grep -m1 "violations_dir" "$CONFIG" | awk '{print $2}' | tr -d '"')/timings.md
      cp "$report" "$OUT/$name.md"
      r=$OUT/$name.md
      fps=$(grep -oP 'End-to-end FPS: \*\*\K[0-9.]+' "$r")
      clock=$(awk '$1+0>0 {s+=$1; n++} END {if (n) printf "%.0f", s/n}' "$OUT/$name.clock")
      viol=$(grep -oP 'Red-light violations: \K[0-9]+' "$r")
      bott=$(grep -oP 'Bottleneck: \*\*\K[^*]+' "$r")
      echo "| $run | $variant | $output | $fps | $(value 'Wall time' "$r") | $(value 'Queue GPU work' "$r") | $(value 'Get next decoded frame' "$r") | $(value 'Frame into d_frame' "$r") | $(value 'Frame back to CPU' "$r") | $(value 'Wait for GPU' "$r") | $(value 'Tracker + light' "$r") | $(value 'Draw boxes' "$r") | $(value 'Hand frame to encoder' "$r") | $(value 'TensorRT inference' "$r")$(value 'one CUDA graph' "$r") | $(value 'GPU total' "$r") | $clock | $viol | $bott |" >> "$SUMMARY"
      echo "run $run/$((REPEATS * NB * 2)): $variant, output $output -> $fps FPS (bottleneck: $bott)"
    done
  done
done
echo
cat "$SUMMARY"
