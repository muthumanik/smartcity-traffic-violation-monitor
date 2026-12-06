#!/usr/bin/env bash
# Run once at the start of every Kaggle session:
#   code (from the dataset) -> packages (cache or full install) -> model + videos -> build
#
#   bash <dataset project folder>/scripts/kaggle_session.sh <dataset project folder>
#
# Keeps what persistence saved in /kaggle/working/smartcity-cuda: build/ (only
# changed files recompile), models/ (ONNX + TensorRT engine), data/ (videos), out/.
set -euo pipefail
SRC=${1:?usage: kaggle_session.sh <dataset project folder>}
W=${SC_WORK:-/kaggle/working}  # override only for testing
P=$W/smartcity-cuda
export PATH=/usr/local/cuda/bin:$PATH
T0=$SECONDS

echo "== 1/5 code: $SRC (version $(cat "$SRC/VERSION" 2>/dev/null || echo '?'))"
mkdir -p "$P/data" "$P/models"
for d in CMakeLists.txt README.md LICENSE VERSION src examples tools scripts docs configs tests bench notebooks; do
  [ -e "$SRC/$d" ] || continue
  rm -rf "${P:?}/$d"
  cp -rL "$SRC/$d" "$P/"
done
cp -nL "$SRC"/data/* "$P/data/" 2>/dev/null || true
cp -nL "$SRC"/models/* "$P/models/" 2>/dev/null || true
chmod -R u+w "$P"
cd "$P"

echo "== 2/5 packages"
have_all() {
  pkg-config --exists opencv4 gstreamer-1.0 gstreamer-app-1.0 gstreamer-cuda-1.0 2>/dev/null &&
    [ -f /usr/include/x86_64-linux-gnu/NvInfer.h ]
}
if have_all; then
  echo "   already installed in this session"
elif [ -f "$W/deps_cache.tar.zst" ] && [ -f "$W/zstd" ]; then
  chmod +x "$W/zstd"
  t=$SECONDS
  "$W/zstd" -d -T0 -c "$W/deps_cache.tar.zst" | tar -xf - -C /
  ldconfig
  echo "   restored the package cache in $((SECONDS - t)) s"
else
  echo "   no package cache: full install (about 15 min). Afterwards run: bash scripts/save_cache.sh"
  bash scripts/setup_kaggle.sh > /tmp/setup.log 2>&1 || { tail -30 /tmp/setup.log; exit 1; }
fi
if ! pkg-config --exists gstreamer-cuda-1.0; then
  echo "   installing the GStreamer CUDA library (for --backend gst-cuda)"
  (apt-get update -qq && apt-get install -y -qq --no-install-recommends libgstreamer-plugins-bad1.0-dev) \
    > /tmp/gstcuda.log 2>&1 || echo "   WARNING: could not install it: --backend gst-cuda will be unavailable"
fi
echo "   OpenCV $(pkg-config --modversion opencv4), GStreamer $(pkg-config --modversion gstreamer-1.0)," \
     "GStreamer CUDA $(pkg-config --modversion gstreamer-cuda-1.0 2>/dev/null || echo none)," \
     "x264enc: $(gst-inspect-1.0 x264enc > /dev/null 2>&1 && echo yes || echo NO)," \
     "nvh264dec: $(gst-inspect-1.0 nvh264dec > /dev/null 2>&1 && echo yes || echo NO)"

echo "== 3/5 model"
if [ -f models/yolov8n.onnx ]; then echo "   models/yolov8n.onnx present"
else bash scripts/export_model.sh models > /tmp/export.log 2>&1 || { tail -20 /tmp/export.log; exit 1; }; fi
ls models/*.engine > /dev/null 2>&1 && echo "   TensorRT engine present (no 4-min build)" \
  || echo "   no TensorRT engine yet: the first run builds it (about 4 min)"

echo "== 4/5 videos"
if [ -f data/video4.mp4 ]; then echo "   data/video4.mp4 present"
else bash scripts/get_videos.sh > /tmp/videos.log 2>&1 || { tail -20 /tmp/videos.log; exit 1; }; fi

echo "== 5/5 build"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
      -DOpenCV_DIR=/usr/lib/x86_64-linux-gnu/cmake/opencv4 > /tmp/cmake.log 2>&1 || { tail -30 /tmp/cmake.log; exit 1; }
if ! cmake --build build -j4 > /tmp/build.log 2>&1; then
  grep -E "error|Error" /tmp/build.log | head -30
  exit 1
fi
for t in traffic_violation step8_nvdec_zero_copy video_io_bench bench_preprocess; do
  [ -x "build/$t" ] && echo "   built $t" || echo "   NOT built: $t"
done
./build/traffic_violation --config configs/video4.yaml --backend gst-cuda --max-frames 1 --no-output \
  > /dev/null 2>&1 && echo "   --backend gst-cuda: available" || echo "   --backend gst-cuda: not available"

echo "READY ($((SECONDS - T0)) s). GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
