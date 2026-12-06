#!/usr/bin/env bash
# Installs the C++ build dependencies on a Kaggle GPU notebook (Ubuntu, root):
#   - OpenCV C++ dev package (drawing, snapshots, config; fallback video I/O)
#   - GStreamer 1.x dev packages + plugins (video decode / encode, x264enc)
#   - TensorRT 10 C++ headers + libraries (nvinfer, nvonnxparser) for CUDA 12
# Safe to run more than once.
set -euo pipefail

SUDO=""
if [ "$(id -u)" -ne 0 ]; then SUDO="sudo"; fi
export DEBIAN_FRONTEND=noninteractive

echo "== GPU / CUDA =="
nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv,noheader || true
if ! command -v nvcc >/dev/null 2>&1; then
  if [ -x /usr/local/cuda/bin/nvcc ]; then export PATH=/usr/local/cuda/bin:$PATH; fi
fi
nvcc --version | tail -n 2

# Highest CUDA version the installed driver supports, e.g. "12.8".
DRIVER_CUDA=$(nvidia-smi | grep -oP 'CUDA Version:\s*\K[0-9]+\.[0-9]+' || echo "12.0")
echo "Driver supports CUDA up to ${DRIVER_CUDA}"

echo "== OpenCV + GStreamer + build tools =="
$SUDO apt-get update -qq
$SUDO apt-get install -y -qq --no-install-recommends libopencv-dev cmake ffmpeg pkg-config \
  libgstreamer1.0-dev libgstreamer-plugins-base1.0-dev libgstreamer-plugins-bad1.0-dev gstreamer1.0-tools \
  gstreamer1.0-plugins-base gstreamer1.0-plugins-good gstreamer1.0-plugins-bad \
  gstreamer1.0-plugins-ugly gstreamer1.0-libav >/dev/null
echo "OpenCV $(pkg-config --modversion opencv4)"
echo "GStreamer $(pkg-config --modversion gstreamer-1.0), x264enc: $(gst-inspect-1.0 x264enc >/dev/null 2>&1 && echo yes || echo NO)"

echo "== TensorRT =="
if [ -f /usr/include/x86_64-linux-gnu/NvInfer.h ] && ldconfig -p | grep -q libnvonnxparser; then
  echo "TensorRT already installed"
else
  # NVIDIA CUDA apt repository (contains TensorRT packages).
  if ! grep -rqs "developer.download.nvidia.com/compute/cuda/repos" /etc/apt/sources.list.d/; then
    . /etc/os-release
    UBU="ubuntu${VERSION_ID//./}"
    wget -q "https://developer.download.nvidia.com/compute/cuda/repos/${UBU}/x86_64/cuda-keyring_1.1-1_all.deb" -O /tmp/cuda-keyring.deb
    $SUDO dpkg -i /tmp/cuda-keyring.deb >/dev/null
    $SUDO apt-get update -qq
  fi

  # The TensorRT build must match the installed CUDA toolkit's MAJOR version
  # (CUDA 12 toolkit -> +cuda12.x packages, CUDA 13 toolkit -> +cuda13.x) and
  # must not be newer than what the driver supports. Prefer TensorRT 10.x.
  TOOLKIT_CUDA=$(nvcc --version | grep -oP 'release \K[0-9]+\.[0-9]+')
  TOOLKIT_MAJOR="${TOOLKIT_CUDA%%.*}"
  echo "CUDA toolkit ${TOOLKIT_CUDA} -> looking for TensorRT built for CUDA ${TOOLKIT_MAJOR}.x <= ${DRIVER_CUDA}"
  pick_version() {  # $1 = regex for the TensorRT major version
    local best=""
    while read -r v; do
      cuda_tag="${v##*+cuda}"
      if awk -v a="$cuda_tag" -v b="$DRIVER_CUDA" 'BEGIN{ exit !(a+0 <= b+0) }'; then best="$v"; fi
    done < <(apt-cache madison libnvinfer-dev | awk '{print $3}' \
             | grep -E "^$1\..*\+cuda${TOOLKIT_MAJOR}\.[0-9]+$" | sort -V)
    echo "$best"
  }
  TRT_VER=$(pick_version 10)
  [ -z "$TRT_VER" ] && TRT_VER=$(pick_version '[0-9]+')

  if [ -z "$TRT_VER" ]; then
    echo "ERROR: no TensorRT package for CUDA ${TOOLKIT_MAJOR}.x <= ${DRIVER_CUDA}. Available:" >&2
    apt-cache madison libnvinfer-dev | head -n 20 >&2
    exit 1
  fi
  TRT_MAJOR="${TRT_VER%%.*}"
  echo "Installing TensorRT ${TRT_VER}"
  if ! $SUDO apt-get install -y -qq --no-install-recommends \
      "libnvinfer${TRT_MAJOR}=${TRT_VER}" "libnvinfer-dev=${TRT_VER}" "libnvinfer-headers-dev=${TRT_VER}" \
      "libnvinfer-plugin${TRT_MAJOR}=${TRT_VER}" "libnvinfer-plugin-dev=${TRT_VER}" \
      "libnvinfer-headers-plugin-dev=${TRT_VER}" \
      "libnvonnxparsers${TRT_MAJOR}=${TRT_VER}" "libnvonnxparsers-dev=${TRT_VER}" >/tmp/trt_install.log 2>&1; then
    echo "ERROR: TensorRT install failed. Details:" >&2
    tail -n 25 /tmp/trt_install.log >&2
    exit 1
  fi
fi
grep -E "define (TRT|NV_TENSORRT)_(MAJOR|MINOR|PATCH)" /usr/include/x86_64-linux-gnu/NvInferVersion.h | head -n 6 || true
echo "== setup done =="
