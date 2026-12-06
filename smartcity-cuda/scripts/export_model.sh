#!/usr/bin/env bash
# One-time model export: YOLOv8n PyTorch weights -> ONNX (static 1x3x640x640).
# This is the only step that uses Python (the Ultralytics exporter). Everything
# that runs at inference time is C++ / CUDA / TensorRT.
#
# Usage: bash scripts/export_model.sh [output_dir]
set -euo pipefail
OUT_DIR="${1:-models}"
mkdir -p "$OUT_DIR"

pip install -q "ultralytics>=8.1" onnx onnxslim
cd "$OUT_DIR"
yolo export model=yolov8n.pt format=onnx imgsz=640 opset=17 simplify=True dynamic=False
ls -lh yolov8n.onnx
