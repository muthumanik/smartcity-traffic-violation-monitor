# Models

Model files are not committed (size + licence). Create them with:

```bash
bash scripts/export_model.sh models   # -> models/yolov8n.onnx
```

The first run of `traffic_violation` builds `models/yolov8n_fp16.engine` from the
ONNX file. Engines only work on the same GPU model + TensorRT version that built them,
so they are rebuilt automatically when the cached one fails to load.
