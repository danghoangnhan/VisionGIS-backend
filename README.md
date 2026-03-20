# VisionGIS Backend

[![Docker Build](https://github.com/danghoangnhan/VisionGIS-backend/actions/workflows/docker.yml/badge.svg)](https://github.com/danghoangnhan/VisionGIS-backend/actions/workflows/docker.yml)

NVIDIA Triton Inference Server backend for the [VisionGIS](https://github.com/danghoangnhan/VisionGIS) QGIS plugin. Serves ONNX object detection and segmentation models for aerial/UAV/satellite imagery via gRPC/HTTP.

## Quick Start

```bash
# Set up a model (downloads + exports to ONNX + generates Triton config)
python scripts/setup_model.py yolov8n

# Start Triton server
docker compose up -d

# Verify
curl http://localhost:8000/v2/health/ready
```

Then connect from the VisionGIS QGIS plugin using **Remote (Triton Server)** mode with server URL `localhost:8001`.

## Documentation

Full documentation is available in the [Wiki](https://github.com/danghoangnhan/VisionGIS-backend/wiki):

- [Supported Models](https://github.com/danghoangnhan/VisionGIS-backend/wiki/Supported-Models) — YOLO, RT-DETR, SegFormer, and more
- [Quick Start](https://github.com/danghoangnhan/VisionGIS-backend/wiki/Quick-Start) — Detailed setup guide
- [Installation](https://github.com/danghoangnhan/VisionGIS-backend/wiki/Installation) — Dependencies by model source
- [Scripts](https://github.com/danghoangnhan/VisionGIS-backend/wiki/Scripts) — CLI tools and automation
- [Configuration](https://github.com/danghoangnhan/VisionGIS-backend/wiki/Configuration) — Ports, env vars, GPU setup
- [Testing](https://github.com/danghoangnhan/VisionGIS-backend/wiki/Testing) — Running the test suite

## License

Apache License 2.0
