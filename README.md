# VisionGIS Backend

NVIDIA Triton Inference Server backend for the [VisionGIS](https://github.com/danghoangnhan/VisionGIS) QGIS plugin. Serves ONNX object detection and segmentation models for aerial/UAV/satellite imagery via gRPC/HTTP.

## Supported Models

### Ultralytics
| Model | Sizes | Tasks |
|-------|-------|-------|
| YOLOv8 | n/s/m/l/x | detect, segment, obb |
| YOLOv9 | t/s/m/c/e | detect |
| YOLOv10 | n/s/m/l/x | detect |
| YOLOv11 | n/s/m/l/x | detect, segment, obb |
| RT-DETR | l/x | detect |
| YOLO-NAS | s/m/l | detect |
| SAM/FastSAM | b/l/h, s | segment |

### Roboflow
| Model | Sizes | Tasks |
|-------|-------|-------|
| RF-DETR | N/S/M/L/XL/2XL | detect |

### HuggingFace
| Model | Task |
|-------|------|
| facebook/detr-resnet-50 | detect |
| facebook/detr-resnet-101 | detect |
| nvidia/segformer-b0-finetuned-ade-512-512 | segment |
| facebook/mask2former-swin-base-coco-instance | segment |
| Yifeng-Liu/rt-detr-finetuned-for-satellite-image-roofs-detection | detect |

### giswqs Remote Sensing Models
| Model | Task |
|-------|------|
| giswqs/chesapeake-landcover-unet-resnet34 | segmentation |
| giswqs/nwpu-vhr10-fasterrcnn | detection |
| giswqs/nwpu-vhr10-maskrcnn | detection+seg |
| giswqs/eurosat-resnet50 | classification |
| giswqs/s2-water-unetplusplus-efficientnet-b4 | segmentation |
| giswqs/whu-building-unetplusplus-efficientnet-b4 | segmentation |
| giswqs/segformer-b0-scene-parse-150 | segmentation |
| giswqs/detr-resnet-50_finetuned_cppe5 | detection |

## Quick Start

### 1. Set up a model (one command)

```bash
# List all available models
python scripts/setup_model.py --list

# Set up a single model (downloads + exports to ONNX + generates Triton config)
python scripts/setup_model.py yolov8n
python scripts/setup_model.py yolo11n-seg
python scripts/setup_model.py giswqs/whu-building-unetplusplus-efficientnet-b4

# Set up all models from a source
python scripts/setup_model.py --all-ultralytics
python scripts/setup_model.py --all-giswqs
python scripts/setup_model.py --all-roboflow
```

### 2. Start Triton server

```bash
docker compose up -d
```

### 3. Verify

```bash
curl http://localhost:8000/v2/health/ready
curl http://localhost:8000/v2/repository/index
```

### 4. Connect from VisionGIS plugin

In QGIS, select **Remote (Triton Server)** mode:
- **Server URL:** `localhost:8001`
- Select your model from the dropdown

## Scripts

| Script | Purpose |
|--------|---------|
| `setup_model.py` | One-command: download + export + configure |
| `download_model.py` | Download models (Ultralytics, HuggingFace Hub) |
| `export_ultralytics.py` | Export YOLO/RT-DETR models to ONNX |
| `export_huggingface.py` | Export HF/giswqs models to ONNX |
| `export_roboflow.py` | Export RF-DETR models to ONNX |

## Installation

```bash
# For Ultralytics models
pip install ultralytics onnx

# For HuggingFace models
pip install huggingface_hub "optimum[onnxruntime]" torch torchvision segmentation-models-pytorch

# For Roboflow models
pip install rf-detr

# For testing
pip install tritonclient[grpc] numpy pytest
```

## Ports

| Port | Protocol | Purpose |
|------|----------|---------|
| 8000 | HTTP | REST API |
| 8001 | gRPC | Inference (used by VisionGIS plugin) |
| 8002 | HTTP | Prometheus metrics |

## Testing

```bash
# Requires running Triton server with loaded models
pytest tests/ -v
```

## GPU Support

Requirements:
- NVIDIA GPU with CUDA support
- [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)

For CPU-only, remove `deploy.resources.reservations` from `docker-compose.yml`.

## License

Apache License 2.0
