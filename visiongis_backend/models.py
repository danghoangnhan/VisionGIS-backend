"""Model and ModelRegistry classes for the VisionGIS backend."""

from typing import Literal

from pydantic import BaseModel, ConfigDict


class Model(BaseModel):
    """Represents a downloadable/exportable ML model."""

    model_config = ConfigDict(frozen=True)

    name: str
    source: Literal["ultralytics", "huggingface", "roboflow"]
    task: Literal["detect", "segment", "obb", "classify"]
    arch: str  # 'yolov8', 'detr', 'unet', 'rf-detr', etc.
    export_method: Literal["native", "optimum", "torch"] = "native"
    resolution: int = 0  # Input resolution (used by RF-DETR, 0 = default)

    @property
    def repo_name(self) -> str:
        """Triton model repository directory name."""
        return self.name.replace("/", "--").replace("_", "-")


class ModelRegistry:
    """Central registry of all supported models.

    Provides query, filter, and iteration over registered models.
    """

    def __init__(self):
        self._models = {}

    def register(self, model):
        """Register a model.

        :param model: Model instance to register.
        """
        self._models[model.name] = model

    def register_many(self, models):
        """Register multiple models.

        :param models: Iterable of Model instances.
        """
        for model in models:
            self.register(model)

    def get(self, name):
        """Get a model by name.

        :param name: Model name.
        :returns: Model instance or None.
        :rtype: Model or None
        """
        return self._models.get(name)

    def list(self, source=None, task=None):
        """List models, optionally filtered.

        :param source: Filter by source ('ultralytics', 'huggingface', 'roboflow').
        :param task: Filter by task ('detect', 'segment', 'obb', 'classify').
        :returns: List of matching Model instances.
        :rtype: list[Model]
        """
        results = self._models.values()
        if source:
            results = [m for m in results if m.source == source]
        if task:
            results = [m for m in results if m.task == task]
        return sorted(results, key=lambda m: m.name)

    def __contains__(self, name):
        return name in self._models

    def __len__(self):
        return len(self._models)

    def __iter__(self):
        return iter(sorted(self._models.values(), key=lambda m: m.name))


def build_default_registry():
    """Build the default model registry with all supported models."""
    registry = ModelRegistry()

    # Ultralytics YOLO v8
    for size in ("n", "s", "m", "l", "x"):
        for task_suffix, task in [("", "detect"), ("-seg", "segment"), ("-obb", "obb")]:
            registry.register(Model(
                name=f"yolov8{size}{task_suffix}",
                source="ultralytics", task=task, arch="yolov8",
            ))

    # Ultralytics YOLO v9
    for size in ("t", "s", "m", "c", "e"):
        registry.register(Model(
            name=f"yolov9{size}",
            source="ultralytics", task="detect", arch="yolov9",
        ))

    # Ultralytics YOLO v10
    for size in ("n", "s", "m", "l", "x"):
        registry.register(Model(
            name=f"yolov10{size}",
            source="ultralytics", task="detect", arch="yolov10",
        ))

    # Ultralytics YOLO v11
    for size in ("n", "s", "m", "l", "x"):
        for task_suffix, task in [("", "detect"), ("-seg", "segment"), ("-obb", "obb")]:
            registry.register(Model(
                name=f"yolo11{size}{task_suffix}",
                source="ultralytics", task=task, arch="yolo11",
            ))

    # Ultralytics RT-DETR
    for size in ("l", "x"):
        registry.register(Model(
            name=f"rtdetr-{size}",
            source="ultralytics", task="detect", arch="rtdetr",
        ))

    # Ultralytics YOLO-NAS
    for size in ("s", "m", "l"):
        registry.register(Model(
            name=f"yolo_nas_{size}",
            source="ultralytics", task="detect", arch="yolo-nas",
        ))

    # Ultralytics SAM
    for name, arch in [("sam_b", "sam"), ("sam_l", "sam"),
                       ("mobile_sam", "sam"), ("FastSAM-s", "fastsam")]:
        registry.register(Model(
            name=name, source="ultralytics", task="segment", arch=arch,
        ))

    # HuggingFace — general models
    hf_models = [
        ("facebook/detr-resnet-50", "detect", "detr", "optimum"),
        ("facebook/detr-resnet-101", "detect", "detr", "optimum"),
        ("nvidia/segformer-b0-finetuned-ade-512-512", "segment", "segformer", "optimum"),
        ("nvidia/segformer-b1-finetuned-ade-512-512", "segment", "segformer", "optimum"),
        ("facebook/mask2former-swin-base-coco-instance", "segment", "mask2former", "optimum"),
        ("Yifeng-Liu/rt-detr-finetuned-for-satellite-image-roofs-detection", "detect", "rtdetr", "optimum"),
    ]
    for name, task, arch, export in hf_models:
        registry.register(Model(
            name=name, source="huggingface", task=task,
            arch=arch, export_method=export,
        ))

    # HuggingFace — giswqs remote sensing models
    giswqs_models = [
        ("giswqs/chesapeake-landcover-unet-resnet34", "segment", "unet", "torch"),
        ("giswqs/nwpu-vhr10-fasterrcnn", "detect", "fasterrcnn", "torch"),
        ("giswqs/nwpu-vhr10-maskrcnn", "detect", "maskrcnn", "torch"),
        ("giswqs/eurosat-resnet50", "classify", "resnet", "torch"),
        ("giswqs/s2-water-unetplusplus-efficientnet-b4", "segment", "unetplusplus", "torch"),
        ("giswqs/whu-building-unetplusplus-efficientnet-b4", "segment", "unetplusplus", "torch"),
        ("giswqs/segformer-b0-scene-parse-150", "segment", "segformer", "optimum"),
        ("giswqs/detr-resnet-50_finetuned_cppe5", "detect", "detr", "optimum"),
    ]
    for name, task, arch, export in giswqs_models:
        registry.register(Model(
            name=name, source="huggingface", task=task,
            arch=arch, export_method=export,
        ))

    # Roboflow RF-DETR
    rf_resolutions = {"n": 312, "s": 416, "m": 544, "l": 704, "xl": 800, "2xl": 880}
    for size, res in rf_resolutions.items():
        registry.register(Model(
            name=f"rf-detr-{size}",
            source="roboflow", task="detect", arch="rf-detr",
            resolution=res,
        ))

    return registry
