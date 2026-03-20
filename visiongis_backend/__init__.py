"""VisionGIS Backend — model registry, export framework, and management API."""

from .downloaders import (  # noqa: F401
    DownloaderFactory,
    HuggingFaceDownloader,
    UltralyticsDownloader,
    download_model,
    list_models,
)
from .exporters import ModelExporter, TritonConfigGenerator  # noqa: F401
from .models import Model, ModelRegistry, build_default_registry  # noqa: F401
from .orchestrator import ModelSetup  # noqa: F401
from .settings import Settings, get_settings  # noqa: F401

__all__ = [
    "DownloaderFactory",
    "HuggingFaceDownloader",
    "Model",
    "ModelExporter",
    "ModelRegistry",
    "ModelSetup",
    "Settings",
    "TritonConfigGenerator",
    "UltralyticsDownloader",
    "build_default_registry",
    "download_model",
    "get_settings",
    "list_models",
]


def __getattr__(name):
    """Lazy imports for optional-dependency exporter classes."""
    _lazy = {
        "UltralyticsExporter": ".exporters_ultralytics",
        "OptimumExporter": ".exporters_huggingface",
        "TorchExporter": ".exporters_huggingface",
        "HuggingFaceExporterFactory": ".exporters_huggingface",
        "ArchConfig": ".exporters_huggingface",
        "ARCH_CONFIGS": ".exporters_huggingface",
        "RoboflowExporter": ".exporters_roboflow",
    }
    if name in _lazy:
        import importlib
        module = importlib.import_module(_lazy[name], __package__)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
