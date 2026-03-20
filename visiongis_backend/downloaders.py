"""Model downloaders for various sources."""

import logging
import os
from abc import ABC, abstractmethod

from .models import Model, build_default_registry

logger = logging.getLogger(__name__)


class BaseDownloader(ABC):
    """Abstract base class for model downloaders."""

    @abstractmethod
    def download(self, model, output_dir="downloads"):
        """Download a model to the given output directory.

        :param model: Model instance to download.
        :param output_dir: Directory to save downloaded models.
        :returns: Path to downloaded model.
        """


class UltralyticsDownloader(BaseDownloader):
    """Downloads Ultralytics models (.pt files)."""

    def download(self, model, output_dir="downloads"):
        from ultralytics import YOLO

        os.makedirs(output_dir, exist_ok=True)
        pt_path = os.path.join(output_dir, f"{model.name}.pt")

        if os.path.isfile(pt_path):
            logger.info("Already downloaded: %s", pt_path)
            return pt_path

        logger.info("Downloading %s via ultralytics...", model.name)
        YOLO(f"{model.name}.pt")
        if os.path.isfile(f"{model.name}.pt"):
            os.rename(f"{model.name}.pt", pt_path)
        logger.info("Saved: %s", pt_path)
        return pt_path


class HuggingFaceDownloader(BaseDownloader):
    """Downloads HuggingFace models via huggingface_hub."""

    def download(self, model, output_dir="downloads"):
        from huggingface_hub import snapshot_download

        model_dir = os.path.join(output_dir, model.name.replace("/", "--"))
        if os.path.isdir(model_dir) and any(
            f.endswith((".bin", ".safetensors", ".pt", ".pth"))
            for f in os.listdir(model_dir)
        ):
            logger.info("Already downloaded: %s", model_dir)
            return model_dir

        logger.info("Downloading %s from HuggingFace Hub...", model.name)
        model_dir = snapshot_download(repo_id=model.name, local_dir=model_dir)
        logger.info("Saved: %s", model_dir)
        return model_dir


class DownloaderFactory:
    """Creates the appropriate downloader for a model source."""

    _DOWNLOADERS = {
        "ultralytics": UltralyticsDownloader,
        "huggingface": HuggingFaceDownloader,
    }

    @classmethod
    def create(cls, source):
        downloader_cls = cls._DOWNLOADERS.get(source)
        if downloader_cls is None:
            raise ValueError(
                f"No downloader for source '{source}'. "
                f"Available: {list(cls._DOWNLOADERS.keys())}"
            )
        return downloader_cls()


def list_models(registry=None, source=None, task=None):
    """Print available models."""
    if registry is None:
        registry = build_default_registry()
    print(f"{'Model':<60} {'Source':<14} {'Task':<10} {'Arch'}")
    print("-" * 100)
    for model in registry.list(source=source, task=task):
        print(f"{model.name:<60} {model.source:<14} {model.task:<10} {model.arch}")


def download_model(model_name, output_dir="downloads", registry=None):
    """Download a model by name.

    :param model_name: Model name or HuggingFace ID.
    :param output_dir: Directory to save downloaded models.
    :param registry: ModelRegistry instance (uses default if None).
    :returns: Path to downloaded model.
    :raises ValueError: If model is unknown and not a HuggingFace ID.
    """
    if registry is None:
        registry = build_default_registry()

    model = registry.get(model_name)
    if model is None:
        if "/" in model_name:
            model = Model(
                name=model_name, source="huggingface",
                task="detect", arch="unknown", export_method="optimum",
            )
        else:
            raise ValueError(f"Unknown model '{model_name}'. Use --list.")

    if model.source == "roboflow":
        logger.info("RF-DETR models are downloaded during export.")
        return None

    downloader = DownloaderFactory.create(model.source)
    return downloader.download(model, output_dir)


def cli_main():
    """CLI entry point for model downloading."""
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="Download models for VisionGIS backend")
    parser.add_argument("model", nargs="?", help="Model name or HuggingFace ID")
    parser.add_argument("--list", action="store_true", help="List available models")
    parser.add_argument("--source", choices=["ultralytics", "huggingface", "roboflow"])
    parser.add_argument("--task", choices=["detect", "segment", "obb", "classify"])
    from .settings import get_settings
    parser.add_argument("--output-dir", default=get_settings().downloads_dir)
    args = parser.parse_args()

    if args.list:
        list_models(source=args.source, task=args.task)
        return
    if not args.model:
        parser.print_help()
        return
    try:
        download_model(args.model, args.output_dir)
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
