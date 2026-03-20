"""Orchestrator: download, export, and configure models for Triton."""

import logging
import sys

from .models import Model, build_default_registry

logger = logging.getLogger(__name__)


class ModelSetup:
    """Orchestrates model download, export, and Triton configuration."""

    def __init__(self, output_dir="model_repository", imgsz=640, opset=17):
        self.output_dir = output_dir
        self.imgsz = imgsz
        self.opset = opset

    def setup(self, model):
        """Download, export, and configure a model for Triton.

        :param model: Model instance.
        """
        logger.info("Setting up %s (source=%s)...", model.name, model.source)

        if model.source == "ultralytics":
            from .exporters_ultralytics import UltralyticsExporter
            exporter = UltralyticsExporter(self.output_dir, self.imgsz, self.opset)
            exporter.export(model)

        elif model.source == "huggingface":
            from .exporters_huggingface import HuggingFaceExporterFactory
            exporter = HuggingFaceExporterFactory.create(
                model, self.output_dir, self.opset
            )
            exporter.export(model)

        elif model.source == "roboflow":
            from .exporters_roboflow import RoboflowExporter
            exporter = RoboflowExporter(self.output_dir, self.opset)
            exporter.export(model)

        else:
            raise ValueError(f"Unknown source '{model.source}'")

        logger.info("Done! Restart Triton: docker compose restart")

    def setup_batch(self, models):
        """Set up multiple models."""
        for m in models:
            try:
                self.setup(m)
            except Exception as e:
                logger.error("ERROR setting up %s: %s", m.name, e)


def cli_main():
    """CLI entry point for model setup."""
    import argparse

    from .downloaders import list_models

    registry = build_default_registry()

    parser = argparse.ArgumentParser(description="One-command model setup for VisionGIS")
    parser.add_argument("model", nargs="?", help="Model name or HuggingFace ID")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--source", choices=["ultralytics", "huggingface", "roboflow"])
    parser.add_argument("--task", choices=["detect", "segment", "obb", "classify"])
    parser.add_argument("--all-ultralytics", action="store_true")
    parser.add_argument("--all-giswqs", action="store_true")
    parser.add_argument("--all-huggingface", action="store_true")
    parser.add_argument("--all-roboflow", action="store_true")
    from .settings import get_settings
    _settings = get_settings()
    parser.add_argument("--output-dir", default=_settings.model_repository)
    parser.add_argument("--imgsz", type=int, default=_settings.default_imgsz)
    parser.add_argument("--opset", type=int, default=_settings.default_opset)
    args = parser.parse_args()

    setup = ModelSetup(args.output_dir, args.imgsz, args.opset)

    if args.list:
        list_models(registry, source=args.source, task=args.task)
        return

    batch_filters = {
        "all_ultralytics": ("ultralytics", None),
        "all_giswqs": ("huggingface", "giswqs/"),
        "all_huggingface": ("huggingface", None),
        "all_roboflow": ("roboflow", None),
    }

    for flag, (source, prefix) in batch_filters.items():
        if getattr(args, flag, False):
            models = registry.list(source=source)
            if prefix:
                models = [m for m in models if m.name.startswith(prefix)]
            setup.setup_batch(models)
            return

    if not args.model:
        parser.print_help()
        return

    model = registry.get(args.model)
    if model is None:
        if "/" in args.model:
            model = Model(
                name=args.model, source="huggingface",
                task="detect", arch="unknown", export_method="optimum",
            )
        else:
            print(f"Error: Unknown model '{args.model}'. Use --list.")
            sys.exit(1)

    setup.setup(model)
