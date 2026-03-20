"""Roboflow RF-DETR model exporter to ONNX."""

import logging
import os
import shutil

from .exporters import ModelExporter
from .models import build_default_registry

logger = logging.getLogger(__name__)


class RoboflowExporter(ModelExporter):
    """Exports Roboflow RF-DETR models to ONNX."""

    def __init__(self, output_dir="model_repository", opset=17):
        super().__init__(output_dir)
        self.opset = opset

    def export(self, model, **kwargs):
        from rfdetr import RFDETRBase, RFDETRLarge

        model_dir, onnx_path, config_path = self._get_paths(model)
        if self._is_already_exported(onnx_path):
            return onnx_path

        resolution = model.resolution or 640
        logger.info("Exporting %s (resolution=%d)...", model.name, resolution)
        self._ensure_dir(model_dir)

        size = model.name.split("-")[-1]
        rf_cls = RFDETRLarge if size in ("l", "xl", "2xl") else RFDETRBase
        rf_model = rf_cls(resolution=resolution)

        try:
            export_result = rf_model.export(format="onnx")
            if export_result and os.path.isfile(str(export_result)):
                shutil.move(str(export_result), onnx_path)
        except Exception as e:
            logger.warning("RF-DETR native export failed: %s", e)
            logger.info("Trying torch.onnx.export fallback...")
            try:
                import torch
                dummy = torch.randn(1, 3, resolution, resolution)
                torch.onnx.export(
                    rf_model.model, dummy, onnx_path,
                    opset_version=self.opset,
                    input_names=["images"],
                    output_names=["output"],
                    dynamic_axes={"images": {0: "batch"}, "output": {0: "batch"}},
                )
            except Exception as e2:
                logger.error("Export failed: %s", e2)
                return None

        self.config_gen.auto_config(config_path, model.repo_name)
        logger.info("ONNX: %s", onnx_path)
        return onnx_path


def cli_main():
    """CLI entry point for Roboflow model export."""
    import argparse
    import sys

    registry = build_default_registry()

    parser = argparse.ArgumentParser(description="Export RF-DETR models to ONNX")
    parser.add_argument("--model", help="RF-DETR variant")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--output-dir", default="model_repository")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()

    exporter = RoboflowExporter(args.output_dir, args.opset)

    if args.list:
        for m in registry.list(source="roboflow"):
            print(f"  {m.name:<15} resolution={m.resolution}")
        return

    if args.all:
        for m in registry.list(source="roboflow"):
            try:
                exporter.export(m)
            except Exception as e:
                print(f"  ERROR: {e}")
        return

    if not args.model:
        parser.print_help()
        return

    model = registry.get(args.model)
    if model is None:
        print(f"Error: Unknown model '{args.model}'")
        sys.exit(1)
    exporter.export(model)
