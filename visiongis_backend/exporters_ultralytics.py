"""Ultralytics model exporter (YOLO, RT-DETR, etc.) to ONNX."""

import logging
import os
import shutil

from .exporters import ModelExporter
from .models import build_default_registry

logger = logging.getLogger(__name__)


class UltralyticsExporter(ModelExporter):
    """Exports Ultralytics models (YOLO, RT-DETR, etc.) to ONNX."""

    def __init__(self, output_dir="model_repository", imgsz=640,
                 opset=17, half=False):
        super().__init__(output_dir)
        self.imgsz = imgsz
        self.opset = opset
        self.half = half

    def export(self, model, **kwargs):
        from ultralytics import YOLO

        model_dir, onnx_path, config_path = self._get_paths(model)
        if self._is_already_exported(onnx_path):
            return onnx_path

        logger.info("Exporting %s (task=%s)...", model.name, model.task)
        self._ensure_dir(model_dir)

        yolo = YOLO(f"{model.name}.pt")
        export_path = yolo.export(
            format="onnx", imgsz=self.imgsz, opset=self.opset,
            half=self.half, simplify=True, dynamic=False,
        )

        if export_path and os.path.isfile(export_path):
            shutil.move(export_path, onnx_path)

        self.config_gen.from_onnx(config_path, model.repo_name, onnx_path)
        self.config_gen.print_onnx_info(onnx_path)
        logger.info("ONNX: %s", onnx_path)

        # Clean up .pt file
        pt_file = f"{model.name}.pt"
        if os.path.isfile(pt_file):
            os.remove(pt_file)

        return onnx_path


def cli_main():
    """CLI entry point for Ultralytics model export."""
    import argparse
    import sys

    registry = build_default_registry()

    parser = argparse.ArgumentParser(description="Export Ultralytics models to ONNX")
    parser.add_argument("--model", help="Model name")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--output-dir", default="model_repository")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--half", action="store_true")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()

    exporter = UltralyticsExporter(args.output_dir, args.imgsz, args.opset, args.half)

    if args.list:
        for m in registry.list(source="ultralytics"):
            print(f"  {m.name:<25} task={m.task:<10} arch={m.arch}")
        return

    if args.all:
        for m in registry.list(source="ultralytics"):
            try:
                exporter.export(m)
            except Exception as e:
                print(f"  ERROR exporting {m.name}: {e}")
        return

    if not args.model:
        parser.print_help()
        return

    model = registry.get(args.model)
    if model is None:
        print(f"Error: Unknown model '{args.model}'")
        sys.exit(1)
    exporter.export(model)
