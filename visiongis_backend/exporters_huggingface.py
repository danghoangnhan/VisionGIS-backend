"""HuggingFace model exporters (Optimum + torch) to ONNX."""

import logging
import os
from typing import Optional, Tuple

from pydantic import BaseModel, ConfigDict

from .exporters import ModelExporter
from .models import Model, build_default_registry

logger = logging.getLogger(__name__)


class OptimumExporter(ModelExporter):
    """Exports HuggingFace models using the Optimum library."""

    def __init__(self, output_dir="model_repository", opset=17):
        super().__init__(output_dir)
        self.opset = opset

    def export(self, model, **kwargs):
        from optimum.onnxruntime import (
            ORTModelForImageClassification,
            ORTModelForObjectDetection,
            ORTModelForSemanticSegmentation,
        )

        model_dir, onnx_path, config_path = self._get_paths(model)
        if self._is_already_exported(onnx_path):
            return onnx_path

        logger.info("Exporting %s via optimum (task=%s)...", model.name, model.task)
        self._ensure_dir(model_dir)

        ORT_CLASSES = {
            "classify": ORTModelForImageClassification,
            "segment": ORTModelForSemanticSegmentation,
            "detect": ORTModelForObjectDetection,
        }
        ort_cls = ORT_CLASSES.get(model.task, ORTModelForObjectDetection)

        try:
            ort_model = ort_cls.from_pretrained(model.name, export=True)
            ort_model.save_pretrained(model_dir)

            for f in os.listdir(model_dir):
                if f.endswith(".onnx") and f != "model.onnx":
                    os.rename(os.path.join(model_dir, f), onnx_path)
                    break
        except Exception as e:
            logger.warning("Optimum export failed: %s", e)
            logger.info("Falling back to torch export...")
            return TorchExporter(self.output_dir, self.opset).export(model)

        self.config_gen.auto_config(config_path, model.repo_name)
        logger.info("ONNX: %s", onnx_path)
        return onnx_path


class ArchConfig(BaseModel):
    """Architecture-specific ONNX export configuration."""

    model_config = ConfigDict(frozen=True)

    input_shape: Optional[Tuple[int, ...]] = (1, 3, 512, 512)
    input_names: Tuple[str, ...] = ("input",)
    output_names: Tuple[str, ...] = ("output",)

    @property
    def has_dynamic_batch(self) -> bool:
        return self.input_shape is not None


# Architecture configs keyed by arch name
ARCH_CONFIGS = {
    "unet": ArchConfig(input_shape=(1, 3, 512, 512)),
    "unetplusplus": ArchConfig(input_shape=(1, 3, 512, 512)),
    "resnet": ArchConfig(input_shape=(1, 3, 64, 64), output_names=("logits",)),
    "fasterrcnn": ArchConfig(input_shape=None, output_names=("boxes", "labels", "scores")),
    "maskrcnn": ArchConfig(input_shape=None, output_names=("boxes", "labels", "scores")),
}
DEFAULT_ARCH_CONFIG = ArchConfig()


class TorchExporter(ModelExporter):
    """Exports models using torch.onnx.export (for giswqs/SMP/torchvision)."""

    def __init__(self, output_dir="model_repository", opset=17):
        super().__init__(output_dir)
        self.opset = opset

    def export(self, model, **kwargs):
        import torch
        from huggingface_hub import snapshot_download

        model_dir, onnx_path, config_path = self._get_paths(model)
        if self._is_already_exported(onnx_path):
            return onnx_path

        logger.info("Exporting %s via torch.onnx (arch=%s)...", model.name, model.arch)
        self._ensure_dir(model_dir)

        cache_dir = os.path.join("downloads", model.name.replace("/", "--"))
        snapshot_download(repo_id=model.name, local_dir=cache_dir)

        pytorch_model = self._load_model(model, cache_dir)
        if pytorch_model is None:
            logger.error("Could not load model %s", model.name)
            return None

        pytorch_model.eval()
        arch_cfg = ARCH_CONFIGS.get(model.arch, DEFAULT_ARCH_CONFIG)

        if arch_cfg.has_dynamic_batch:
            dummy_input = torch.randn(*arch_cfg.input_shape)
            dynamic_axes = {
                arch_cfg.input_names[0]: {0: "batch"},
                arch_cfg.output_names[0]: {0: "batch"},
            }
        else:
            dummy_input = [torch.randn(3, 800, 800)]
            dynamic_axes = None

        try:
            torch.onnx.export(
                pytorch_model, dummy_input, onnx_path,
                input_names=list(arch_cfg.input_names),
                output_names=list(arch_cfg.output_names),
                dynamic_axes=dynamic_axes,
                opset_version=self.opset,
                do_constant_folding=True,
            )
        except Exception as e:
            logger.error("torch.onnx.export failed: %s", e)
            return None

        self.config_gen.auto_config(config_path, model.repo_name)
        logger.info("ONNX: %s", onnx_path)
        return onnx_path

    def _load_model(self, model, cache_dir):
        """Load a PyTorch model from downloaded HuggingFace files."""
        import torch

        for root, _, files in os.walk(cache_dir):
            for f in files:
                if f.endswith((".pt", ".pth", ".bin", ".safetensors")):
                    path = os.path.join(root, f)
                    try:
                        if f.endswith(".safetensors"):
                            from safetensors.torch import load_file
                            state_dict = load_file(path)
                        else:
                            state_dict = torch.load(
                                path, map_location="cpu", weights_only=False
                            )
                        if hasattr(state_dict, "eval"):
                            return state_dict
                        return self._construct_model(model.arch, state_dict)
                    except Exception:
                        continue
        return None

    @staticmethod
    def _construct_model(arch, state_dict):
        """Construct a model from architecture name and state dict."""
        try:
            if arch in ("unet", "unetplusplus"):
                import segmentation_models_pytorch as smp
                cls = smp.Unet if arch == "unet" else smp.UnetPlusPlus
                encoder = "resnet34" if arch == "unet" else "efficientnet-b4"
                m = cls(encoder_name=encoder, classes=1)
                m.load_state_dict(state_dict, strict=False)
                return m
            elif arch == "fasterrcnn":
                from torchvision.models.detection import fasterrcnn_resnet50_fpn
                m = fasterrcnn_resnet50_fpn(weights=None)
                m.load_state_dict(state_dict, strict=False)
                return m
            elif arch == "maskrcnn":
                from torchvision.models.detection import maskrcnn_resnet50_fpn
                m = maskrcnn_resnet50_fpn(weights=None)
                m.load_state_dict(state_dict, strict=False)
                return m
            elif arch == "resnet":
                from torchvision.models import resnet50
                m = resnet50(weights=None)
                m.load_state_dict(state_dict, strict=False)
                return m
        except (ImportError, Exception) as e:
            logger.warning("Could not construct %s model: %s", arch, e)
        return None


class HuggingFaceExporterFactory:
    """Creates the appropriate HF exporter based on model export_method."""

    @staticmethod
    def create(model, output_dir="model_repository", opset=17):
        if model.export_method == "torch":
            return TorchExporter(output_dir, opset)
        return OptimumExporter(output_dir, opset)


def cli_main():
    """CLI entry point for HuggingFace model export."""
    import argparse

    registry = build_default_registry()

    parser = argparse.ArgumentParser(description="Export HuggingFace models to ONNX")
    parser.add_argument("--model", help="HuggingFace model ID")
    parser.add_argument("--all-giswqs", action="store_true")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--output-dir", default="model_repository")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()

    if args.list:
        for m in registry.list(source="huggingface"):
            print(f"  {m.name:<60} task={m.task:<10} export={m.export_method}")
        return

    models_to_export = []
    if args.all_giswqs:
        models_to_export = [
            m for m in registry.list(source="huggingface")
            if m.name.startswith("giswqs/")
        ]
    elif args.all:
        models_to_export = registry.list(source="huggingface")
    elif args.model:
        model = registry.get(args.model)
        if model is None:
            model = Model(
                name=args.model, source="huggingface",
                task="detect", arch="unknown", export_method="optimum",
            )
        models_to_export = [model]
    else:
        parser.print_help()
        return

    for m in models_to_export:
        try:
            exporter = HuggingFaceExporterFactory.create(m, args.output_dir, args.opset)
            exporter.export(m)
        except Exception as e:
            print(f"  ERROR: {e}")
