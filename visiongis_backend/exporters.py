"""Abstract base class and shared utilities for model exporters."""

import os
from abc import ABC, abstractmethod

from .models import Model
from .settings import get_settings


class TritonConfigGenerator:
    """Generates Triton Inference Server config.pbtxt files."""

    @staticmethod
    def from_onnx(config_path, model_name, onnx_path, max_batch_size=None):
        """Generate config.pbtxt by inspecting an ONNX model.

        :param config_path: Output config.pbtxt path.
        :param model_name: Model name for Triton.
        :param onnx_path: Path to ONNX model file.
        :param max_batch_size: Maximum batch size (0 for auto).
        """
        if max_batch_size is None:
            max_batch_size = get_settings().max_batch_size
        inputs, outputs = TritonConfigGenerator._inspect_onnx(onnx_path)

        lines = [
            f'name: "{model_name}"',
            'platform: "onnxruntime_onnx"',
            f'max_batch_size: {max_batch_size}',
            '',
            'input [',
        ]
        for inp_name, inp_shape in inputs:
            dims = inp_shape[1:] if max_batch_size > 0 else inp_shape
            dims_str = ", ".join(str(d) for d in dims)
            lines.extend([
                '  {',
                f'    name: "{inp_name}"',
                '    data_type: TYPE_FP32',
                f'    dims: [ {dims_str} ]',
                '  }',
            ])
        lines.extend([']', '', 'output ['])
        for out_name, out_shape in outputs:
            dims = out_shape[1:] if max_batch_size > 0 else out_shape
            dims_str = ", ".join(str(d) for d in dims)
            lines.extend([
                '  {',
                f'    name: "{out_name}"',
                '    data_type: TYPE_FP32',
                f'    dims: [ {dims_str} ]',
                '  }',
            ])
        lines.extend([
            ']', '',
            'dynamic_batching {',
            '  preferred_batch_size: [ 1, 2, 4, 8 ]',
            '  max_queue_delay_microseconds: 100',
            '}', '',
            'instance_group [',
            '  {',
            '    count: 1',
            '    kind: KIND_GPU',
            '    gpus: [ 0 ]',
            '  }',
            ']',
        ])

        with open(config_path, "w") as f:
            f.write("\n".join(lines) + "\n")

    @staticmethod
    def auto_config(config_path, model_name):
        """Generate minimal config that lets Triton auto-derive from ONNX."""
        config = (
            f'name: "{model_name}"\n'
            'platform: "onnxruntime_onnx"\n'
            'max_batch_size: 0\n\n'
            'instance_group [\n'
            '  {\n'
            '    count: 1\n'
            '    kind: KIND_GPU\n'
            '    gpus: [ 0 ]\n'
            '  }\n'
            ']\n'
        )
        with open(config_path, "w") as f:
            f.write(config)

    @staticmethod
    def _inspect_onnx(onnx_path):
        """Inspect ONNX model for input/output specs."""
        try:
            import onnx
            m = onnx.load(onnx_path)
            inputs = []
            for inp in m.graph.input:
                shape = [
                    d.dim_value if d.dim_value > 0 else -1
                    for d in inp.type.tensor_type.shape.dim
                ]
                inputs.append((inp.name, shape))
            outputs = []
            for out in m.graph.output:
                shape = [
                    d.dim_value if d.dim_value > 0 else -1
                    for d in out.type.tensor_type.shape.dim
                ]
                outputs.append((out.name, shape))
            return inputs, outputs
        except (ImportError, Exception):
            return [("images", [-1, 3, 640, 640])], [("output0", [-1, 84, 8400])]

    @staticmethod
    def print_onnx_info(onnx_path):
        """Print ONNX model input/output info."""
        try:
            import onnx
            m = onnx.load(onnx_path)
            for inp in m.graph.input:
                shape = [d.dim_value or d.dim_param
                         for d in inp.type.tensor_type.shape.dim]
                print(f"  Input '{inp.name}': {shape}")
            for out in m.graph.output:
                shape = [d.dim_value or d.dim_param
                         for d in out.type.tensor_type.shape.dim]
                print(f"  Output '{out.name}': {shape}")
        except ImportError:
            pass


class ModelExporter(ABC):
    """Abstract base class for model exporters."""

    def __init__(self, output_dir="model_repository"):
        self.output_dir = output_dir
        self.config_gen = TritonConfigGenerator()

    @abstractmethod
    def export(self, model, **kwargs):
        """Export a model to ONNX and set up Triton model repo.

        :param model: Model instance to export.
        :returns: Path to the exported ONNX file, or None on failure.
        :rtype: str or None
        """

    def _get_paths(self, model):
        """Get standard paths for a model in the Triton repo.

        :returns: Tuple of (model_dir, onnx_path, config_path).
        """
        repo_name = model.repo_name
        model_dir = os.path.join(self.output_dir, repo_name, "1")
        onnx_path = os.path.join(model_dir, "model.onnx")
        config_path = os.path.join(self.output_dir, repo_name, "config.pbtxt")
        return model_dir, onnx_path, config_path

    def _ensure_dir(self, model_dir):
        """Create model directory if it doesn't exist."""
        os.makedirs(model_dir, exist_ok=True)

    def _is_already_exported(self, onnx_path):
        """Check if model is already exported."""
        if os.path.isfile(onnx_path):
            print(f"  Already exported: {onnx_path}")
            return True
        return False
