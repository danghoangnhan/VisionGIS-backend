"""End-to-end inference tests for loaded Triton models.

Dynamically tests all loaded models by querying their metadata
and sending appropriately shaped dummy inputs.

Requires a running Triton server with at least one loaded model.
Set TRITON_URL env var to override the default endpoint (localhost:8001).
"""

import numpy as np
import pytest

from visiongis_backend.settings import get_settings

TRITON_URL = get_settings().triton_url


@pytest.fixture(scope="module")
def triton_client():
    try:
        import tritonclient.grpc as grpcclient
    except ImportError:
        pytest.skip("tritonclient[grpc] not installed")

    client = grpcclient.InferenceServerClient(url=TRITON_URL)
    if not client.is_server_ready():
        pytest.skip("Triton server not available")
    return client


@pytest.fixture(scope="module")
def loaded_models(triton_client):
    repo_index = triton_client.get_model_repository_index()
    models = []
    for m in repo_index.models:
        if triton_client.is_model_ready(m.name):
            models.append(m.name)
    if not models:
        pytest.skip("No ready models on Triton")
    return models


# Map Triton datatypes to numpy dtypes
TRITON_TO_NUMPY = {
    "FP32": np.float32,
    "FP16": np.float16,
    "INT32": np.int32,
    "INT64": np.int64,
    "INT8": np.int8,
    "UINT8": np.uint8,
    "BOOL": np.bool_,
}


def _resolve_dim(dim):
    """Resolve a dimension value, replacing -1/0 with a reasonable default."""
    if dim <= 0:
        return 1  # Use batch size 1 for dynamic dims
    return dim


class TestInference:
    def test_inference_all_models(self, triton_client, loaded_models):
        """Run inference on all loaded models with dummy inputs."""
        import tritonclient.grpc as grpcclient

        for model_name in loaded_models:
            metadata = triton_client.get_model_metadata(model_name)
            config = triton_client.get_model_config(model_name).config

            inputs = []
            for inp_meta in metadata.inputs:
                dtype = TRITON_TO_NUMPY.get(inp_meta.datatype, np.float32)
                shape = [_resolve_dim(d) for d in inp_meta.shape]

                # Add batch dim if max_batch_size > 0
                if config.max_batch_size > 0:
                    shape = [1] + shape

                data = np.random.rand(*shape).astype(dtype)
                triton_input = grpcclient.InferInput(
                    inp_meta.name, data.shape, inp_meta.datatype
                )
                triton_input.set_data_from_numpy(data)
                inputs.append(triton_input)

            outputs = [
                grpcclient.InferRequestedOutput(out.name)
                for out in metadata.outputs
            ]

            result = triton_client.infer(
                model_name=model_name,
                inputs=inputs,
                outputs=outputs,
            )

            # Validate outputs exist and are finite
            for out_meta in metadata.outputs:
                output = result.as_numpy(out_meta.name)
                assert output is not None, \
                    f"{model_name}: output '{out_meta.name}' is None"
                assert output.size > 0, \
                    f"{model_name}: output '{out_meta.name}' is empty"
                assert np.all(np.isfinite(output)), \
                    f"{model_name}: output '{out_meta.name}' contains NaN/Inf"
