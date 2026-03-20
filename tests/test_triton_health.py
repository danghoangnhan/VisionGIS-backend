"""Tests for Triton Inference Server health and readiness.

Requires a running Triton server. Set TRITON_URL env var to override
the default endpoint (localhost:8001).
"""

import os

import pytest

TRITON_URL = os.environ.get("TRITON_URL", "localhost:8001")


@pytest.fixture(scope="module")
def triton_client():
    """Create a Triton gRPC client."""
    try:
        import tritonclient.grpc as grpcclient
    except ImportError:
        pytest.skip("tritonclient[grpc] not installed")

    client = grpcclient.InferenceServerClient(url=TRITON_URL)
    if not client.is_server_live():
        pytest.skip("Triton server not available")
    return client


@pytest.fixture(scope="module")
def loaded_models(triton_client):
    """Get list of loaded models from Triton."""
    repo_index = triton_client.get_model_repository_index()
    return [m.name for m in repo_index.models]


class TestTritonHealth:
    def test_server_is_live(self, triton_client):
        assert triton_client.is_server_live()

    def test_server_is_ready(self, triton_client):
        assert triton_client.is_server_ready()

    def test_model_repository_not_empty(self, loaded_models):
        assert len(loaded_models) > 0, "No models found in repository"

    def test_all_models_ready(self, triton_client, loaded_models):
        """All models in the repository should be ready."""
        for model_name in loaded_models:
            is_ready = triton_client.is_model_ready(model_name)
            assert is_ready, f"Model '{model_name}' is not ready"

    def test_all_models_have_metadata(self, triton_client, loaded_models):
        """All models should return valid metadata."""
        for model_name in loaded_models:
            metadata = triton_client.get_model_metadata(model_name)
            assert metadata.name == model_name
            assert len(metadata.inputs) >= 1, f"Model '{model_name}' has no inputs"
            assert len(metadata.outputs) >= 1, f"Model '{model_name}' has no outputs"
