# --- Stage: triton ---
FROM nvcr.io/nvidia/tritonserver:24.08-py3 AS triton

COPY model_repository /models

EXPOSE 8000 8001 8002

CMD ["tritonserver", "--model-repository=/models", "--strict-model-config=false"]

# --- Stage: api ---
FROM python:3.11-slim AS api

WORKDIR /app

# Install system dependencies for model export
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY pyproject.toml uv.lock ./
COPY visiongis_backend/ visiongis_backend/

RUN pip install --no-cache-dir uv \
    && uv pip install --system -e ".[api,ultralytics,huggingface,roboflow]"

EXPOSE 9000

CMD uvicorn visiongis_backend.api.app:app --host ${API_HOST} --port ${API_PORT}
