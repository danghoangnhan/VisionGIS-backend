FROM nvcr.io/nvidia/tritonserver:24.08-py3

# Copy model repository into the image for self-contained deployment
COPY model_repository /models

# Expose Triton ports
EXPOSE 8000 8001 8002

# Start Triton with auto-complete model config
CMD ["tritonserver", "--model-repository=/models", "--strict-model-config=false"]
