"""Model management endpoints."""

from typing import Optional

from fastapi import APIRouter, Depends, Query, status

from ..dependencies import get_model_service
from ..schemas import (
    DownloadRequest,
    ExportRequest,
    ModelOut,
    ModelStatusOut,
    SetupRequest,
    TaskCreated,
)
from ..services import ModelService

router = APIRouter(prefix="/models", tags=["models"])


@router.get("", response_model=list[ModelOut])
async def list_models(
    source: Optional[str] = Query(None),
    task: Optional[str] = Query(None),
    service: ModelService = Depends(get_model_service),
):
    """List all available models with optional filters."""
    return service.list_models(source=source, task=task)


@router.get("/{name:path}/status", response_model=ModelStatusOut)
async def model_status(
    name: str,
    service: ModelService = Depends(get_model_service),
):
    """Check if a model is exported and ready in the Triton repository."""
    return service.get_model_status(name)


@router.post(
    "/download",
    response_model=TaskCreated,
    status_code=status.HTTP_202_ACCEPTED,
)
async def start_download(
    req: DownloadRequest,
    service: ModelService = Depends(get_model_service),
):
    """Start an async model download. Returns task_id for polling."""
    return service.start_download(req)


@router.post(
    "/export",
    response_model=TaskCreated,
    status_code=status.HTTP_202_ACCEPTED,
)
async def start_export(
    req: ExportRequest,
    service: ModelService = Depends(get_model_service),
):
    """Start an async model export to ONNX. Returns task_id for polling."""
    return service.start_export(req)


@router.post(
    "/setup",
    response_model=TaskCreated,
    status_code=status.HTTP_202_ACCEPTED,
)
async def start_setup(
    req: SetupRequest,
    service: ModelService = Depends(get_model_service),
):
    """Start full model setup (download + export + configure). Returns task_id."""
    return service.start_setup(req)
