"""Pydantic schemas for the management API."""

from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class ModelOut(BaseModel):
    """Model information returned by the API."""

    name: str
    source: str
    task: str
    arch: str
    export_method: str
    resolution: int
    repo_name: str


class ModelStatusOut(BaseModel):
    """Model export status."""

    name: str
    exported: bool
    onnx_path: Optional[str] = None
    config_exists: bool = False


class TaskStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class TaskOut(BaseModel):
    """Task status returned by the API."""

    task_id: str
    status: TaskStatus
    operation: str
    model_name: str
    created_at: datetime
    updated_at: datetime
    progress: Optional[str] = None
    result: Optional[str] = None
    error: Optional[str] = None


class TaskCreated(BaseModel):
    """Response when a new async task is created."""

    task_id: str
    status: TaskStatus = TaskStatus.PENDING


class DownloadRequest(BaseModel):
    """Request to download a model."""

    model_name: str
    output_dir: Optional[str] = None


class ExportRequest(BaseModel):
    """Request to export a model to ONNX."""

    model_name: str
    output_dir: Optional[str] = None
    imgsz: Optional[int] = None
    opset: Optional[int] = None


class SetupRequest(BaseModel):
    """Request for full model setup (download + export + configure)."""

    model_name: str
    output_dir: Optional[str] = None
    imgsz: Optional[int] = None
    opset: Optional[int] = None
