"""Service layer — business logic for models and tasks."""

import asyncio
from typing import List, Optional

from fastapi import HTTPException, status

from ..downloaders import download_model
from ..models import Model
from ..orchestrator import ModelSetup
from ..settings import Settings
from .repositories import ModelRepository, TaskRepository
from .schemas import (
    DownloadRequest,
    ExportRequest,
    ModelOut,
    ModelStatusOut,
    SetupRequest,
    TaskCreated,
)
from .tasks import TaskState


class ModelService:
    """Business logic for model operations."""

    def __init__(
        self,
        model_repo: ModelRepository,
        task_repo: TaskRepository,
        settings: Settings,
    ):
        self._model_repo = model_repo
        self._task_repo = task_repo
        self._settings = settings

    def resolve_model(self, model_name: str) -> Model:
        """Resolve a model name to a Model instance.

        Falls back to creating an ad-hoc HuggingFace model for slash-separated IDs.
        Raises HTTP 404 for unknown models.
        """
        model = self._model_repo.get(model_name)
        if model is not None:
            return model

        if "/" in model_name:
            return Model(
                name=model_name,
                source="huggingface",
                task="detect",
                arch="unknown",
                export_method="optimum",
            )

        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Unknown model: {model_name}. Use GET /models to list.",
        )

    def list_models(
        self,
        source: Optional[str] = None,
        task: Optional[str] = None,
    ) -> List[ModelOut]:
        """List all available models with optional filters."""
        return [
            ModelOut(
                name=m.name,
                source=m.source,
                task=m.task,
                arch=m.arch,
                export_method=m.export_method,
                resolution=m.resolution,
                repo_name=m.repo_name,
            )
            for m in self._model_repo.list(source=source, task=task)
        ]

    def get_model_status(self, name: str) -> ModelStatusOut:
        """Check if a model is exported and ready in the Triton repository."""
        model = self.resolve_model(name)
        return self._model_repo.get_status(model)

    @staticmethod
    def _do_download(model_name: str, output_dir: str):
        return download_model(model_name, output_dir)

    @staticmethod
    def _do_export(model: Model, output_dir: str, imgsz: int, opset: int):
        if model.source == "ultralytics":
            from ..exporters_ultralytics import UltralyticsExporter

            exporter = UltralyticsExporter(output_dir, imgsz, opset)
        elif model.source == "huggingface":
            from ..exporters_huggingface import HuggingFaceExporterFactory

            exporter = HuggingFaceExporterFactory.create(
                model, output_dir, opset
            )
        elif model.source == "roboflow":
            from ..exporters_roboflow import RoboflowExporter

            exporter = RoboflowExporter(output_dir, opset)
        else:
            raise ValueError(f"Unknown source: {model.source}")
        return exporter.export(model)

    @staticmethod
    def _do_setup(model: Model, output_dir: str, imgsz: int, opset: int):
        setup = ModelSetup(output_dir, imgsz, opset)
        setup.setup(model)

    def start_download(self, req: DownloadRequest) -> TaskCreated:
        """Start an async model download."""
        model = self.resolve_model(req.model_name)
        task = self._task_repo.create("download", model.name)
        output_dir = req.output_dir or self._settings.downloads_dir

        asyncio.create_task(
            self._task_repo.manager.run_in_background(
                task, lambda: self._do_download(model.name, output_dir)
            )
        )
        return TaskCreated(task_id=task.task_id)

    def start_export(self, req: ExportRequest) -> TaskCreated:
        """Start an async model export to ONNX."""
        model = self.resolve_model(req.model_name)
        task = self._task_repo.create("export", model.name)
        output_dir = req.output_dir or self._settings.model_repository
        imgsz = req.imgsz or self._settings.default_imgsz
        opset = req.opset or self._settings.default_opset

        asyncio.create_task(
            self._task_repo.manager.run_in_background(
                task, lambda: self._do_export(model, output_dir, imgsz, opset)
            )
        )
        return TaskCreated(task_id=task.task_id)

    def start_setup(self, req: SetupRequest) -> TaskCreated:
        """Start full model setup (download + export + configure)."""
        model = self.resolve_model(req.model_name)
        task = self._task_repo.create("setup", model.name)
        output_dir = req.output_dir or self._settings.model_repository
        imgsz = req.imgsz or self._settings.default_imgsz
        opset = req.opset or self._settings.default_opset

        asyncio.create_task(
            self._task_repo.manager.run_in_background(
                task, lambda: self._do_setup(model, output_dir, imgsz, opset)
            )
        )
        return TaskCreated(task_id=task.task_id)


class TaskService:
    """Business logic for task operations."""

    def __init__(self, task_repo: TaskRepository):
        self._task_repo = task_repo

    def get_task(self, task_id: str) -> TaskState:
        """Get a task by ID. Raises HTTP 404 if not found."""
        task = self._task_repo.get(task_id)
        if task is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Task not found: {task_id}",
            )
        return task

    def list_tasks(self, limit: int = 50) -> List[TaskState]:
        """List recent tasks, newest first."""
        return self._task_repo.list_recent(limit)
