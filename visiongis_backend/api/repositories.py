"""Repository layer — data access for models and tasks."""

import os
from typing import List, Optional

from ..models import Model, ModelRegistry
from ..settings import Settings
from .schemas import ModelStatusOut
from .tasks import TaskManager, TaskState


class ModelRepository:
    """Data access for the model registry and file system."""

    def __init__(self, registry: ModelRegistry, settings: Settings):
        self._registry = registry
        self._settings = settings

    def get(self, name: str) -> Optional[Model]:
        """Look up a model by name."""
        return self._registry.get(name)

    def list(
        self,
        source: Optional[str] = None,
        task: Optional[str] = None,
    ) -> List[Model]:
        """List models with optional filters."""
        return self._registry.list(source=source, task=task)

    def get_status(self, model: Model) -> ModelStatusOut:
        """Check export status of a model on disk."""
        repo_name = model.repo_name
        model_repo = self._settings.model_repository
        onnx_path = os.path.join(model_repo, repo_name, "1", "model.onnx")
        config_path = os.path.join(model_repo, repo_name, "config.pbtxt")

        exported = os.path.isfile(onnx_path)
        return ModelStatusOut(
            name=model.name,
            exported=exported,
            onnx_path=onnx_path if exported else None,
            config_exists=os.path.isfile(config_path),
        )


class TaskRepository:
    """Data access for in-memory task storage."""

    def __init__(self, task_manager: TaskManager):
        self._tm = task_manager

    def create(self, operation: str, model_name: str) -> TaskState:
        """Create a new task."""
        return self._tm.create_task(operation, model_name)

    def get(self, task_id: str) -> Optional[TaskState]:
        """Get a task by ID."""
        return self._tm.get_task(task_id)

    def list_recent(self, limit: int = 50) -> List[TaskState]:
        """List recent tasks, newest first."""
        return self._tm.list_tasks(limit)

    @property
    def manager(self) -> TaskManager:
        """Expose the underlying TaskManager for background execution."""
        return self._tm
