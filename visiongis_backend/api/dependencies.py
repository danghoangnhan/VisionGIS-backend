"""FastAPI dependency injection helpers."""

from fastapi import Depends, Request

from ..models import ModelRegistry
from ..settings import Settings, get_settings
from .repositories import ModelRepository, TaskRepository
from .services import ModelService, TaskService
from .tasks import TaskManager


def get_registry(request: Request) -> ModelRegistry:
    """Get the shared model registry from app state."""
    return request.app.state.registry


def get_task_manager(request: Request) -> TaskManager:
    """Get the shared task manager from app state."""
    return request.app.state.task_manager


def get_model_repository(
    registry: ModelRegistry = Depends(get_registry),
    settings: Settings = Depends(get_settings),
) -> ModelRepository:
    """Build a ModelRepository."""
    return ModelRepository(registry=registry, settings=settings)


def get_task_repository(
    tm: TaskManager = Depends(get_task_manager),
) -> TaskRepository:
    """Build a TaskRepository."""
    return TaskRepository(task_manager=tm)


def get_model_service(
    model_repo: ModelRepository = Depends(get_model_repository),
    task_repo: TaskRepository = Depends(get_task_repository),
    settings: Settings = Depends(get_settings),
) -> ModelService:
    """Build a ModelService with its dependencies."""
    return ModelService(
        model_repo=model_repo,
        task_repo=task_repo,
        settings=settings,
    )


def get_task_service(
    task_repo: TaskRepository = Depends(get_task_repository),
) -> TaskService:
    """Build a TaskService."""
    return TaskService(task_repo=task_repo)
