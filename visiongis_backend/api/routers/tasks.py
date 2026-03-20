"""Task polling endpoints."""

from fastapi import APIRouter, Depends, Query

from ..dependencies import get_task_service
from ..schemas import TaskOut
from ..services import TaskService

router = APIRouter(prefix="/tasks", tags=["tasks"])


@router.get("/{task_id}", response_model=TaskOut)
async def get_task(
    task_id: str,
    service: TaskService = Depends(get_task_service),
):
    """Poll a task's status and progress."""
    return service.get_task(task_id)


@router.get("", response_model=list[TaskOut])
async def list_tasks(
    limit: int = Query(default=50, le=200),
    service: TaskService = Depends(get_task_service),
):
    """List recent tasks, newest first."""
    return service.list_tasks(limit)
