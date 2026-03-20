"""In-memory async task manager."""

import asyncio
import logging
import uuid
from collections import OrderedDict
from datetime import datetime, timezone
from typing import Optional

from pydantic import BaseModel, Field

from .schemas import TaskStatus

logger = logging.getLogger(__name__)

MAX_TASKS = 200


class TaskState(BaseModel):
    """Tracks the state of a background task."""

    task_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    operation: str
    model_name: str
    status: TaskStatus = TaskStatus.PENDING
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    updated_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    progress: Optional[str] = None
    result: Optional[str] = None
    error: Optional[str] = None


class TaskManager:
    """Manages background tasks with in-memory state."""

    def __init__(self):
        self._tasks: OrderedDict[str, TaskState] = OrderedDict()

    def create_task(self, operation, model_name):
        """Create a new task and return its state."""
        task = TaskState(operation=operation, model_name=model_name)
        self._tasks[task.task_id] = task
        self._evict_old()
        return task

    def get_task(self, task_id):
        """Get a task by ID, or None if not found."""
        return self._tasks.get(task_id)

    def list_tasks(self, limit=50):
        """List recent tasks, newest first."""
        return list(reversed(list(self._tasks.values())))[:limit]

    async def run_in_background(self, task, func, *args, **kwargs):
        """Run a sync function in a thread pool and update task state."""
        task.status = TaskStatus.RUNNING
        task.updated_at = datetime.now(timezone.utc)
        try:
            result = await asyncio.to_thread(func, *args, **kwargs)
            task.status = TaskStatus.COMPLETED
            task.result = str(result) if result else None
        except Exception as e:
            task.status = TaskStatus.FAILED
            task.error = str(e)
            logger.exception("Task %s failed", task.task_id)
        finally:
            task.updated_at = datetime.now(timezone.utc)

    def _evict_old(self):
        """Remove oldest completed/failed tasks when over limit."""
        while len(self._tasks) > MAX_TASKS:
            for tid, t in list(self._tasks.items()):
                if t.status in (TaskStatus.COMPLETED, TaskStatus.FAILED):
                    del self._tasks[tid]
                    break
            else:
                break
