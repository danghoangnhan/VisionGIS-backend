"""FastAPI application factory."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from ..models import build_default_registry
from ..settings import Settings
from .routers import models as models_router
from .routers import tasks as tasks_router
from .tasks import TaskManager


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize shared state on startup."""
    settings = Settings()
    logging.basicConfig(level=settings.log_level.upper())
    app.state.settings = settings
    app.state.registry = build_default_registry()
    app.state.task_manager = TaskManager()
    yield


async def health():
    return {"status": "ok"}


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="VisionGIS Management API",
        description="Manage ML models for NVIDIA Triton Inference Server",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.include_router(models_router.router)
    app.include_router(tasks_router.router)
    app.add_api_route("/health", health, methods=["GET"])

    return app


app = create_app()
