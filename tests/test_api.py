"""Tests for the VisionGIS management API."""

import pytest
from fastapi.testclient import TestClient

from visiongis_backend.api.app import create_app


@pytest.fixture
def client():
    app = create_app()
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_list_models(client):
    r = client.get("/models")
    assert r.status_code == 200
    models = r.json()
    assert len(models) > 0
    assert "name" in models[0]
    assert "source" in models[0]
    assert "repo_name" in models[0]


def test_list_models_filter_source(client):
    r = client.get("/models?source=ultralytics")
    assert r.status_code == 200
    models = r.json()
    assert len(models) > 0
    assert all(m["source"] == "ultralytics" for m in models)


def test_list_models_filter_task(client):
    r = client.get("/models?task=segment")
    assert r.status_code == 200
    models = r.json()
    assert len(models) > 0
    assert all(m["task"] == "segment" for m in models)


def test_list_models_filter_combined(client):
    r = client.get("/models?source=ultralytics&task=detect")
    assert r.status_code == 200
    models = r.json()
    assert all(m["source"] == "ultralytics" and m["task"] == "detect" for m in models)


def test_model_status_known(client):
    r = client.get("/models/yolov8n/status")
    assert r.status_code == 200
    data = r.json()
    assert data["name"] == "yolov8n"
    assert "exported" in data
    assert "config_exists" in data


def test_model_status_unknown(client):
    r = client.get("/models/nonexistent-model-xyz/status")
    assert r.status_code == 404


def test_model_status_huggingface_id(client):
    r = client.get("/models/facebook/detr-resnet-50/status")
    assert r.status_code == 200
    assert r.json()["name"] == "facebook/detr-resnet-50"


def test_setup_returns_202(client):
    r = client.post("/models/setup", json={"model_name": "yolov8n"})
    assert r.status_code == 202
    data = r.json()
    assert "task_id" in data
    assert data["status"] == "pending"


def test_download_returns_202(client):
    r = client.post("/models/download", json={"model_name": "yolov8n"})
    assert r.status_code == 202
    assert "task_id" in r.json()


def test_export_returns_202(client):
    r = client.post("/models/export", json={"model_name": "yolov8n"})
    assert r.status_code == 202
    assert "task_id" in r.json()


def test_download_unknown_model(client):
    r = client.post("/models/download", json={"model_name": "no-such-model"})
    assert r.status_code == 404


def test_task_not_found(client):
    r = client.get("/tasks/no-such-id")
    assert r.status_code == 404


def test_task_list_empty(client):
    r = client.get("/tasks")
    assert r.status_code == 200
    assert r.json() == []


def test_task_appears_in_list(client):
    # Create a task
    r = client.post("/models/setup", json={"model_name": "yolov8n"})
    task_id = r.json()["task_id"]

    # Should appear in task list
    r = client.get("/tasks")
    assert r.status_code == 200
    task_ids = [t["task_id"] for t in r.json()]
    assert task_id in task_ids


def test_task_poll(client):
    # Create a task
    r = client.post("/models/setup", json={"model_name": "yolov8n"})
    task_id = r.json()["task_id"]

    # Poll it
    r = client.get(f"/tasks/{task_id}")
    assert r.status_code == 200
    data = r.json()
    assert data["task_id"] == task_id
    assert data["operation"] == "setup"
    assert data["model_name"] == "yolov8n"
    assert data["status"] in ("pending", "running", "completed", "failed")
