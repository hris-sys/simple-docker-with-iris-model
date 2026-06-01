"""Pytest fixtures — train a model once per session if not already present."""
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app, model
from train_model import MODEL_PATH, train_and_save


@pytest.fixture(scope="session", autouse=True)
def _ensure_model_trained():
    if not Path(MODEL_PATH).exists():
        train_and_save()
    if not model.is_loaded:
        model.load()
    yield


@pytest.fixture()
def client() -> TestClient:
    return TestClient(app)
