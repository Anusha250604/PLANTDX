import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError

from app.main import app
from app.core.config import settings
from app.db.database import get_db
from app.services.model_service import ModelService

client = TestClient(app)


def test_root_endpoint():
    """
    Test GET / root endpoint.
    Should return success and message confirming the API is running.
    """
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["status"] == "online"
    assert "Plant Disease Detection API is running" in data["message"]


def test_health_endpoint():
    """
    Test GET /api/v1/health endpoint.
    Strictly verifies healthy state when the model artifact exists locally,
    and degraded state (with live DB) when the model artifact is absent (e.g. CI).
    """
    model_artifact_exists = settings.get_resolved_path(settings.MODEL_PATH).exists()
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["database_connected"] is True

    if model_artifact_exists:
        assert data["status"] == "ok"
        assert data["data"]["status"] == "healthy"
        assert data["model_loaded"] is True
        assert data["details"]["classes_count"] == 38
    else:
        assert data["status"] == "degraded"
        assert data["data"]["status"] == "degraded"
        assert data["model_loaded"] is False
        assert data["details"]["classes_count"] == 0


def test_health_scenario_healthy_environment(monkeypatch):
    """Scenario 1: Healthy environment when DB is connected and model is loaded."""
    service = ModelService.get_instance()
    monkeypatch.setattr(service, "is_loaded", lambda: True)
    if not service.class_indices:
        monkeypatch.setattr(service, "class_indices", {i: f"Class_{i}" for i in range(38)})

    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["status"] == "ok"
    assert data["data"]["status"] == "healthy"
    assert data["model_loaded"] is True
    assert data["database_connected"] is True
    assert data["details"]["classes_count"] == 38


def test_health_scenario_model_unavailable(monkeypatch):
    """Scenario 2: Model unavailable while DB remains operational reports degraded status."""
    service = ModelService.get_instance()
    monkeypatch.setattr(service, "is_loaded", lambda: False)
    monkeypatch.setattr(service, "class_indices", {})

    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["status"] == "degraded"
    assert data["data"]["status"] == "degraded"
    assert data["model_loaded"] is False
    assert data["database_connected"] is True
    assert data["details"]["classes_count"] == 0


def test_health_scenario_database_unavailable():
    """Scenario 3: Unavailable database must never falsely report healthy status."""
    class BrokenSession:
        def execute(self, *args, **kwargs):
            raise OperationalError("SELECT 1", {}, Exception("Database connection refused"))

    def override_broken_db():
        yield BrokenSession()

    previous_override = app.dependency_overrides.get(get_db)
    app.dependency_overrides[get_db] = override_broken_db
    try:
        response = client.get("/api/v1/health")
    finally:
        if previous_override is not None:
            app.dependency_overrides[get_db] = previous_override
        else:
            app.dependency_overrides.pop(get_db, None)

    assert response.status_code == 503
    data = response.json()
    assert data["success"] is False
    assert data["status"] == "unhealthy"
    assert data["status"] not in ("ok", "healthy")
    assert data["data"]["status"] == "unhealthy"
    assert data["database_connected"] is False
    assert "Traceback" not in response.text


def test_predict_requires_file_endpoint():
    """
    Test POST /api/v1/predict in Phase 10 without image payload.
    Should return HTTP 400 Bad Request indicating missing image file.
    """
    response = client.post("/api/v1/predict")
    assert response.status_code == 400
    data = response.json()
    assert data["success"] is False
    assert "No image file provided" in data["error"]["message"]
