import pytest
from fastapi.testclient import TestClient
from app.main import app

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
    Should return status ok/healthy and real model readiness.
    """
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["status"] in ["ok", "healthy"]
    assert "model_loaded" in data
    assert data["model_loaded"] is True
    assert data["details"]["classes_count"] == 38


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
