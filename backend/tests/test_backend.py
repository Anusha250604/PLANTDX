import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
import io
from PIL import Image

from app.main import app
from app.db.database import Base, get_db
from app.db.models import User, Prediction, PredictionDetail, DiseaseInformation  # noqa: F401
from app.db.seed import seed_disease_information
from app.core.config import settings

# SQLite in-memory with StaticPool so all connections share the same memory DB
engine = create_engine(
    "sqlite://",
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def override_get_db():
    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()


@pytest.fixture(scope="module", autouse=True)
def setup_test_db():
    Base.metadata.create_all(bind=engine)
    with TestingSessionLocal() as db:
        seed_disease_information(db)
    app.dependency_overrides[get_db] = override_get_db
    yield
    app.dependency_overrides.pop(get_db, None)
    Base.metadata.drop_all(bind=engine)



@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def test_root_endpoint(client):
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "online"
    assert "documentation" in data
    assert data["success"] is True


def test_health_endpoint(client):
    model_exists = settings.get_resolved_path(settings.MODEL_PATH).exists()
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert data["database_connected"] is True
    if model_exists:
        assert data["status"] == "ok"
        assert data["model_loaded"] is True
        assert data["details"]["classes_count"] == 38
    else:
        assert data["status"] == "degraded"
        assert data["model_loaded"] is False
        assert data["details"]["classes_count"] == 0


def test_diseases_catalog(client):
    response = client.get("/api/v1/diseases")
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert len(data["data"]) > 0
    first = data["data"][0]
    assert "plant_name" in first
    assert "disease_name" in first
    assert "symptoms" in first
    assert "general_management" in first


def test_disease_lookup_success(client):
    response = client.get("/api/v1/diseases/lookup/search?plant=Tomato&disease=Early%20Blight")
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["data"] is not None
    assert data["data"]["plant_name"] == "Tomato"
    assert "Alternaria" in data["data"]["description"]


def test_predict_without_trained_model(client, monkeypatch):
    from app.services.model_service import ModelService
    service = ModelService.get_instance()
    monkeypatch.setattr(service, "is_loaded", lambda: False)

    upload_dir = settings.get_resolved_path(settings.UPLOAD_DIR)
    existing_uploads = set(upload_dir.glob("*")) if upload_dir.exists() else set()

    img = Image.new("RGB", (100, 100), color=(73, 109, 137))
    img_byte_arr = io.BytesIO()
    img.save(img_byte_arr, format="JPEG")
    img_byte_arr.seek(0)

    response = client.post(
        "/api/v1/predict",
        files={"image": ("test_leaf.jpg", img_byte_arr, "image/jpeg")},
    )
    assert response.status_code == 503
    data = response.json()
    assert data["success"] is False
    assert "Model is not available" in data["error"]["message"]

    current_uploads = set(upload_dir.glob("*")) if upload_dir.exists() else set()
    assert current_uploads == existing_uploads


def test_predict_invalid_file_extension(client):
    file_content = b"Not an image"
    response = client.post(
        "/api/v1/predict",
        files={"image": ("test.txt", file_content, "text/plain")},
    )
    assert response.status_code == 400


def test_dashboard_stats(client):
    response = client.get("/api/v1/dashboard/stats")
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert "total_predictions" in data["data"]
    assert data["data"]["total_predictions"] == 0


def test_phase13_prediction_history_and_dashboard_lifecycle(client):
    from datetime import datetime, timezone

    with TestingSessionLocal() as db:
        p1 = Prediction(
            original_filename="apple_scab_test.jpg",
            image_path="uploads/test1.jpg",
            predicted_class="Apple___Apple_scab",
            plant_name="Apple",
            disease_name="Apple Scab",
            status="Diseased",
            confidence=0.92,
            created_at=datetime.now(timezone.utc),
        )
        p2 = Prediction(
            original_filename="tomato_healthy_test.jpg",
            image_path="uploads/test2.jpg",
            predicted_class="Tomato___healthy",
            plant_name="Tomato",
            disease_name="Healthy",
            status="Healthy",
            confidence=0.98,
            created_at=datetime.now(timezone.utc),
        )
        p3 = Prediction(
            original_filename="tomato_early_blight_test.jpg",
            image_path="uploads/test3.jpg",
            predicted_class="Tomato___Early_blight",
            plant_name="Tomato",
            disease_name="Early Blight",
            status="Diseased",
            confidence=0.88,
            created_at=datetime.now(timezone.utc),
        )
        db.add_all([p1, p2, p3])
        db.commit()
        p1_id, p2_id, p3_id = p1.id, p2.id, p3.id

    # 1. Check dashboard statistics
    stats_res = client.get("/api/v1/dashboard/stats")
    assert stats_res.status_code == 200
    stats = stats_res.json()["data"]
    assert stats["total_predictions"] == 3
    assert stats["healthy_count"] == 1
    assert stats["diseased_count"] == 2
    assert stats["min_confidence"] == 0.88
    assert stats["max_confidence"] == 0.98
    assert "Apple Scab" in stats["disease_distribution"]
    assert stats["disease_distribution"]["Apple Scab"] == 1
    assert stats["disease_distribution"]["Early Blight"] == 1

    # 2. Test pagination: page 1 of size 2
    hist_page1 = client.get("/api/v1/predictions?page=1&page_size=2")
    assert hist_page1.status_code == 200
    p1_data = hist_page1.json()
    assert len(p1_data["data"]) == 2
    assert p1_data["total"] == 3
    assert p1_data["page"] == 1
    assert p1_data["page_size"] == 2

    # 3. Test page 2 of size 2
    hist_page2 = client.get("/api/v1/predictions?page=2&page_size=2")
    assert hist_page2.status_code == 200
    p2_data = hist_page2.json()
    assert len(p2_data["data"]) == 1
    assert p2_data["total"] == 3

    # 4. Test status filter: healthy
    hist_healthy = client.get("/api/v1/predictions?status=healthy")
    assert hist_healthy.status_code == 200
    h_data = hist_healthy.json()
    assert len(h_data["data"]) == 1
    assert h_data["data"][0]["status"] == "Healthy"
    assert h_data["total"] == 1

    # 5. Test status filter: diseased
    hist_diseased = client.get("/api/v1/predictions?status=diseased")
    assert hist_diseased.status_code == 200
    d_data = hist_diseased.json()
    assert len(d_data["data"]) == 2
    assert d_data["total"] == 2

    # 6. Test search filter: plant=Tomato
    hist_search = client.get("/api/v1/predictions?search=Tomato")
    assert hist_search.status_code == 200
    s_data = hist_search.json()
    assert len(s_data["data"]) == 2
    assert s_data["total"] == 2

    # 7. Test detail retrieval
    detail_res = client.get(f"/api/v1/predictions/{p2_id}")
    assert detail_res.status_code == 200
    detail_data = detail_res.json()["data"]
    assert detail_data["prediction"]["prediction_id"] == p2_id
    assert detail_data["prediction"]["plant"] == "Tomato"

    # 8. Test detail 404
    detail_404 = client.get("/api/v1/predictions/999999")
    assert detail_404.status_code == 404

    # 9. Test delete prediction
    del_action = client.delete(f"/api/v1/predictions/{p1_id}")
    assert del_action.status_code == 200
    assert del_action.json()["success"] is True

    # 10. Verify post-delete 404
    del_check = client.get(f"/api/v1/predictions/{p1_id}")
    assert del_check.status_code == 404

    # 11. Verify post-delete dashboard stats reflect count change
    stats_after_del = client.get("/api/v1/dashboard/stats").json()["data"]
    assert stats_after_del["total_predictions"] == 2

    # 12. Clean up remaining records
    client.delete(f"/api/v1/predictions/{p2_id}")
    client.delete(f"/api/v1/predictions/{p3_id}")

    # 13. Verify empty stats behavior
    empty_stats = client.get("/api/v1/dashboard/stats").json()["data"]
    assert empty_stats["total_predictions"] == 0
    assert empty_stats["healthy_count"] == 0
    assert empty_stats["diseased_count"] == 0
