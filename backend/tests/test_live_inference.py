import pytest
from fastapi.testclient import TestClient
from pathlib import Path
from app.main import app
from app.core.config import settings
from app.services.model_service import ModelService
from app.db.database import init_db, get_db


pytestmark = pytest.mark.skipif(
    not settings.get_resolved_path(settings.MODEL_PATH).exists(),
    reason="Requires trained model artifact artifacts/efficientnet_b0.keras (excluded from Git in CI)",
)


@pytest.fixture(scope="module", autouse=True)
def ensure_db():
    init_db()
    from app.db.database import SessionLocal
    from app.db.seed import seed_disease_information
    with SessionLocal() as db:
        seed_disease_information(db)
    yield



def get_sample_image_path() -> Path:
    candidates = [
        Path("ml/data/raw/Tomato___Early_blight/sample_leaf_01.jpg"),
        Path("data/plantvillage/raw/Tomato___Early_blight/0012b9d2-2130-4a06-a834-b1f3af34f57e___RS_Erly.B 8389.JPG"),
        settings.PROJECT_ROOT / "artifacts" / "gradcam" / "examples" / "example_01_original.png",
        Path("artifacts/gradcam/examples/example_01_original.png"),
    ]
    for p in candidates:
        if p.exists():
            return p
    if Path("data/plantvillage").exists():
        imgs = list(Path("data/plantvillage").rglob("*.JPG"))
        if imgs:
            return imgs[0]
    raise AssertionError("PlantVillage sample leaf image or committed example artifact must exist")


def test_live_model_loaded():
    # Force reload of ModelService to pick up the newly generated artifacts
    service = ModelService.get_instance()
    loaded = service.load_model()
    assert loaded is True
    assert service.is_loaded() is True
    assert len(service.class_indices) == 38


def test_live_health_endpoint():
    with TestClient(app) as client:
        response = client.get("/api/v1/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert data["model_loaded"] is True
        assert data["database_connected"] is True
        assert data["details"]["classes_count"] == 38
        assert data["details"]["configured_target_conv_layer"] == "top_conv"


def test_live_prediction_endpoint():
    sample_img_path = get_sample_image_path()
    assert sample_img_path.exists(), "Sample leaf image must exist"
    mime = "image/png" if sample_img_path.suffix.lower() == ".png" else "image/jpeg"

    with TestClient(app) as client:
        with open(sample_img_path, "rb") as f:
            response = client.post(
                "/api/v1/predict",
                files={"image": (sample_img_path.name, f, mime)},
            )

        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
        pred = data["data"]
        assert "prediction_id" in pred
        assert "plant" in pred
        assert "disease" in pred
        assert "confidence" in pred
        assert pred["confidence"] >= 0.0
        assert "top_predictions" in pred
        assert len(pred["top_predictions"]) >= 3
        assert pred["gradcam_url"] is not None
        assert "disclaimer" in pred


def test_live_history_and_gradcam_streaming():
    with TestClient(app) as client:
        # Check history has at least 1 record from the prediction above
        hist_res = client.get("/api/v1/predictions")
        assert hist_res.status_code == 200
        hist_data = hist_res.json()
        assert hist_data["success"] is True
        assert len(hist_data["data"]) >= 1

        pred_id = hist_data["data"][0]["id"]

        # Test streaming the Grad-CAM image
        gc_res = client.get(f"/api/v1/predictions/{pred_id}/gradcam")
        assert gc_res.status_code == 200
        assert "image" in gc_res.headers.get("content-type", "")
        assert len(gc_res.content) > 0

        # Test streaming original image
        orig_res = client.get(f"/api/v1/predictions/{pred_id}/image")
        assert orig_res.status_code == 200
        assert "image" in orig_res.headers.get("content-type", "")
        assert len(orig_res.content) > 0

        # Clean up test prediction to maintain clean state
        del_res = client.delete(f"/api/v1/predictions/{pred_id}")
        assert del_res.status_code == 200
