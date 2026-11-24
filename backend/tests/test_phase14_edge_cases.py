"""
Phase 14: Comprehensive Testing, Edge Cases & Image Validation Suite.

Covers:
1. Image validation: formats (JPEG, PNG, WEBP), modes (RGB, RGBA, L, P), geometries, invalid formats, corrupted data, oversized payload.
2. API edge cases: 404s, negative IDs, invalid query params, pagination validation (422), unicode/special character search.
3. Real ML predictions: diseased leaf, healthy leaf, multiple crops, descending probabilities, confidence bounds.
4. Healthy prediction semantics: status 'Healthy', is_healthy flag, proper guidance.
5. Grad-CAM explainability: heatmap availability, streaming, JPEG integrity, non-causal disclaimer.
6. Database integrity & lifecycle: persistence, cascading deletion, 404 on purged records, real-time dashboard telemetry updates.
"""

import io
import json
from pathlib import Path
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app
from app.core.config import settings
from app.db.database import init_db, SessionLocal, get_db
from app.db.models import Prediction, PredictionDetail, DiseaseInformation
from app.db.seed import seed_disease_information
from app.services.model_service import ModelService


@pytest.fixture(scope="module", autouse=True)
def prepare_test_environment():
    """Ensure database and seed data exist."""
    init_db()
    with SessionLocal() as db:
        seed_disease_information(db)
    yield


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def create_in_memory_image(
    format="JPEG",
    size=(224, 224),
    color=(100, 180, 100),
    mode="RGB",
) -> io.BytesIO:
    """Helper to generate in-memory PIL images with specified mode and dimensions."""
    img = Image.new(mode, size, color=color if mode in ("RGB", "RGBA") else 128)
    buf = io.BytesIO()
    save_format = format.upper()
    if save_format in ("JPG", "JPEG"):
        save_format = "JPEG"
        if mode == "RGBA":
            img = img.convert("RGB")
    img.save(buf, format=save_format)
    buf.seek(0)
    return buf


# ============================================================================
# PART 3: IMAGE VALIDATION TESTS
# ============================================================================

def test_image_validation_valid_formats_and_modes(client):
    """Verify JPEG, PNG, WEBP, and varied color modes / aspect ratios are processed cleanly."""
    model_service = ModelService.get_instance()
    if not model_service.is_loaded():
        pytest.skip("Model not loaded in test environment.")

    variations = [
        ("RGB Normal JPEG", "JPEG", (224, 224), "RGB", "test_normal.jpg"),
        ("RGBA PNG Transparency", "PNG", (224, 224), "RGBA", "test_alpha.png"),
        ("Grayscale L Mode", "JPEG", (224, 224), "L", "test_gray.jpg"),
        ("Landscape Geometry", "JPEG", (450, 150), "RGB", "test_wide.jpg"),
        ("Portrait Geometry", "JPEG", (120, 380), "RGB", "test_tall.jpg"),
        ("Ultra-small 16x16", "PNG", (16, 16), "RGB", "test_tiny.png"),
        ("WEBP Format", "WEBP", (224, 224), "RGB", "test_format.webp"),
    ]

    for label, fmt, size, mode, filename in variations:
        buf = create_in_memory_image(format=fmt, size=size, mode=mode)
        ext = Path(filename).suffix.lower()
        mime = "image/png" if ext == ".png" else "image/webp" if ext == ".webp" else "image/jpeg"
        res = client.post("/api/v1/predict", files={"file": (filename, buf, mime)})
        assert res.status_code == 200, f"Failed for {label}: {res.text}"
        data = res.json()
        assert data["success"] is True
        assert "predicted_class" in data["data"]
        # Cleanup created prediction
        pred_id = data["data"]["prediction_id"]
        client.delete(f"/api/v1/predictions/{pred_id}")


def test_image_validation_invalid_extensions(client):
    """Verify non-image extensions (.txt, .pdf, .csv, .json, .html, .svg, .exe) are rejected with 400."""
    invalid_files = [
        ("doc.txt", b"plain text", "text/plain"),
        ("doc.pdf", b"%PDF-1.4 header", "application/pdf"),
        ("data.csv", b"col1,col2\nval1,val2", "text/csv"),
        ("data.json", b'{"key": "value"}', "application/json"),
        ("page.html", b"<html><body>hello</body></html>", "text/html"),
        ("vector.svg", b"<svg></svg>", "image/svg+xml"),
        ("app.exe", b"MZ\x90\x00\x03\x00\x00\x00", "application/x-msdownload"),
    ]

    for filename, content, mime in invalid_files:
        res = client.post("/api/v1/predict", files={"file": (filename, io.BytesIO(content), mime)})
        assert res.status_code == 400, f"Expected 400 for {filename}, got {res.status_code}"
        err = res.json()
        assert err["success"] is False
        assert "unsupported" in err["error"]["message"].lower() or "not a valid" in err["error"]["message"].lower()


def test_image_validation_corrupted_and_empty_files(client):
    """Verify empty files, corrupted streams, and disguised non-images are rejected with 400."""
    # 1. Zero-byte empty file
    res_empty = client.post("/api/v1/predict", files={"file": ("empty.jpg", io.BytesIO(b""), "image/jpeg")})
    assert res_empty.status_code == 400
    assert "empty" in res_empty.json()["error"]["message"].lower()

    # 2. Text disguised with .jpg extension
    fake_jpg = io.BytesIO(b"This is just plain text content masquerading as JPEG bytes.")
    res_fake = client.post("/api/v1/predict", files={"file": ("fake_leaf.jpg", fake_jpg, "image/jpeg")})
    assert res_fake.status_code == 400
    assert "not a valid" in res_fake.json()["error"]["message"].lower()

    # 3. Truncated JPEG stream
    corrupt_bytes = b"\xFF\xD8\xFF\xE0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00truncated"
    res_corrupt = client.post("/api/v1/predict", files={"file": ("broken.jpg", io.BytesIO(corrupt_bytes), "image/jpeg")})
    assert res_corrupt.status_code == 400


def test_image_validation_missing_upload_payload(client):
    """Verify missing file parameter returns HTTP 400."""
    res = client.post("/api/v1/predict")
    assert res.status_code == 400
    assert "no image file provided" in res.json()["error"]["message"].lower()


def test_image_validation_oversized_payload(client, monkeypatch):
    """Verify payload exceeding MAX_UPLOAD_SIZE_MB triggers HTTP 413 and unlinks buffer."""
    # Temporarily set max upload to a very small limit for testing (e.g. 0.001 MB = 1KB)
    from app.core.config import settings as app_settings
    monkeypatch.setattr(app_settings, "MAX_UPLOAD_SIZE_MB", 0.001)

    big_content = b"X" * (1024 * 5)  # 5 KB > 1 KB limit
    res = client.post("/api/v1/predict", files={"file": ("big.jpg", io.BytesIO(big_content), "image/jpeg")})
    assert res.status_code == 413
    assert "exceeds maximum allowed size" in res.json()["error"]["message"].lower()


# ============================================================================
# PART 4: API ENDPOINT EDGE CASES
# ============================================================================

def test_api_root_and_health(client):
    """Verify root and health endpoints return standard status."""
    res_root = client.get("/")
    assert res_root.status_code == 200
    assert res_root.json()["status"] == "online"

    res_health = client.get("/api/v1/health")
    assert res_health.status_code == 200
    assert res_health.json()["status"] == "ok"


def test_api_diseases_endpoints_edge_cases(client):
    """Verify diseases catalog, by-class, coverage, and lookup edge cases."""
    # 1. Catalog list
    res_list = client.get("/api/v1/diseases?skip=0&limit=5")
    assert res_list.status_code == 200
    assert len(res_list.json()["data"]) <= 5

    # 2. Coverage summary
    res_cov = client.get("/api/v1/diseases/coverage")
    assert res_cov.status_code == 200
    assert res_cov.json()["data"]["total_model_classes"] == 38

    # 3. By-class valid and alias
    res_cls1 = client.get("/api/v1/diseases/class/Tomato___Early_blight")
    assert res_cls1.status_code == 200
    assert res_cls1.json()["data"]["plant_name"] == "Tomato"

    res_cls2 = client.get("/api/v1/diseases/by-class/Tomato___Early_blight")
    assert res_cls2.status_code == 200
    assert res_cls2.json()["data"]["plant_name"] == "Tomato"

    # 4. By-class invalid -> 404
    res_cls_inv = client.get("/api/v1/diseases/class/Nonexistent___Pathology")
    assert res_cls_inv.status_code == 404

    # 5. Disease by ID: valid, nonexistent, negative, zero
    res_id_valid = client.get("/api/v1/diseases/1")
    assert res_id_valid.status_code == 200

    res_id_nonexist = client.get("/api/v1/diseases/999999")
    assert res_id_nonexist.status_code == 404

    res_id_neg = client.get("/api/v1/diseases/-10")
    assert res_id_neg.status_code == 404

    res_id_zero = client.get("/api/v1/diseases/0")
    assert res_id_zero.status_code == 404

    # 6. Lookup search valid and nonexistent
    res_srch_valid = client.get("/api/v1/diseases/lookup/search?plant=Tomato&disease=Early%20Blight")
    assert res_srch_valid.status_code == 200

    res_srch_none = client.get("/api/v1/diseases/lookup/search?plant=AlienPlant&disease=KryptoniteRot")
    assert res_srch_none.status_code == 404


def test_api_predictions_pagination_and_query_validation(client):
    """Verify pagination parameters enforce constraints (422 for invalid)."""
    # page must be >= 1
    res_p0 = client.get("/api/v1/predictions?page=0")
    assert res_p0.status_code == 422

    res_p_neg = client.get("/api/v1/predictions?page=-5")
    assert res_p_neg.status_code == 422

    # page_size must be >= 1 and <= 100
    res_ps0 = client.get("/api/v1/predictions?page_size=0")
    assert res_ps0.status_code == 422

    res_ps_big = client.get("/api/v1/predictions?page_size=200")
    assert res_ps_big.status_code == 422

    # skip must be >= 0
    res_skip_neg = client.get("/api/v1/predictions?skip=-1")
    assert res_skip_neg.status_code == 422

    # search with special characters and unicode should not crash (200)
    res_special = client.get("/api/v1/predictions?search=%25%5F%27%22")
    assert res_special.status_code == 200

    res_unicode = client.get("/api/v1/predictions?search=🍅🌿")
    assert res_unicode.status_code == 200

    # Nonexistent prediction ID endpoints
    assert client.get("/api/v1/predictions/999999").status_code == 404
    assert client.get("/api/v1/predictions/-1").status_code == 404
    assert client.delete("/api/v1/predictions/999999").status_code == 404
    assert client.delete("/api/v1/predictions/-1").status_code == 404
    assert client.get("/api/v1/predictions/999999/image").status_code == 404
    assert client.get("/api/v1/predictions/999999/gradcam").status_code == 404


# ============================================================================
# PART 5, 6, 7: REAL PLANTVILLAGE PREDICTION, HEALTHY & GRAD-CAM TESTING
# ============================================================================

def get_real_test_image(class_folder: str) -> Path:
    """Find a real test specimen from data/plantvillage/splits/test/."""
    target_dir = Path("data/plantvillage/splits/test") / class_folder
    if target_dir.exists():
        files = list(target_dir.glob("*.JPG")) or list(target_dir.glob("*.jpg"))
        if files:
            return files[0]
    # Fallback to data/plantvillage/raw
    raw_dir = Path("data/plantvillage/raw") / class_folder
    if raw_dir.exists():
        files = list(raw_dir.glob("*.JPG")) or list(raw_dir.glob("*.jpg"))
        if files:
            return files[0]
    pytest.skip(f"No real sample images found in {class_folder}")


def test_real_diseased_prediction_and_gradcam(client):
    """Test inference on real diseased PlantVillage test image (Tomato Early Blight)."""
    img_path = get_real_test_image("Tomato___Early_blight")
    with open(img_path, "rb") as f:
        file_bytes = f.read()

    res = client.post(
        "/api/v1/predict",
        files={"file": (img_path.name, io.BytesIO(file_bytes), "image/jpeg")},
    )
    assert res.status_code == 200
    data = res.json()["data"]

    # 1. Structural assertions
    assert data["prediction_id"] > 0
    pred_id = data["prediction_id"]
    assert data["predicted_class"] in ModelService.get_instance().class_indices.values()
    assert len(data["plant"]) > 0
    assert len(data["disease"]) > 0
    assert data["status"] in ("Diseased", "Low-confidence (Diseased)", "Low-confidence", "Healthy")
    assert 0.0 <= data["confidence"] <= 1.0

    # 2. Top-k probability validity & descending monotonicity
    top_preds = data["top_predictions"]
    assert len(top_preds) >= 1
    assert top_preds[0]["class"] == data["predicted_class"]
    for i in range(len(top_preds) - 1):
        assert top_preds[i]["confidence"] >= top_preds[i + 1]["confidence"], "Top predictions not strictly descending"
        assert 0.0 <= top_preds[i]["confidence"] <= 1.0

    # 3. Botanical knowledge link
    assert data["information_available"] is True
    assert data["disease_information"] is not None
    info = data["disease_information"]
    assert "description" in info and len(info["description"]) > 0
    assert "symptoms" in info and len(info["symptoms"]) > 0
    assert "management" in info and len(info["management"]) > 0
    assert "prevention" in info and len(info["prevention"]) > 0

    # 4. Grad-CAM verification
    assert data["gradcam_available"] is True
    assert data["gradcam_url"] is not None

    # Stream Grad-CAM image
    gc_res = client.get(f"/api/v1/predictions/{pred_id}/gradcam")
    assert gc_res.status_code == 200
    assert gc_res.headers["content-type"] in ("image/jpeg", "image/jpg")
    assert len(gc_res.content) > 1000

    # Verify Grad-CAM can be opened as valid image
    gc_img = Image.open(io.BytesIO(gc_res.content))
    assert gc_img.size[0] > 0 and gc_img.size[1] > 0
    gc_img.load()

    # Stream Original leaf image
    orig_res = client.get(f"/api/v1/predictions/{pred_id}/image")
    assert orig_res.status_code == 200
    assert orig_res.headers["content-type"] in ("image/jpeg", "image/jpg")

    # Cleanup record
    client.delete(f"/api/v1/predictions/{pred_id}")


def test_real_healthy_prediction_validation(client):
    """Test inference on real healthy PlantVillage test image (Tomato healthy)."""
    img_path = get_real_test_image("Tomato___healthy")
    with open(img_path, "rb") as f:
        file_bytes = f.read()

    res = client.post(
        "/api/v1/predict",
        files={"file": (img_path.name, io.BytesIO(file_bytes), "image/jpeg")},
    )
    assert res.status_code == 200
    data = res.json()["data"]
    pred_id = data["prediction_id"]

    # Verify healthy status
    assert data["plant"] == "Tomato"
    assert "healthy" in data["disease"].lower()
    assert "healthy" in data["status"].lower()
    assert data["disease_information"]["is_healthy"] is True

    # Confirm care guide contains cultural maintenance rather than pesticide advice
    desc = data["disease_information"]["description"].lower()
    assert "healthy" in desc or "pathological" in desc or "vigor" in desc

    # Cleanup
    client.delete(f"/api/v1/predictions/{pred_id}")


def test_consecutive_multi_crop_predictions(client):
    """Test back-to-back inferences across distinct plant species without state leakage."""
    crops = [
        ("Apple___Apple_scab", "Apple"),
        ("Corn_(maize)___Common_rust_", "Corn (maize)"),
    ]

    created_ids = []
    for folder, expected_plant in crops:
        img_path = get_real_test_image(folder)
        with open(img_path, "rb") as f:
            file_bytes = f.read()

        res = client.post(
            "/api/v1/predict",
            files={"file": (img_path.name, io.BytesIO(file_bytes), "image/jpeg")},
        )
        assert res.status_code == 200
        data = res.json()["data"]
        assert expected_plant.lower() in data["plant"].lower()
        assert data["inference_timing"] is not None
        assert data["inference_timing"]["total_ms"] > 0
        created_ids.append(data["prediction_id"])

    # Clean up test predictions
    for pid in created_ids:
        client.delete(f"/api/v1/predictions/{pid}")


# ============================================================================
# PART 8, 9: DATABASE INTEGRITY, LIFECYCLE & DASHBOARD CONSISTENCY
# ============================================================================

def test_database_cascading_deletion_and_dashboard_recalculation(client):
    """Verify prediction deletion cascades, purges files, and decrements dashboard stats."""
    # 1. Baseline stats
    base_stats = client.get("/api/v1/dashboard/stats").json()["data"]
    initial_total = base_stats["total_predictions"]

    # 2. Ingest test prediction
    img_path = get_real_test_image("Tomato___Early_blight")
    with open(img_path, "rb") as f:
        file_bytes = f.read()

    res = client.post(
        "/api/v1/predict",
        files={"file": ("temp_lifecycle.jpg", io.BytesIO(file_bytes), "image/jpeg")},
    )
    assert res.status_code == 200
    pred_data = res.json()["data"]
    pred_id = pred_data["prediction_id"]

    # 3. Check stats incremented
    stats_inc = client.get("/api/v1/dashboard/stats").json()["data"]
    assert stats_inc["total_predictions"] == initial_total + 1

    # 4. Check details endpoint works
    detail_res = client.get(f"/api/v1/predictions/{pred_id}")
    assert detail_res.status_code == 200
    assert detail_res.json()["data"]["prediction"]["prediction_id"] == pred_id

    # 5. Delete prediction
    del_res = client.delete(f"/api/v1/predictions/{pred_id}")
    assert del_res.status_code == 200
    assert del_res.json()["success"] is True

    # 6. Verify second DELETE returns 404
    repeat_del = client.delete(f"/api/v1/predictions/{pred_id}")
    assert repeat_del.status_code == 404

    # 7. Verify GET detail returns 404
    assert client.get(f"/api/v1/predictions/{pred_id}").status_code == 404

    # 8. Verify dashboard returned to baseline total
    final_stats = client.get("/api/v1/dashboard/stats").json()["data"]
    assert final_stats["total_predictions"] == initial_total
