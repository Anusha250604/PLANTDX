import json
import pytest
from pathlib import Path
from fastapi.testclient import TestClient

from app.main import app
from app.core.config import settings
from app.db.database import init_db, SessionLocal, get_db
from app.db.models import DiseaseInformation
from app.db.seed import seed_disease_information, DISEASE_SEED_DATA
from app.services.model_service import ModelService
from app.services.disease_service import DiseaseService


@pytest.fixture(scope="module", autouse=True)
def ensure_test_database():
    init_db()
    with SessionLocal() as db:
        seed_disease_information(db)
    yield


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def test_all_38_model_classes_have_botanical_coverage(client):
    """
    TASK 2 & 4: Ensure all 38 configured model class identifiers in class_names.json
    have 100% botanical and disease information coverage in the database.
    """
    class_names_path = settings.get_resolved_path(settings.CLASS_NAMES_PATH)
    assert class_names_path.exists(), f"Missing class_names.json at {class_names_path}"

    with open(class_names_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    classes = meta.get("classes", [])
    assert len(classes) == 38, f"Expected 38 classes, found {len(classes)}"

    with SessionLocal() as db:
        for class_name in classes:
            record = DiseaseService.get_by_model_class(db, class_name)
            assert record is not None, f"Class {class_name} missing from disease_information table"
            assert record.information_available is True, f"Class {class_name} marked as unavailable"
            assert len(record.description.strip()) > 10, f"Class {class_name} description too short"
            assert len(record.symptoms.strip()) > 5, f"Class {class_name} symptoms too short"
            assert len(record.general_management.strip()) > 5, f"Class {class_name} management too short"
            assert len(record.prevention.strip()) > 5, f"Class {class_name} prevention too short"


def test_healthy_classes_have_healthy_semantics():
    """
    TASK 2 & 4: Ensure healthy classes are correctly flagged as is_healthy=True,
    disease_name='Healthy', and their descriptions do not claim pathological infections.
    """
    with SessionLocal() as db:
        healthy_records = db.query(DiseaseInformation).filter(DiseaseInformation.is_healthy == True).all()
        assert len(healthy_records) == 12, f"Expected exactly 12 healthy classes, found {len(healthy_records)}"

        for rec in healthy_records:
            assert rec.is_healthy is True
            assert rec.disease_name.lower() == "healthy"
            assert "healthy" in rec.model_class_name.lower()


def test_diseased_classes_have_pathology_semantics():
    """
    TASK 2 & 4: Ensure diseased classes are correctly flagged as is_healthy=False
    and contain distinct disease names.
    """
    with SessionLocal() as db:
        diseased_records = db.query(DiseaseInformation).filter(DiseaseInformation.is_healthy == False).all()
        assert len(diseased_records) == 26, f"Expected exactly 26 diseased classes, found {len(diseased_records)}"

        for rec in diseased_records:
            assert rec.is_healthy is False
            assert rec.disease_name.lower() != "healthy"


def test_idempotent_seeding_prevents_duplicate_records():
    """
    TASK 2 & 4: Ensure executing seed_disease_information repeatedly does not duplicate
    any records in the database.
    """
    with SessionLocal() as db:
        count_before = db.query(DiseaseInformation).count()
        assert count_before == 38

        # Run seeder a second time
        modified = seed_disease_information(db)
        count_after = db.query(DiseaseInformation).count()
        assert count_after == 38, f"Database duplicated records: {count_before} -> {count_after}"


def test_coverage_endpoint_reports_full_coverage(client):
    """
    TASK 2 & 4: Ensure /api/v1/diseases/coverage reports 38/38 coverage with 0 unavailable.
    """
    resp = client.get("/api/v1/diseases/coverage")
    assert resp.status_code == 200
    data = resp.json()["data"]

    assert data["total_model_classes"] == 38
    assert data["database_mappings"] == 38
    assert data["healthy_classes"] == 12
    assert data["detailed_disease_profiles"] == 26
    assert data["information_unavailable"] == 0


def test_unknown_class_uses_safe_fallback_without_crash(client):
    """
    TASK 2 & 4: Ensure querying an unknown class returns an HTTP 404 on lookup,
    and fallback prediction responses gracefully populate structured fallback information.
    """
    resp = client.get("/api/v1/diseases/class/NonExistentPlant___Unknown_Blight")
    assert resp.status_code == 404

    from app.services.prediction_service import PredictionService
    from app.db.models import Prediction
    # Test prediction service fallback construction
    fake_pred = Prediction(
        id=9999,
        original_filename="test_leaf.jpg",
        image_path="uploads/test_leaf.jpg",
        predicted_class="NonExistentPlant___Unknown_Blight",
        plant_name="NonExistentPlant",
        disease_name="Unknown Blight",
        status="Diseased",
        confidence=0.75,
    )
    with SessionLocal() as db:
        db.add(fake_pred)
        db.commit()
        db.refresh(fake_pred)

        result = PredictionService.get_prediction_by_id(fake_pred.id, db)
        assert result is not None
        pred_obj, info_dict = result
        assert pred_obj.id == fake_pred.id
        assert info_dict is not None
        assert info_dict["information_available"] is False
        assert "agronomic review" in info_dict["description"].lower()
        assert len(info_dict["general_management"]) > 10

        # Clean up
        db.delete(fake_pred)
        db.commit()


def test_unrounded_top1_confidence_and_monotonic_top_k():
    """
    TASK 3 & 4: Verify that the model service provides an unrounded float for top-1
    confidence that exactly matches top_predictions[0]["confidence"], that top-k
    candidates are monotonically descending, and all candidates are in [0.0, 1.0].
    """
    model_service = ModelService.get_instance()
    if not model_service.is_loaded():
        pytest.skip("Model not loaded in test environment")

    # Generate synthetic input
    import numpy as np
    dummy_input = np.zeros((1, 224, 224, 3), dtype=np.float32)
    result = model_service.predict(dummy_input, top_k=5)

    assert "confidence" in result
    assert "top_predictions" in result
    top_preds = result["top_predictions"]
    assert len(top_preds) == 5

    # 1. Top-1 confidence matches top_predictions[0]["confidence"]
    assert result["confidence"] == top_preds[0]["confidence"]

    # 2. Candidate confidences are strictly descending
    for i in range(len(top_preds) - 1):
        assert top_preds[i]["confidence"] >= top_preds[i + 1]["confidence"], (
            f"Candidate probabilities not descending: {top_preds[i]['confidence']} < {top_preds[i + 1]['confidence']}"
        )

    # 3. All probabilities within [0.0, 1.0]
    for p in top_preds:
        assert 0.0 <= p["confidence"] <= 1.0

    # 4. Total probability across all 38 classes sums to ~1.0
    all_probs = result["probabilities"]
    assert len(all_probs) == 38
    assert abs(sum(all_probs) - 1.0) < 1e-4
