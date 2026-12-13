import io
import json
from pathlib import Path
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy.exc import IntegrityError

from app.main import app
from app.core.config import settings
from app.db.database import init_db, SessionLocal, get_db
from app.db.models import DiseaseInformation, Prediction
from app.db.seed import seed_disease_information
from app.services.disease_service import DiseaseService


@pytest.fixture(scope="module", autouse=True)
def prepare_database():
    init_db()
    with SessionLocal() as db:
        seed_disease_information(db)
    yield


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture
def db_session():
    with SessionLocal() as session:
        yield session


def get_sample_leaf_path() -> Path:
    sample_candidates = [
        Path("ml/data/raw/Tomato___Early_blight/sample_leaf_01.jpg"),
        Path("data/plantvillage/raw/Tomato___Early_blight/0012b9d2-2130-4a06-a834-b1f3af34f57e___RS_Erly.B 8389.JPG"),
        settings.PROJECT_ROOT / "artifacts" / "gradcam" / "examples" / "example_01_original.png",
        Path("artifacts/gradcam/examples/example_01_original.png"),
    ]
    for p in sample_candidates:
        if p.exists():
            return p
    if Path("data/plantvillage").exists():
        found = list(Path("data/plantvillage").rglob("*.JPG"))
        if found:
            return found[0]
        found_png = list(Path("data/plantvillage").rglob("*.png"))
        if found_png:
            return found_png[0]
    raise FileNotFoundError("No sample leaf image found in data/plantvillage or artifacts/gradcam/examples")


# 1. List diseases
def test_list_diseases(client):
    response = client.get("/api/v1/diseases")
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert isinstance(data["data"], list)
    assert len(data["data"]) == 38

    first = data["data"][0]
    assert "id" in first
    assert "model_class_name" in first
    assert "display_name" in first
    assert "plant_name" in first
    assert "disease_name" in first
    assert "is_healthy" in first
    assert "information_available" in first
    assert "symptoms" in first
    assert "general_management" in first
    assert "prevention" in first


# 2. Get disease by ID
def test_get_disease_by_id(client):
    list_res = client.get("/api/v1/diseases")
    assert list_res.status_code == 200
    records = list_res.json()["data"]
    target_id = records[0]["id"]
    target_class = records[0]["model_class_name"]

    response = client.get(f"/api/v1/diseases/{target_id}")
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["data"]["id"] == target_id
    assert data["data"]["model_class_name"] == target_class


# 3. Search by plant
def test_search_by_plant(client):
    response = client.get("/api/v1/diseases/lookup/search?plant=Tomato")
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["data"]["plant_name"] == "Tomato"

    # Also test dedicated endpoint /api/v1/diseases/plant/{plant_name}
    plant_list_res = client.get("/api/v1/diseases/plant/Tomato")
    assert plant_list_res.status_code == 200
    plant_data = plant_list_res.json()
    assert plant_data["success"] is True
    assert len(plant_data["data"]) > 0
    for item in plant_data["data"]:
        assert item["plant_name"].lower() == "tomato"


# 4. Search by disease
def test_search_by_disease(client):
    response = client.get("/api/v1/diseases/lookup/search?disease=Early%20Blight")
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["data"]["disease_name"] == "Early Blight"
    assert data["data"]["plant_name"] in ["Tomato", "Potato"]


# 5. Search by model class
def test_search_by_model_class(client):
    response = client.get("/api/v1/diseases/lookup/search?model_class=Tomato___Early_blight")
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["data"]["model_class_name"] == "Tomato___Early_blight"
    assert data["data"]["plant_name"] == "Tomato"
    assert data["data"]["disease_name"] == "Early Blight"

    # Also test dedicated endpoint /api/v1/diseases/class/{model_class_name}
    class_res = client.get("/api/v1/diseases/class/Tomato___Early_blight")
    assert class_res.status_code == 200
    class_data = class_res.json()
    assert class_data["success"] is True
    assert class_data["data"]["model_class_name"] == "Tomato___Early_blight"


# 6. Case-insensitive search
def test_case_insensitive_search(client):
    # Mixed case plant and disease
    response = client.get("/api/v1/diseases/lookup/search?plant=tOmAtO&disease=eArLy%20bLiGhT")
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["data"]["model_class_name"] == "Tomato___Early_blight"

    # Mixed case class lookup
    class_res = client.get("/api/v1/diseases/class/tomato___early_blight")
    assert class_res.status_code == 200
    class_data = class_res.json()
    assert class_data["data"]["model_class_name"] == "Tomato___Early_blight"


# 7. Healthy class handling
def test_healthy_class_handling(client):
    response = client.get("/api/v1/diseases/class/Tomato___healthy")
    assert response.status_code == 200
    data = response.json()["data"]

    assert data["is_healthy"] is True
    assert data["disease_name"] == "Healthy"
    assert data["information_available"] is True
    assert (
        "vigorous" in data["description"].lower()
        or "normal" in data["description"].lower()
        or "healthy" in data["description"].lower()
    )
    assert (
        "without" in data["symptoms"].lower()
        or "clean" in data["symptoms"].lower()
        or "no active disease" in data["symptoms"].lower()
    )
    # Confirm management encourages regular monitoring and sanitation rather than toxic cures
    assert "monitoring" in data["general_management"].lower() or "scout" in data["general_management"].lower()


# 8. Unavailable information handling
def test_unavailable_information_handling(client, db_session):
    test_class = "TestPlant___unavailable_fungus"
    # Ensure cleanup first
    existing = db_session.query(DiseaseInformation).filter_by(model_class_name=test_class).first()
    if existing:
        db_session.delete(existing)
        db_session.commit()

    record = DiseaseInformation(
        model_class_name=test_class,
        display_name="Test Plant Unavailable Fungus",
        plant_name="Test Plant",
        disease_name="Unavailable Fungus",
        is_healthy=False,
        information_available=False,
        description="Detailed disease information is not currently available for this class.",
        symptoms="Detailed symptom checklist not currently available.",
        general_management="Follow general sanitation and consult local agricultural extension services.",
        prevention="Rotate crops and inspect foliage routinely.",
        source="Educational fallback placeholder",
        source_url=None,
    )
    db_session.add(record)
    db_session.commit()

    try:
        res = client.get(f"/api/v1/diseases/class/{test_class}")
        assert res.status_code == 200
        data = res.json()["data"]
        assert data["information_available"] is False
        assert "not currently available" in data["description"]
    finally:
        db_session.delete(record)
        db_session.commit()


# 9. All 38 model classes mapped
def test_all_38_model_classes_mapped(client):
    classes_path = Path("artifacts/class_names.json")
    assert classes_path.exists(), "artifacts/class_names.json must exist"
    with open(classes_path, "r") as f:
        raw_json = json.load(f)

    class_names = raw_json["classes"] if isinstance(raw_json, dict) and "classes" in raw_json else raw_json
    assert len(class_names) == 38

    # Query all from API
    response = client.get("/api/v1/diseases")
    assert response.status_code == 200
    db_classes = {item["model_class_name"] for item in response.json()["data"]}

    for cls in class_names:
        assert cls in db_classes, f"Class '{cls}' must be mapped in disease database"

    # Check coverage summary endpoint
    cov_res = client.get("/api/v1/diseases/coverage")
    assert cov_res.status_code == 200
    cov = cov_res.json()["data"]
    assert cov["total_model_classes"] == 38
    assert cov["database_mappings"] == 38
    assert cov["healthy_classes"] == 12
    assert cov["detailed_disease_profiles"] == 26
    assert cov["information_unavailable"] == 0


# 10. Duplicate prevention
def test_duplicate_prevention(db_session):
    dup = DiseaseInformation(
        model_class_name="Tomato___Early_blight",
        display_name="Duplicate Tomato Early Blight",
        plant_name="Tomato",
        disease_name="Early Blight",
        is_healthy=False,
        information_available=True,
    )
    db_session.add(dup)
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()


# 11. Idempotent seeding
def test_idempotent_seeding(db_session):
    # Running seed multiple times must be non-destructive and produce zero duplicates
    summary1 = seed_disease_information(db_session)
    assert summary1 == 0  # Already seeded, 0 newly created/modified

    summary2 = seed_disease_information(db_session)
    assert summary2 == 0

    count = db_session.query(DiseaseInformation).count()
    assert count == 38


# 12. Prediction-to-disease lookup
@pytest.mark.skipif(
    not settings.get_resolved_path(settings.MODEL_PATH).exists(),
    reason="Requires trained model artifact artifacts/efficientnet_b0.keras (excluded from Git in CI)",
)
def test_prediction_to_disease_lookup(client):
    sample_img_path = get_sample_leaf_path()
    mime = "image/png" if sample_img_path.suffix.lower() == ".png" else "image/jpeg"
    with open(sample_img_path, "rb") as f:
        response = client.post(
            "/api/v1/predict",
            files={"image": (sample_img_path.name, f, mime)},
        )

    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    pred = data["data"]

    assert "predicted_class" in pred
    assert "display_name" in pred
    assert pred["display_name"] is not None
    assert "information_available" in pred
    assert pred["information_available"] is True
    assert "disease_information" in pred
    assert pred["disease_information"] is not None

    disease_info = pred["disease_information"]
    assert "plant_name" in disease_info
    assert "disease_name" in disease_info
    assert "symptoms" in disease_info
    assert "general_management" in disease_info or "management" in disease_info
    assert "prevention" in disease_info
    assert "source" in disease_info

    if "prediction_id" in pred:
        client.delete(f"/api/v1/predictions/{pred['prediction_id']}")


# 13. Invalid disease ID
def test_invalid_disease_id(client):
    response = client.get("/api/v1/diseases/999999")
    assert response.status_code == 404
    data = response.json()
    assert data["success"] is False
    assert "not found" in data["error"]["message"].lower()


# 14. Unknown model class
def test_unknown_model_class(client):
    response = client.get("/api/v1/diseases/class/NonExistentPlant___Fake_Disease")
    assert response.status_code == 404
    data = response.json()
    assert data["success"] is False
    assert "not found" in data["error"]["message"].lower()

    search_res = client.get("/api/v1/diseases/lookup/search?model_class=NonExistentPlant___Fake_Disease")
    assert search_res.status_code == 404
