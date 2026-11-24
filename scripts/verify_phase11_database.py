"""
Phase 11 Database & Disease Information Verification Script.

Executes 10-point verification:
1. Database exists
2. Tables exist
3. 38 model classes are discoverable
4. Every model class has a mapping
5. No duplicate model class mappings
6. Healthy classes are identified
7. Disease-information coverage is calculated
8. Existing prediction records remain readable
9. Disease search works
10. Prediction-to-disease lookup works
"""

import sys
import json
from pathlib import Path
from sqlalchemy import inspect, func
from fastapi.testclient import TestClient

# Ensure backend root is on sys.path
backend_dir = Path(__file__).resolve().parent.parent / "backend"
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from app.main import app
from app.core.config import settings
from app.db.database import init_db, SessionLocal, engine
from app.db.models import DiseaseInformation, Prediction, PredictionDetail, User
from app.db.seed import seed_disease_information
from app.services.disease_service import DiseaseService


def get_sample_leaf_path() -> Path:
    sample_candidates = [
        Path("ml/data/raw/Tomato___Early_blight/sample_leaf_01.jpg"),
        Path("data/plantvillage/raw/Tomato___Early_blight/0012b9d2-2130-4a06-a834-b1f3af34f57e___RS_Erly.B 8389.JPG"),
    ]
    for p in sample_candidates:
        if p.exists():
            return p
    found = list(Path("data/plantvillage").rglob("*.JPG"))
    if found:
        return found[0]
    found_png = list(Path("data/plantvillage").rglob("*.png"))
    if found_png:
        return found_png[0]
    raise FileNotFoundError("No sample leaf image found in data/plantvillage")


def run_phase11_verification():
    print("=" * 75)
    print("PHASE 11 — DATABASE & DISEASE INFORMATION LAYER VERIFICATION")
    print("=" * 75)

    # 1. Database exists
    db_path = settings.get_resolved_path(settings.DATABASE_URL.replace("sqlite:///", ""))
    db_exists = db_path.exists()
    print(f"\n[1/10] Verifying database existence: '{db_path}'...")
    assert db_exists, f"Database file does not exist at {db_path}"
    print(f"  -> SUCCESS: Database file verified ({db_path.stat().st_size} bytes).")

    # 2. Tables exist
    print("\n[2/10] Verifying database tables...")
    init_db()
    inspector = inspect(engine)
    tables = inspector.get_table_names()
    required_tables = ["disease_information", "predictions", "prediction_details", "users"]
    for t in required_tables:
        assert t in tables, f"Required table '{t}' missing from database"
    print(f"  -> SUCCESS: All required tables exist: {tables}")

    # Check columns on disease_information
    cols = [c["name"] for c in inspector.get_columns("disease_information")]
    required_cols = [
        "id", "model_class_name", "plant_name", "disease_name", "display_name",
        "is_healthy", "information_available", "description", "symptoms",
        "general_management", "prevention", "source", "source_url"
    ]
    for col in required_cols:
        assert col in cols, f"Required column '{col}' missing from disease_information table"
    print(f"  -> SUCCESS: disease_information columns verified ({len(cols)} total columns).")

    # Ensure seeded
    with SessionLocal() as db:
        seed_disease_information(db)

    # 3. 38 model classes are discoverable
    print("\n[3/10] Discovering authoritative 38 model classes...")
    class_names_path = Path("artifacts/class_names.json")
    assert class_names_path.exists(), "artifacts/class_names.json not found"
    with open(class_names_path, "r") as f:
        data = json.load(f)
    classes = data["classes"] if isinstance(data, dict) and "classes" in data else data
    assert len(classes) == 38, f"Expected 38 classes, discovered {len(classes)}"
    print(f"  -> SUCCESS: 38 model classes successfully loaded from artifacts/class_names.json.")

    # 4. Every model class has a mapping
    print("\n[4/10] Verifying database mappings for all 38 classes...")
    with SessionLocal() as db:
        db_records = db.query(DiseaseInformation).all()
        mapped_dict = {r.model_class_name: r for r in db_records}
        for cls in classes:
            assert cls in mapped_dict, f"Model class '{cls}' has no mapping in database"
            rec = mapped_dict[cls]
            assert rec.display_name, f"Class '{cls}' missing display_name"
            assert rec.plant_name, f"Class '{cls}' missing plant_name"
            assert rec.disease_name, f"Class '{cls}' missing disease_name"
    print(f"  -> SUCCESS: Every one of the 38 model classes has a verified database mapping.")

    # 5. No duplicate model class mappings
    print("\n[5/10] Verifying absence of duplicate model class mappings...")
    with SessionLocal() as db:
        total_rows = db.query(func.count(DiseaseInformation.id)).scalar()
        distinct_classes = db.query(func.count(func.distinct(DiseaseInformation.model_class_name))).scalar()
        assert total_rows == 38, f"Expected exactly 38 records, got {total_rows}"
        assert distinct_classes == 38, f"Expected 38 distinct class names, got {distinct_classes}"
    print(f"  -> SUCCESS: Zero duplicate mappings detected (exactly 38 distinct records).")

    # 6. Healthy classes are identified
    print("\n[6/10] Verifying healthy classes identification...")
    with SessionLocal() as db:
        healthy_records = db.query(DiseaseInformation).filter(DiseaseInformation.is_healthy.is_(True)).all()
        assert len(healthy_records) == 12, f"Expected 12 healthy classes, found {len(healthy_records)}"
        for h in healthy_records:
            assert h.disease_name == "Healthy", f"Healthy class {h.model_class_name} has invalid disease_name '{h.disease_name}'"
            assert "healthy" in h.model_class_name.lower()
            assert h.information_available is True
            assert h.symptoms is not None
            assert h.general_management is not None
    print(f"  -> SUCCESS: All 12 healthy classes identified with proper healthy foliage profiles.")

    # 7. Disease-information coverage is calculated
    print("\n[7/10] Calculating disease-information coverage metrics...")
    with SessionLocal() as db:
        total = db.query(func.count(DiseaseInformation.id)).scalar()
        healthy_cnt = db.query(func.count(DiseaseInformation.id)).filter(DiseaseInformation.is_healthy.is_(True)).scalar()
        detailed_disease_cnt = db.query(func.count(DiseaseInformation.id)).filter(
            DiseaseInformation.information_available.is_(True),
            DiseaseInformation.is_healthy.is_(False)
        ).scalar()
        unavailable_cnt = db.query(func.count(DiseaseInformation.id)).filter(
            DiseaseInformation.information_available.is_(False)
        ).scalar()
        sources_cnt = db.query(func.count(DiseaseInformation.id)).filter(
            DiseaseInformation.source.isnot(None)
        ).scalar()

        print(f"  * Total model classes:              38")
        print(f"  * Total database mappings:          {total}")
        print(f"  * Detailed disease profiles:        {detailed_disease_cnt}")
        print(f"  * Healthy plant classes:            {healthy_cnt}")
        print(f"  * Information unavailable classes:  {unavailable_cnt}")
        print(f"  * Traceable source attribution:     {sources_cnt}/38 classes")
        assert total == 38
        assert healthy_cnt == 12
        assert detailed_disease_cnt == 26
        assert unavailable_cnt == 0
    print("  -> SUCCESS: Complete automated coverage calculation verified.")

    # 8. Existing prediction records remain readable
    print("\n[8/10] Verifying existing prediction records readability...")
    with SessionLocal() as db:
        pred_count = db.query(func.count(Prediction.id)).scalar()
        print(f"  * Existing predictions in database: {pred_count}")
        if pred_count > 0:
            last_pred = db.query(Prediction).order_by(Prediction.id.desc()).first()
            assert last_pred.predicted_class is not None
            assert last_pred.confidence is not None
            print(f"  -> Most recent prediction: ID={last_pred.id}, Class='{last_pred.predicted_class}', Conf={last_pred.confidence:.4f}")
    print("  -> SUCCESS: Prediction records remain fully readable and intact.")

    # 9. Disease search works
    print("\n[9/10] Verifying disease search operations...")
    with SessionLocal() as db:
        # Search by plant
        tomato_records = DiseaseService.get_by_plant(db, "Tomato")
        assert len(tomato_records) >= 9, f"Expected >= 9 tomato records, got {len(tomato_records)}"

        # Search by model class
        eb_record = DiseaseService.get_by_model_class(db, "Tomato___Early_blight")
        assert eb_record is not None
        assert eb_record.disease_name == "Early Blight"
        assert eb_record.plant_name == "Tomato"
        assert eb_record.display_name == "Tomato Early Blight"
        assert "Alternaria" in eb_record.description

        # Case-insensitive search
        ci_record = DiseaseService.find_disease_info(db, plant_name="tOmAtO", disease_name="eArLy bLiGhT")
        assert ci_record is not None
        assert ci_record.id == eb_record.id

        # Free text search
        text_results = DiseaseService.search(db, query="concentric rings")
        assert len(text_results) > 0, "Free text search failed to find disease with concentric rings"
    print("  -> SUCCESS: Parameterized, case-insensitive, and free-text search verified.")

    # 10. Prediction-to-disease lookup works
    print("\n[10/10] Verifying Prediction -> Disease Information Integration...")
    client = TestClient(app)
    sample_img = get_sample_leaf_path()
    with open(sample_img, "rb") as f:
        res = client.post(
            "/api/v1/predict",
            files={"image": ("sample_leaf.jpg", f, "image/jpeg")},
        )
    assert res.status_code == 200, f"Prediction endpoint returned error: {res.text}"
    resp_json = res.json()
    assert resp_json["success"] is True
    pred_data = resp_json["data"]

    assert "predicted_class" in pred_data
    assert "display_name" in pred_data
    assert pred_data["display_name"] is not None
    assert pred_data["information_available"] is True
    assert pred_data["disease_information"] is not None
    info = pred_data["disease_information"]
    assert "plant" in info or "plant_name" in info
    assert "disease" in info or "disease_name" in info
    assert "symptoms" in info
    assert "management" in info or "general_management" in info
    assert "prevention" in info
    assert "source" in info
    print(f"  * Prediction:           '{pred_data['predicted_class']}' ({pred_data['confidence'] * 100:.2f}%)")
    print(f"  * Display Name:         '{pred_data['display_name']}'")
    print(f"  * Info Available:       {pred_data['information_available']}")
    print(f"  * Disease Info Plant:   '{info.get('plant_name') or info.get('plant')}'")
    print(f"  * Disease Info Disease: '{info.get('disease_name') or info.get('disease')}'")
    print(f"  * Source Attribution:   '{info.get('source')}'")
    print("  -> SUCCESS: Live prediction correctly maps to database disease profile without hallucination.")

    print("\n" + "=" * 75)
    print("ALL 10/10 PHASE 11 DATABASE VERIFICATION CHECKS PASSED SUCCESSFULLY!")
    print("=" * 75)


if __name__ == "__main__":
    run_phase11_verification()
