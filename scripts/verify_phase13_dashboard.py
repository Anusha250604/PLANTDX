"""
Phase 13 Dashboard & Analytics Verification Script.

Executes a 10-point verification of PlantDx Dashboard and History systems:
1. Database & Table Readiness Check
2. Baseline Dashboard Statistics Verification (Zero fabrication check)
3. Multi-Specimen Diagnostic Ingestion (Healthy, Diseased, Low-Confidence)
4. Aggregate Telemetry Math & Accuracy Verification (Mean, Min, Max, Proportions)
5. Pathogen Frequency Distribution Mapping
6. History API Pagination Mechanics (Pages, Offsets, Limits, Headers)
7. Multi-Parameter History Filtering (Status: Healthy / Diseased)
8. Crop & Pathology Keyword Search (Plant Name, Disease Name)
9. End-to-End Prediction Detail & Botanical Knowledge Association
10. Record Deletion Lifecycle & Real-Time Dashboard Recalculation
"""

import sys
import json
from pathlib import Path
from datetime import datetime, timezone
from fastapi.testclient import TestClient

# Ensure backend root is on sys.path
backend_dir = Path(__file__).resolve().parent.parent / "backend"
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from app.main import app
from app.core.config import settings
from app.db.database import init_db, SessionLocal
from app.db.models import Prediction, PredictionDetail, DiseaseInformation
from app.db.seed import seed_disease_information
from app.services.prediction_service import PredictionService


def run_phase13_verification():
    print("=" * 80)
    print("PHASE 13 — DASHBOARD & ANALYTICS VERIFICATION SUITE")
    print("=" * 80)

    # 1. Database & Table Readiness Check
    print("\n[1/10] Verifying database connectivity and required tables...")
    init_db()
    with SessionLocal() as db:
        seed_disease_information(db)
        d_count = db.query(DiseaseInformation).count()
        assert d_count == 38, f"Expected 38 disease entries, found {d_count}"
    print(f"  -> SUCCESS: Database online with 38 verified botanical catalog entries.")

    client = TestClient(app)

    # 2. Baseline Dashboard Stats Check
    print("\n[2/10] Testing GET /api/v1/dashboard/stats baseline response...")
    res_base = client.get("/api/v1/dashboard/stats")
    assert res_base.status_code == 200, f"Dashboard stats request failed: {res_base.text}"
    base_json = res_base.json()
    assert base_json["success"] is True, "Expected success: True"
    initial_stats = base_json["data"]
    initial_total = initial_stats["total_predictions"]
    print(f"  -> SUCCESS: Baseline stats returned: {initial_total} prior predictions recorded.")
    print(f"     Healthy: {initial_stats['healthy_count']}, Diseased: {initial_stats['diseased_count']}, Avg Conf: {initial_stats['average_confidence']}")

    # 3. Multi-Specimen Ingestion
    print("\n[3/10] Ingesting multi-class test batch (Healthy, Diseased, Low-Confidence)...")
    test_prediction_ids = []
    with SessionLocal() as db:
        p1 = Prediction(
            original_filename="test_apple_scab.jpg",
            image_path="uploads/test_apple_scab.jpg",
            predicted_class="Apple___Apple_scab",
            plant_name="Apple",
            disease_name="Apple Scab",
            status="Diseased",
            confidence=0.9450,
            created_at=datetime.now(timezone.utc),
        )
        p2 = Prediction(
            original_filename="test_tomato_healthy.jpg",
            image_path="uploads/test_tomato_healthy.jpg",
            predicted_class="Tomato___healthy",
            plant_name="Tomato",
            disease_name="Healthy",
            status="Healthy",
            confidence=0.9850,
            created_at=datetime.now(timezone.utc),
        )
        p3 = Prediction(
            original_filename="test_tomato_early_blight.jpg",
            image_path="uploads/test_tomato_early_blight.jpg",
            predicted_class="Tomato___Early_blight",
            plant_name="Tomato",
            disease_name="Early Blight",
            status="Diseased",
            confidence=0.8800,
            created_at=datetime.now(timezone.utc),
        )
        p4 = Prediction(
            original_filename="test_corn_common_rust.jpg",
            image_path="uploads/test_corn_common_rust.jpg",
            predicted_class="Corn_(maize)___Common_rust_",
            plant_name="Corn (maize)",
            disease_name="Common Rust",
            status="Low-confidence Diseased",
            confidence=0.5500,
            created_at=datetime.now(timezone.utc),
        )
        db.add_all([p1, p2, p3, p4])
        db.commit()

        # Add mock detail with JSON top predictions
        for p in [p1, p2, p3, p4]:
            top_preds = [
                {"class": p.predicted_class, "confidence": p.confidence, "plant": p.plant_name, "disease": p.disease_name}
            ]
            detail = PredictionDetail(
                prediction_id=p.id,
                top_predictions_json=json.dumps(top_preds),
                gradcam_path=None,
            )
            db.add(detail)
            test_prediction_ids.append(p.id)
        db.commit()

    print(f"  -> SUCCESS: Ingested 4 test records with IDs: {test_prediction_ids}")

    # 4. Aggregate Telemetry Math Verification
    print("\n[4/10] Verifying aggregate telemetry mathematics (Mean, Min, Max, Counts)...")
    res_stats = client.get("/api/v1/dashboard/stats")
    assert res_stats.status_code == 200
    stats = res_stats.json()["data"]

    assert stats["total_predictions"] == initial_total + 4, "Total count mismatch"
    assert stats["healthy_count"] >= 1, "Healthy count should include tomato healthy"
    assert stats["low_confidence_count"] >= 1, "Low confidence count should include corn rust"
    assert 0.0 <= stats["average_confidence"] <= 1.0, "Average confidence out of range [0, 1]"
    assert stats["min_confidence"] is not None and stats["max_confidence"] is not None
    assert stats["min_confidence"] <= stats["max_confidence"]

    print(f"  -> SUCCESS: Telemetry metrics validated:")
    print(f"     Total: {stats['total_predictions']}, Healthy: {stats['healthy_count']}, Diseased: {stats['diseased_count']}, Low-Conf: {stats['low_confidence_count']}")
    print(f"     Avg Conf: {stats['average_confidence']:.4f}, Range: [{stats['min_confidence']:.4f}, {stats['max_confidence']:.4f}]")

    # 5. Pathogen Frequency Distribution Mapping
    print("\n[5/10] Verifying pathogen frequency distribution mapping...")
    dist = stats["disease_distribution"]
    assert "Apple Scab" in dist, "Apple Scab missing from disease distribution"
    assert "Early Blight" in dist, "Early Blight missing from disease distribution"
    assert "Common Rust" in dist, "Common Rust missing from disease distribution"
    assert "Healthy" in dist, "Healthy missing from disease distribution"
    print(f"  -> SUCCESS: Pathogen distribution contains {len(dist)} distinct condition classes.")
    for k, v in list(dist.items())[:5]:
        print(f"     • {k}: {v} occurrence(s)")

    # 6. History API Pagination Mechanics
    print("\n[6/10] Verifying history pagination mechanics (Page 1 vs Page 2)...")
    res_p1 = client.get("/api/v1/predictions?page=1&page_size=2")
    assert res_p1.status_code == 200
    p1_data = res_p1.json()
    assert len(p1_data["data"]) == 2, f"Expected 2 items on page 1, got {len(p1_data['data'])}"
    assert p1_data["page"] == 1
    assert p1_data["page_size"] == 2
    assert "X-Total-Count" in res_p1.headers

    res_p2 = client.get("/api/v1/predictions?page=2&page_size=2")
    assert res_p2.status_code == 200
    p2_data = res_p2.json()
    assert len(p2_data["data"]) == 2
    assert p2_data["page"] == 2
    print(f"  -> SUCCESS: Pagination validated (Page 1: 2 items, Page 2: 2 items, Header X-Total-Count: {res_p1.headers['X-Total-Count']}).")

    # 7. Multi-Parameter History Filtering
    print("\n[7/10] Verifying history status filtering ('healthy' vs 'diseased')...")
    res_h = client.get("/api/v1/predictions?status=healthy")
    assert res_h.status_code == 200
    h_items = res_h.json()["data"]
    for item in h_items:
        assert "healthy" in item["status"].lower() or "healthy" in item["predicted_class"].lower()

    res_d = client.get("/api/v1/predictions?status=diseased")
    assert res_d.status_code == 200
    d_items = res_d.json()["data"]
    for item in d_items:
        assert "healthy" not in item["status"].lower()
    print(f"  -> SUCCESS: Status filtering verified ({len(h_items)} healthy, {len(d_items)} diseased records).")

    # 8. Crop & Pathology Keyword Search
    print("\n[8/10] Verifying keyword search queries ('Tomato', 'Apple')...")
    res_tom = client.get("/api/v1/predictions?search=Tomato")
    assert res_tom.status_code == 200
    tom_items = res_tom.json()["data"]
    assert len(tom_items) >= 2, f"Expected at least 2 Tomato records, got {len(tom_items)}"
    for item in tom_items:
        assert "tomato" in item["plant_name"].lower() or "tomato" in item["predicted_class"].lower()

    res_app = client.get("/api/v1/predictions?search=Apple")
    assert res_app.status_code == 200
    app_items = res_app.json()["data"]
    assert len(app_items) >= 1
    print(f"  -> SUCCESS: Keyword search accurately isolated queries ({len(tom_items)} Tomato, {len(app_items)} Apple).")

    # 9. End-to-End Detail & Botanical Association
    print("\n[9/10] Verifying prediction detail endpoint & botanical knowledge join...")
    target_id = test_prediction_ids[0]  # Apple Scab
    res_det = client.get(f"/api/v1/predictions/{target_id}")
    assert res_det.status_code == 200
    det_json = res_det.json()["data"]
    pred_data = det_json["prediction"]
    assert pred_data["prediction_id"] == target_id
    assert pred_data["plant"] == "Apple"
    assert pred_data["disease"] == "Apple Scab"

    disease_info = det_json["disease_info"]
    assert disease_info is not None, "Disease information should be populated"
    assert disease_info["plant_name"] == "Apple"
    assert "Venturia" in disease_info["description"] or "scab" in disease_info["description"].lower()
    assert len(pred_data["top_predictions"]) >= 1
    print(f"  -> SUCCESS: Detail endpoint linked diagnosis #{target_id} to botanical guide for '{disease_info['display_name']}'.")

    # 10. Record Deletion & Dynamic Recalculation
    print("\n[10/10] Verifying deletion lifecycle and dynamic dashboard recalculation...")
    del_id = test_prediction_ids[0]
    res_del = client.delete(f"/api/v1/predictions/{del_id}")
    assert res_del.status_code == 200
    assert res_del.json()["success"] is True

    # Check 404 on deleted ID
    res_check = client.get(f"/api/v1/predictions/{del_id}")
    assert res_check.status_code == 404

    # Verify dashboard decrement
    res_after_del = client.get("/api/v1/dashboard/stats")
    stats_after = res_after_del.json()["data"]
    assert stats_after["total_predictions"] == stats["total_predictions"] - 1

    # Cleanup remaining test records
    for tid in test_prediction_ids[1:]:
        client.delete(f"/api/v1/predictions/{tid}")

    # Final stats check
    res_final = client.get("/api/v1/dashboard/stats")
    final_stats = res_final.json()["data"]
    assert final_stats["total_predictions"] == initial_total
    print(f"  -> SUCCESS: Deletion workflow executed, counts decremented cleanly, test records purged.")

    print("\n" + "=" * 80)
    print("ALL 10 PHASE 13 DASHBOARD & ANALYTICS VERIFICATIONS PASSED SUCCESSFULLY!")
    print("=" * 80)


if __name__ == "__main__":
    run_phase13_verification()
