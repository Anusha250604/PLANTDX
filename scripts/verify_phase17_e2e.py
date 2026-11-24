"""
Phase 17 End-to-End Acceptance Verification Script for PlantDx.
Validates the complete workflow using genuine model inference,
Grad-CAM generation, database persistence, streaming, and safe cleanup.
"""

import sys
import os
from pathlib import Path

# Add backend directory to sys.path
backend_path = Path(__file__).resolve().parent.parent / "backend"
if str(backend_path) not in sys.path:
    sys.path.insert(0, str(backend_path))

from fastapi.testclient import TestClient
from app.main import app
from app.services.model_service import ModelService
from app.core.config import settings

def run_e2e_verification():
    print("=" * 60)
    print("PLANTDX PHASE 17 — END-TO-END ACCEPTANCE VERIFICATION")
    print("=" * 60)

    # 1. Initialize Client & verify model loaded
    model_service = ModelService.get_instance()
    loaded = model_service.load_model()
    assert loaded, "EfficientNetB0 model must load successfully"
    print("[PASS] ModelService initialized and EfficientNetB0 loaded")

    results = []

    with TestClient(app) as client:
        # Step 1: Health Endpoint Check
        resp = client.get("/api/v1/health")
        assert resp.status_code == 200, f"Health check failed: {resp.status_code}"
        health_data = resp.json()
        assert health_data["status"] == "ok"
        assert health_data["model_loaded"] is True
        assert health_data["details"]["classes_count"] == 38
        print(f"[PASS] Step 1: Health endpoint healthy (Classes: {health_data['details']['classes_count']}, Target Layer: {health_data['details']['configured_target_conv_layer']})")
        results.append("Step 1: Health Endpoint Check")

        # Step 2: Disease Catalog & Coverage Check
        resp = client.get("/api/v1/diseases/coverage")
        assert resp.status_code == 200
        cov_data = resp.json()
        assert cov_data["data"]["total_model_classes"] == 38
        assert cov_data["data"]["database_mappings"] == 38
        assert cov_data["data"]["healthy_classes"] == 12
        assert cov_data["data"]["detailed_disease_profiles"] == 26
        print(f"[PASS] Step 2: Disease coverage verified: 38/38 classes (Healthy: 12, Detailed Diseases: 26)")
        results.append("Step 2: Disease Catalog Coverage")

        # Step 3: Invalid upload rejection - corrupt file
        corrupt_bytes = b"NOT_A_REAL_IMAGE_CORRUPTED_DATA_123456"
        resp = client.post(
            "/api/v1/predict",
            files={"image": ("corrupted.jpg", corrupt_bytes, "image/jpeg")}
        )
        assert resp.status_code == 400, f"Expected 400 for corrupt image, got {resp.status_code}"
        print(f"[PASS] Step 3: Corrupt image properly rejected with HTTP 400: {resp.json().get('detail')}")
        results.append("Step 3: Corrupt Image Rejection")

        # Step 4: Invalid upload rejection - invalid extension
        text_bytes = b"Hello, I am a plain text file pretending to be a leaf."
        resp = client.post(
            "/api/v1/predict",
            files={"image": ("document.txt", text_bytes, "text/plain")}
        )
        assert resp.status_code == 400, f"Expected 400 for invalid extension, got {resp.status_code}"
        print(f"[PASS] Step 4: Invalid MIME/extension properly rejected with HTTP 400: {resp.json().get('detail')}")
        results.append("Step 4: Unsupported Extension Rejection")

        # Step 5: Locate genuine leaf image
        raw_samples = list(Path("data/plantvillage/raw").rglob("*.JPG")) + list(Path("data/plantvillage/raw").rglob("*.jpg"))
        if not raw_samples:
            raw_samples = list(Path("backend/uploads").glob("img_*.jpg"))
        assert len(raw_samples) > 0, "No valid test leaf images found in repository"
        sample_img_path = raw_samples[0]
        print(f"[*] Using sample leaf image: {sample_img_path.name} from {sample_img_path.parent.name}")

        # Record initial prediction count
        hist_resp = client.get("/api/v1/predictions?limit=1")
        initial_total = int(hist_resp.headers.get("X-Total-Count", 0))

        # Step 6: Perform genuine prediction upload
        with open(sample_img_path, "rb") as f:
            resp = client.post(
                "/api/v1/predict",
                files={"image": (sample_img_path.name, f, "image/jpeg")},
                params={"top_k": 3}
            )
        assert resp.status_code == 200, f"Prediction failed: {resp.status_code} - {resp.text}"
        pred_json = resp.json()
        assert pred_json["success"] is True
        pred_data = pred_json["data"]
        pred_id = pred_data["prediction_id"]
        assert pred_id > 0
        assert pred_data["plant"] != ""
        assert pred_data["disease"] != ""
        assert 0.0 <= pred_data["confidence"] <= 1.0
        assert len(pred_data["top_predictions"]) >= 3
        # Verify descending order of top predictions
        confs = [tp["confidence"] for tp in pred_data["top_predictions"]]
        assert confs == sorted(confs, reverse=True), "Top predictions must be sorted descending"
        assert pred_data["gradcam_url"] is not None
        print(f"[PASS] Step 6: Prediction succeeded: ID={pred_id}, Plant={pred_data['plant']}, Disease={pred_data['disease']}, Confidence={pred_data['confidence']:.4f}")
        results.append("Step 6: Live Prediction Upload & Inference")

        # Step 7: Disease Information verification
        assert pred_data.get("disease_information") is not None
        disease_info = pred_data["disease_information"]
        assert "symptoms" in disease_info
        assert "general_management" in disease_info
        print(f"[PASS] Step 7: Disease information retrieved: {disease_info.get('disease_name')} for {disease_info.get('plant_name')}")
        results.append("Step 7: Disease Information Association")

        # Step 8: Stream original image
        resp = client.get(f"/api/v1/predictions/{pred_id}/image")
        assert resp.status_code == 200, f"Original image stream failed: {resp.status_code}"
        assert "image" in resp.headers.get("content-type", "")
        assert len(resp.content) > 1000, "Original image stream content seems too small"
        print(f"[PASS] Step 8: Original image streamed ({len(resp.content)} bytes, {resp.headers.get('content-type')})")
        results.append("Step 8: Original Image Streaming")

        # Step 9: Stream Grad-CAM overlay
        resp = client.get(f"/api/v1/predictions/{pred_id}/gradcam")
        assert resp.status_code == 200, f"Grad-CAM stream failed: {resp.status_code}"
        assert "image" in resp.headers.get("content-type", "")
        assert len(resp.content) > 1000, "Grad-CAM image stream content seems too small"
        print(f"[PASS] Step 9: Grad-CAM overlay streamed ({len(resp.content)} bytes, {resp.headers.get('content-type')})")
        results.append("Step 9: Grad-CAM Streaming")

        # Step 10: Prediction History Listing
        resp = client.get("/api/v1/predictions?limit=10")
        assert resp.status_code == 200
        hist_data = resp.json()["data"]
        hist_ids = [item["id"] for item in hist_data]
        assert pred_id in hist_ids, f"Prediction {pred_id} not found in history list"
        new_total = int(resp.headers.get("X-Total-Count", 0))
        assert new_total == initial_total + 1, f"Expected total count {initial_total + 1}, got {new_total}"
        print(f"[PASS] Step 10: Prediction history contains new record (Total records: {new_total})")
        results.append("Step 10: Prediction History Listing")

        # Step 11: Prediction Detail Endpoint
        resp = client.get(f"/api/v1/predictions/{pred_id}")
        assert resp.status_code == 200
        detail_data = resp.json()["data"]
        assert detail_data["prediction"]["prediction_id"] == pred_id
        assert detail_data["prediction"]["predicted_class"] == pred_data["predicted_class"]
        print(f"[PASS] Step 11: Prediction detail endpoint confirmed for ID {pred_id}")
        results.append("Step 11: Prediction Detail Endpoint")

        # Step 12: Dashboard Stats Verification
        resp = client.get("/api/v1/dashboard/stats")
        assert resp.status_code == 200
        stats = resp.json()["data"]
        assert stats["total_predictions"] == new_total
        assert "healthy_count" in stats
        assert "diseased_count" in stats
        assert "average_confidence" in stats
        assert "disease_distribution" in stats
        print(f"[PASS] Step 12: Dashboard stats updated (Total: {stats['total_predictions']}, Healthy: {stats['healthy_count']}, Diseased: {stats['diseased_count']})")
        results.append("Step 12: Dashboard Stats Computation")

        # Step 13: Clean up temporary test prediction safely
        # Note the saved image file paths first
        saved_img_rel = pred_data.get("original_image_url") # relative URL
        detail_resp = client.get(f"/api/v1/predictions/{pred_id}").json()["data"]["prediction"]
        # Retrieve physical paths from backend directly before deleting
        from app.db.database import SessionLocal
        from app.db.models import Prediction
        with SessionLocal() as db_session:
            db_p = db_session.query(Prediction).filter(Prediction.id == pred_id).first()
            img_disk_path = settings.BASE_DIR / db_p.image_path if db_p and db_p.image_path else None
            gc_disk_path = settings.BASE_DIR / db_p.details.gradcam_path if db_p and db_p.details and db_p.details.gradcam_path else None

        resp = client.delete(f"/api/v1/predictions/{pred_id}")
        assert resp.status_code == 200
        assert resp.json().get("success") is True
        print(f"[PASS] Step 13: Deleted temporary test prediction ID {pred_id}")
        results.append("Step 13: Prediction Deletion")

        # Step 14: Confirm deleted prediction is now 404
        resp = client.get(f"/api/v1/predictions/{pred_id}")
        assert resp.status_code == 404, f"Expected 404 for deleted prediction, got {resp.status_code}"
        print(f"[PASS] Step 14: Deleted prediction ID {pred_id} returns 404 Not Found")
        results.append("Step 14: Deleted Resource Unavailable (404)")

        # Step 15: Confirm physical disk cleanup
        if img_disk_path:
            assert not img_disk_path.exists(), f"Image file {img_disk_path} was not cleaned up"
        if gc_disk_path:
            assert not gc_disk_path.exists(), f"Grad-CAM file {gc_disk_path} was not cleaned up"
        print(f"[PASS] Step 15: Temporary image files on disk cleaned up cleanly")
        results.append("Step 15: Disk File Cleanup")

        # Step 16: Verify total count restored to initial_total
        final_hist = client.get("/api/v1/predictions?limit=1")
        final_total = int(final_hist.headers.get("X-Total-Count", 0))
        assert final_total == initial_total, f"Expected count restored to {initial_total}, got {final_total}"
        print(f"[PASS] Step 16: Database state cleanly restored (Total records: {final_total})")
        results.append("Step 16: Database State Restored")

    print("=" * 60)
    print(f"ALL {len(results)}/16 ACCEPTANCE STEPS PASSED SUCCESSFULLY!")
    print("=" * 60)
    return True

if __name__ == "__main__":
    success = run_e2e_verification()
    sys.exit(0 if success else 1)
