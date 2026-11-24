"""
Phase 10 FastAPI Backend Integration Verification Script.
Executes end-to-end testing of:
1. Root endpoint (GET /)
2. Health & Model status endpoint (GET /api/v1/health)
3. OpenAPI Documentation (GET /docs)
4. Disease catalog search (GET /api/v1/diseases/lookup/search)
5. Live Inference (POST /api/v1/predict) with a real PlantVillage leaf image
6. Grad-CAM generation & streaming (GET /api/v1/predictions/{id}/gradcam)
7. Original image streaming (GET /api/v1/predictions/{id}/image)
8. Database persistence (Prediction & PredictionDetail)
9. Dashboard analytics (GET /api/v1/dashboard/stats)
"""
import sys
import json
from pathlib import Path
from fastapi.testclient import TestClient

# Ensure backend root is on sys.path
backend_dir = Path(__file__).resolve().parent.parent / "backend"
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from app.main import app
from app.core.config import settings
from app.db.database import init_db, SessionLocal
from app.db.models import Prediction, PredictionDetail
from app.db.seed import seed_disease_information

def run_integration_verification():
    print("=" * 70)
    print("PHASE 10 FASTAPI BACKEND INTEGRATION VERIFICATION")
    print("=" * 70)

    # 1. Initialize DB and Seed data
    init_db()
    with SessionLocal() as db:
        seed_disease_information(db)
    print("[1/9] Database initialized and verified.")

    client = TestClient(app)

    # 2. Test GET /
    print("\n[2/9] Testing GET / (Root Endpoint)...")
    res_root = client.get("/")
    assert res_root.status_code == 200, f"Root failed: {res_root.text}"
    root_data = res_root.json()
    assert root_data["status"] == "online"
    assert root_data["documentation"] == "/docs"
    assert root_data["success"] is True
    print(f"  -> SUCCESS: Status='{root_data['status']}', Docs='{root_data['documentation']}', Version='{root_data.get('version')}'")

    # 3. Test GET /api/v1/health
    print("\n[3/9] Testing GET /api/v1/health (Health & Model Status)...")
    res_health = client.get("/api/v1/health")
    assert res_health.status_code == 200, f"Health failed: {res_health.text}"
    health_data = res_health.json()
    assert health_data["status"] == "ok"
    assert health_data["model_loaded"] is True
    assert health_data["details"]["classes_count"] == 38
    assert health_data["details"]["configured_target_conv_layer"] == "top_conv"
    print(f"  -> SUCCESS: Status='{health_data['status']}', ModelLoaded={health_data['model_loaded']}, Classes={health_data['details']['classes_count']}, TargetLayer='{health_data['details']['configured_target_conv_layer']}'")

    # 4. Test GET /docs
    print("\n[4/9] Testing GET /docs (Swagger Documentation)...")
    res_docs = client.get("/docs")
    assert res_docs.status_code == 200
    assert "text/html" in res_docs.headers.get("content-type", "")
    print(f"  -> SUCCESS: Swagger UI accessible (Status 200, length {len(res_docs.content)} bytes)")

    # 5. Test Disease Search
    print("\n[5/9] Testing GET /api/v1/diseases/lookup/search...")
    res_disease = client.get("/api/v1/diseases/lookup/search?plant=Tomato&disease=Early%20Blight")
    assert res_disease.status_code == 200, f"Disease search failed: {res_disease.text}"
    disease_data = res_disease.json()
    assert disease_data["success"] is True
    assert disease_data["data"]["plant_name"] == "Tomato"
    assert "Alternaria" in disease_data["data"]["description"]
    print(f"  -> SUCCESS: Found record for '{disease_data['data']['plant_name']} - {disease_data['data']['disease_name']}' with pathogen details.")

    # 6. Test Real Image Inference (POST /api/v1/predict)
    print("\n[6/9] Testing POST /api/v1/predict with real PlantVillage image...")
    sample_img_path = Path("data/plantvillage/raw/Tomato___Early_blight/0012b9d2-2130-4a06-a834-b1f3af34f57e___RS_Erly.B 8389.JPG")
    if not sample_img_path.exists():
        candidates = list(Path("data/plantvillage").rglob("*.JPG"))
        assert len(candidates) > 0, "No sample image found"
        sample_img_path = candidates[0]

    with open(sample_img_path, "rb") as f:
        res_predict = client.post(
            "/api/v1/predict",
            files={"image": (sample_img_path.name, f, "image/jpeg")},
        )

    assert res_predict.status_code == 200, f"Prediction failed: {res_predict.text}"
    pred_data = res_predict.json()
    assert pred_data["success"] is True
    pred_payload = pred_data["data"]

    pred_id = pred_payload["prediction_id"]
    predicted_class = pred_payload["predicted_class"]
    confidence = pred_payload["confidence"]
    top_preds = pred_payload["top_predictions"]
    gradcam_url = pred_payload["gradcam_url"]
    orig_img_url = pred_payload["original_image_url"]

    print(f"  -> SUCCESS: Prediction ID #{pred_id}")
    print(f"     Predicted Class: {predicted_class}")
    print(f"     Confidence:      {confidence * 100:.2f}%")
    print(f"     Top-K Candidates ({len(top_preds)}):")
    for idx, tp in enumerate(top_preds, 1):
        print(f"       {idx}. {tp['class']} ({tp['confidence'] * 100:.2f}%)")
    print(f"     Inference Timing: Preprocessing: {pred_payload['inference_timing']['preprocessing_ms']}ms, Inference: {pred_payload['inference_timing']['inference_ms']}ms, Grad-CAM: {pred_payload['inference_timing']['gradcam_ms']}ms")

    # 7. Test Grad-CAM & Original Image Streaming
    print("\n[7/9] Testing Image Streaming Endpoints...")
    res_gc = client.get(gradcam_url)
    assert res_gc.status_code == 200, f"Grad-CAM stream failed: {res_gc.status_code}"
    assert "image" in res_gc.headers.get("content-type", "")
    assert len(res_gc.content) > 1000
    print(f"  -> SUCCESS: Grad-CAM streaming verified ({len(res_gc.content)} bytes, {res_gc.headers.get('content-type')})")

    res_orig = client.get(orig_img_url)
    assert res_orig.status_code == 200, f"Original image stream failed: {res_orig.status_code}"
    assert "image" in res_orig.headers.get("content-type", "")
    assert len(res_orig.content) > 1000
    print(f"  -> SUCCESS: Original image streaming verified ({len(res_orig.content)} bytes, {res_orig.headers.get('content-type')})")

    # 8. Test Database Record Verification
    print("\n[8/9] Verifying SQLite Database Persistence...")
    with SessionLocal() as db:
        saved_pred = db.query(Prediction).filter(Prediction.id == pred_id).first()
        assert saved_pred is not None, "Prediction record not found in database"
        assert saved_pred.predicted_class == predicted_class
        saved_detail = db.query(PredictionDetail).filter(PredictionDetail.prediction_id == pred_id).first()
        assert saved_detail is not None, "PredictionDetail record not found in database"
        assert saved_detail.gradcam_path is not None
        print(f"  -> SUCCESS: Record #{saved_pred.id} verified in DB with status '{saved_pred.status}' and Grad-CAM path '{saved_detail.gradcam_path}'")

    # 9. Test Dashboard Statistics
    print("\n[9/9] Testing GET /api/v1/dashboard/stats...")
    res_dash = client.get("/api/v1/dashboard/stats")
    assert res_dash.status_code == 200, f"Dashboard failed: {res_dash.text}"
    dash_data = res_dash.json()
    assert dash_data["success"] is True
    stats = dash_data["data"]
    assert stats["total_predictions"] >= 1
    print(f"  -> SUCCESS: Total Predictions={stats['total_predictions']}, Diseased={stats['diseased_count']}, Healthy={stats['healthy_count']}, AvgConfidence={stats['average_confidence'] * 100:.2f}%")

    print("\n" + "=" * 70)
    print("ALL INTEGRATION VERIFICATION CHECKS PASSED SUCCESSFULLY (9/9)!")
    print("=" * 70)

if __name__ == "__main__":
    run_integration_verification()
