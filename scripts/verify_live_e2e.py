import requests
import json
from pathlib import Path

BASE_URL = "http://127.0.0.1:8000"

def test_live_inference():
    print("Testing Live FastAPI Endpoints:")
    
    # 1. Health
    res_health = requests.get(f"{BASE_URL}/api/v1/health")
    assert res_health.status_code == 200, f"Health failed: {res_health.status_code}"
    health_data = res_health.json()
    print("[OK] Health Check Passed:", health_data["status"], "Model Loaded:", health_data["model_loaded"])

    # 2. Diseased Image: Tomato Early Blight
    diseased_path = Path(r"D:\codes\plant-disease-ai\data\plantvillage\raw\Tomato___Early_blight\0012b9d2-2130-4a06-a834-b1f3af34f57e___RS_Erly.B 8389.JPG")
    with open(diseased_path, "rb") as f:
        res_pred = requests.post(
            f"{BASE_URL}/api/v1/predict?top_k=3",
            files={"file": (diseased_path.name, f, "image/jpeg")}
        )
    assert res_pred.status_code == 200, f"Predict failed: {res_pred.status_code}"
    data_diseased = res_pred.json()["data"]
    print("\n[OK] Diseased Leaf Prediction Result:")
    print("  Prediction ID:", data_diseased["prediction_id"])
    print("  Predicted Class:", data_diseased["predicted_class"])
    print("  Plant:", data_diseased["plant"])
    print("  Disease:", data_diseased["disease"])
    print("  Status:", data_diseased["status"])
    print(f"  Confidence: {data_diseased['confidence'] * 100:.2f}%")
    print("  Top Predictions:", [(p["class"], f"{p['confidence']*100:.2f}%") for p in data_diseased["top_predictions"]])
    print("  Disease Info Available:", data_diseased["information_available"])
    if data_diseased.get("disease_information"):
        print("  About:", data_diseased["disease_information"]["description"][:70] + "...")
        print("  Source URL:", data_diseased["disease_information"]["source_url"])

    pred_id = data_diseased["prediction_id"]

    # Verify Grad-CAM image stream
    res_grad = requests.get(f"{BASE_URL}/api/v1/predictions/{pred_id}/gradcam")
    assert res_grad.status_code == 200, f"Grad-CAM stream failed: {res_grad.status_code}"
    assert len(res_grad.content) > 1000, "Grad-CAM file empty"
    print(f"[OK] Grad-CAM Image Stream Passed ({len(res_grad.content)} bytes)")

    # Verify Original image stream
    res_orig = requests.get(f"{BASE_URL}/api/v1/predictions/{pred_id}/image")
    assert res_orig.status_code == 200, f"Original image stream failed: {res_orig.status_code}"
    print(f"[OK] Original Image Stream Passed ({len(res_orig.content)} bytes)")

    # 3. Healthy Image: Tomato Healthy
    healthy_path = Path(r"D:\codes\plant-disease-ai\data\plantvillage\raw\Tomato___healthy\000146ff-92a4-4db6-90ad-8fce2ae4fddd___GH_HL Leaf 259.1.JPG")
    with open(healthy_path, "rb") as f:
        res_healthy = requests.post(
            f"{BASE_URL}/api/v1/predict?top_k=3",
            files={"file": (healthy_path.name, f, "image/jpeg")}
        )
    assert res_healthy.status_code == 200, f"Healthy predict failed: {res_healthy.status_code}"
    data_healthy = res_healthy.json()["data"]
    print("\n[OK] Healthy Leaf Prediction Result:")
    print("  Prediction ID:", data_healthy["prediction_id"])
    print("  Predicted Class:", data_healthy["predicted_class"])
    print("  Plant:", data_healthy["plant"])
    print("  Disease:", data_healthy["disease"])
    print("  Status:", data_healthy["status"])
    print(f"  Confidence: {data_healthy['confidence'] * 100:.2f}%")
    is_healthy_flag = "healthy" in data_healthy["status"].lower() or "healthy" in data_healthy["disease"].lower()
    print("  Correct Healthy Classification:", is_healthy_flag)
    assert is_healthy_flag, "Expected healthy classification for healthy control image"

    print("\nAll live end-to-end API validations PASSED successfully!")

if __name__ == "__main__":
    test_live_inference()
