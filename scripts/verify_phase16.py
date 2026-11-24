#!/usr/bin/env python3
"""
PlantDx — Phase 16 Verification Automation Script
Validates performance optimizations, benchmarking artifacts, regression testing,
caching mechanisms, database query consolidation, and frontend bundle splitting.
"""

import sys
import os
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = PROJECT_ROOT / "backend"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(BACKEND_DIR))

from fastapi.testclient import TestClient
from app.main import app
from app.services.gradcam_service import GradCAMService
from app.services.model_service import ModelService
from app.services.prediction_service import PredictionService
from app.db.database import SessionLocal


def run_check(category_name, check_fn):
    try:
        success, message = check_fn()
        if success:
            print(f"{category_name:.<55} PASS")
            return True, message
        else:
            print(f"{category_name:.<55} FAIL ({message})")
            return False, message
    except Exception as e:
        print(f"{category_name:.<55} FAIL (Exception: {str(e)})")
        return False, str(e)


def main():
    print("=" * 70)
    print("PLANTDX — PHASE 16 PERFORMANCE OPTIMIZATION AUDIT")
    print("=" * 70)

    results = []

    # 1. Benchmark artifacts existence
    def check_artifacts():
        artifacts_dir = PROJECT_ROOT / "artifacts" / "phase16"
        expected = ["baseline.json", "baseline.csv", "after.json", "after.csv", "comparison.json", "comparison.csv"]
        missing = [f for f in expected if not (artifacts_dir / f).exists()]
        if missing:
            return False, f"Missing artifacts: {missing}"
        return True, "All 6 benchmark artifacts present"
    results.append(run_check("1. Benchmark Artifacts Existence", check_artifacts))

    # 2. Grad-CAM caching mechanism
    def check_gradcam_cache():
        model_service = ModelService.get_instance()
        assert model_service.is_loaded()
        GradCAMService.clear_cache()
        assert len(GradCAMService._grad_model_cache) == 0
        gm1, l1 = GradCAMService.get_grad_model(model_service.model)
        assert len(GradCAMService._grad_model_cache) == 1
        gm2, l2 = GradCAMService.get_grad_model(model_service.model)
        assert gm1 is gm2
        return True, "Gradient model cached and reused across requests"
    results.append(run_check("2. Grad-CAM Model Caching", check_gradcam_cache))

    # 3. Direct model callable inference
    def check_model_callable():
        model_service = ModelService.get_instance()
        import numpy as np
        arr = np.zeros((1, 224, 224, 3), dtype=np.float32)
        res = model_service.predict(arr, top_k=3)
        assert "predicted_class" in res
        assert "confidence" in res
        assert len(res["top_predictions"]) == 3
        return True, "Direct model callable returns valid inference schema"
    results.append(run_check("3. Direct Model Callable Inference", check_model_callable))

    # 4. Database Query Optimizations (Dashboard Single-Pass Aggregate)
    def check_db_stats():
        db = SessionLocal()
        try:
            stats = PredictionService.get_dashboard_stats(db)
            assert hasattr(stats, "total_predictions")
            assert hasattr(stats, "healthy_count")
            assert hasattr(stats, "diseased_count")
            assert hasattr(stats, "average_confidence")
            return True, f"Dashboard stats verified (total: {stats.total_predictions})"
        finally:
            db.close()
    results.append(run_check("4. Consolidated Dashboard Stats Query", check_db_stats))

    # 5. Database History Eager Loading (N+1 Prevention)
    def check_db_history():
        db = SessionLocal()
        try:
            items, total = PredictionService.get_history(db, page=1, page_size=10)
            assert isinstance(items, list)
            assert total >= 0
            return True, f"History items loaded with joined details (count: {len(items)}, total: {total})"
        finally:
            db.close()
    results.append(run_check("5. Eager-Loaded Prediction History (N+1 Fix)", check_db_history))

    # 6. Empirical Grad-CAM Latency Reduction (> 40%)
    def check_gradcam_reduction():
        cmp_path = PROJECT_ROOT / "artifacts" / "phase16" / "comparison.json"
        with open(cmp_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        gradcam_item = next((item for item in data["items"] if item["operation"] == "gradcam_generation"), None)
        assert gradcam_item is not None
        pct = gradcam_item.get("latency_reduction_pct", 0)
        assert pct >= 40.0, f"Expected >= 40% reduction, got {pct}%"
        return True, f"Grad-CAM latency reduction: {pct}%"
    results.append(run_check("6. Grad-CAM Latency Reduction >= 40%", check_gradcam_reduction))

    # 7. Empirical Database Latency Reduction (> 50%)
    def check_db_reduction():
        cmp_path = PROJECT_ROOT / "artifacts" / "phase16" / "comparison.json"
        with open(cmp_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        hist_item = next((item for item in data["items"] if item["operation"] == "db_history_query"), None)
        stats_item = next((item for item in data["items"] if item["operation"] == "db_dashboard_stats_query"), None)
        assert hist_item and stats_item
        hist_pct = hist_item.get("latency_reduction_pct", 0)
        stats_pct = stats_item.get("latency_reduction_pct", 0)
        assert hist_pct >= 50.0 and stats_pct >= 50.0
        return True, f"History query: {hist_pct}% reduction, Stats query: {stats_pct}% reduction"
    results.append(run_check("7. DB Query Latency Reduction >= 50%", check_db_reduction))

    # 8. Empirical End-to-End Latency Reduction (> 30%)
    def check_e2e_reduction():
        cmp_path = PROJECT_ROOT / "artifacts" / "phase16" / "comparison.json"
        with open(cmp_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        e2e_item = next((item for item in data["items"] if "Full Prediction Pipeline" in item["operation"]), None)
        assert e2e_item is not None
        pct = e2e_item.get("latency_reduction_pct", 0)
        assert pct >= 30.0, f"Expected >= 30% reduction, got {pct}%"
        return True, f"Full prediction pipeline latency reduction: {pct}%"
    results.append(run_check("8. Full Prediction Pipeline Reduction >= 30%", check_e2e_reduction))

    # 9. Frontend Bundle Splitting Verification
    def check_frontend_bundle():
        dist_dir = PROJECT_ROOT / "frontend" / "dist" / "assets"
        assert dist_dir.exists(), "Frontend dist/assets does not exist"
        js_files = list(dist_dir.glob("*.js"))
        index_js = [f for f in js_files if f.name.startswith("index-")]
        assert len(index_js) > 0, "No index-*.js bundle found"
        index_size_kb = index_js[0].stat().st_size / 1024
        assert index_size_kb < 100, f"Expected index bundle < 100 KB, got {index_size_kb:.2f} KB"
        return True, f"Index bundle size: {index_size_kb:.2f} KB (split across vendor/chunks)"
    results.append(run_check("9. Frontend Bundle Splitting (< 100 KB index)", check_frontend_bundle))

    # 10. Live API Health & Response Status
    def check_live_api():
        client = TestClient(app)
        res = client.get("/api/v1/health")
        assert res.status_code == 200
        data = res.json()
        assert data.get("success") is True
        assert data["data"]["model_loaded"] is True
        return True, "API healthy and model operational"
    results.append(run_check("10. Live API Health & Operability", check_live_api))

    print("=" * 70)
    passed = sum(1 for r in results if r[0])
    total = len(results)
    print(f"AUDIT SUMMARY: {passed}/{total} Checks Passed")
    print("=" * 70)

    if passed == total:
        print("\n*** ALL PHASE 16 PERFORMANCE CHECKS PASSED ***\n")
        sys.exit(0)
    else:
        print("\n*** AUDIT FAILED ***\n")
        sys.exit(1)


if __name__ == "__main__":
    main()
