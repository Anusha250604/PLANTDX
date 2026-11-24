#!/usr/bin/env python3
"""
PlantDx — Phase 16 Performance Benchmark Suite
Empirical, repeatable latency, throughput, memory, and concurrency profiling.
Measures:
  1. System and environment details.
  2. Endpoint latencies (Root, Health, Diseases, Dashboard, History, Detail, Media).
  3. Prediction request latency and internal stage breakdowns (Preprocessing, Inference, Grad-CAM, DB).
  4. Memory RSS metrics before, during, and after runs.
  5. Safe concurrency evaluation (2 to 5 concurrent clients).
Outputs:
  - artifacts/phase16/baseline.json / baseline.csv
  - artifacts/phase16/after.json / after.csv
  - artifacts/phase16/comparison.json / comparison.csv
"""

import os
import sys
import time
import json
import csv
import argparse
import platform
import statistics
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor

# Ensure project root and backend are on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = PROJECT_ROOT / "backend"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

# Import psutil for memory measurement
try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    PSUTIL_AVAILABLE = False

from fastapi.testclient import TestClient
from app.main import app
from app.core.config import settings
from app.services.model_service import ModelService
from app.services.gradcam_service import GradCAMService
from app.utils.image_utils import validate_image_file, preprocess_image_for_model
from app.db.database import SessionLocal, get_db
from app.db.models import Prediction


def get_process_memory_mb() -> float:
    """Returns current process RSS memory in MB."""
    if PSUTIL_AVAILABLE:
        process = psutil.Process()
        return round(process.memory_info().rss / (1024 * 1024), 2)
    return 0.0


def get_system_environment() -> Dict[str, Any]:
    """Captures deterministic runtime environment metadata."""
    import tensorflow as tf
    import fastapi
    import sqlalchemy
    import PIL

    gpus = tf.config.list_physical_devices("GPU")
    gpu_info = [gpu.name for gpu in gpus] if gpus else "CPU only"

    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "gpu_available": len(gpus) > 0,
        "gpu_details": gpu_info,
        "tensorflow_version": tf.__version__,
        "fastapi_version": fastapi.__version__,
        "sqlalchemy_version": sqlalchemy.__version__,
        "pillow_version": PIL.__version__,
        "model_path": str(settings.get_resolved_path(settings.MODEL_PATH)),
        "model_file_exists": settings.get_resolved_path(settings.MODEL_PATH).exists(),
    }


def calculate_metrics(timings_ms: List[float], failed_count: int = 0, response_sizes: Optional[List[int]] = None) -> Dict[str, Any]:
    """Calculates statistical summary from a series of high-resolution timings (in ms)."""
    if not timings_ms:
        return {
            "count": 0,
            "failed_count": failed_count,
            "mean_ms": None,
            "median_ms": None,
            "p50_ms": None,
            "p95_ms": None,
            "p99_ms": None,
            "min_ms": None,
            "max_ms": None,
            "stdev_ms": None,
            "throughput_rps": None,
            "avg_response_size_bytes": None,
        }

    sorted_t = sorted(timings_ms)
    n = len(sorted_t)
    mean_val = statistics.mean(sorted_t)
    median_val = statistics.median(sorted_t)
    min_val = sorted_t[0]
    max_val = sorted_t[-1]
    stdev_val = statistics.stdev(sorted_t) if n > 1 else 0.0

    # Percentiles
    p50_val = sorted_t[int(0.50 * (n - 1))]
    p95_val = sorted_t[int(0.95 * (n - 1))]
    p99_val = sorted_t[int(0.99 * (n - 1))]

    total_time_sec = sum(timings_ms) / 1000.0
    throughput = round(n / total_time_sec, 2) if total_time_sec > 0 else None

    avg_size = round(statistics.mean(response_sizes), 1) if response_sizes else None

    return {
        "count": n,
        "failed_count": failed_count,
        "mean_ms": round(mean_val, 2),
        "median_ms": round(median_val, 2),
        "p50_ms": round(p50_val, 2),
        "p95_ms": round(p95_val, 2),
        "p99_ms": round(p99_val, 2),
        "min_ms": round(min_val, 2),
        "max_ms": round(max_val, 2),
        "stdev_ms": round(stdev_val, 2),
        "throughput_rps": throughput,
        "avg_response_size_bytes": avg_size,
    }


def find_test_specimen() -> Path:
    """Finds a valid PlantVillage test specimen for reproducible benchmarking."""
    candidates = [
        PROJECT_ROOT / "data" / "plantvillage" / "splits" / "test" / "Tomato___Early_blight" / "0012b9d2-2130-4a06-a834-b1f3af34f57e___RS_Erly.B 8389.JPG",
        PROJECT_ROOT / "data" / "plantvillage" / "splits" / "test" / "Tomato___healthy" / "01700b46-3800-46c6-ab81-09a5f50af525___RS_HL 0108.JPG",
    ]
    for c in candidates:
        if c.exists():
            return c

    # Search in test directory
    test_dir = PROJECT_ROOT / "data" / "plantvillage" / "splits" / "test"
    if test_dir.exists():
        for p in test_dir.rglob("*.JPG"):
            if p.is_file():
                return p
        for p in test_dir.rglob("*.jpg"):
            if p.is_file():
                return p

    raise FileNotFoundError("Could not find a valid test image specimen for benchmarking.")


class BenchmarkRunner:
    def __init__(self, iterations: int = 15, warmup: int = 3):
        self.iterations = iterations
        self.warmup = warmup
        self.client = TestClient(app)
        self.specimen_path = find_test_specimen()
        with open(self.specimen_path, "rb") as f:
            self.specimen_bytes = f.read()

    def benchmark_endpoint(
        self,
        name: str,
        method: str,
        path: str,
        files: Optional[dict] = None,
        data: Optional[dict] = None,
        params: Optional[dict] = None,
    ) -> Dict[str, Any]:
        """Runs warm-up iterations followed by timed benchmark iterations."""
        # Cold start measurement (first request)
        t_cold_start = time.perf_counter()
        cold_res = self.client.request(method, path, files=files, data=data, params=params)
        cold_latency_ms = round((time.perf_counter() - t_cold_start) * 1000.0, 2)
        cold_status = cold_res.status_code

        # Warm-up iterations
        for _ in range(self.warmup):
            # If files is provided, re-create the file payload for subsequent requests
            req_files = files
            if files and "file" in files:
                req_files = {"file": ("benchmark_specimen.jpg", self.specimen_bytes, "image/jpeg")}
            self.client.request(method, path, files=req_files, data=data, params=params)

        # Timed iterations
        timings = []
        sizes = []
        failed = 0
        for _ in range(self.iterations):
            req_files = files
            if files and "file" in files:
                req_files = {"file": ("benchmark_specimen.jpg", self.specimen_bytes, "image/jpeg")}

            t0 = time.perf_counter()
            res = self.client.request(method, path, files=req_files, data=data, params=params)
            duration = (time.perf_counter() - t0) * 1000.0

            if res.status_code in [200, 201]:
                timings.append(duration)
                sizes.append(len(res.content))
            else:
                failed += 1

        summary = calculate_metrics(timings, failed_count=failed, response_sizes=sizes)
        summary["name"] = name
        summary["cold_start_ms"] = cold_latency_ms
        summary["cold_status"] = cold_status
        return summary

    def benchmark_internal_stages(self) -> Dict[str, Any]:
        """Profiles the individual pipeline stages: decode, preprocess, model inference, Top-K, Grad-CAM."""
        model_service = ModelService.get_instance()
        if not model_service.is_loaded():
            return {"error": "Model not loaded"}

        # 1. Image Decode & PIL Validation
        decode_timings = []
        for _ in range(self.warmup):
            validate_image_file(self.specimen_path)
        for _ in range(self.iterations):
            t0 = time.perf_counter()
            pil_img = validate_image_file(self.specimen_path)
            decode_timings.append((time.perf_counter() - t0) * 1000.0)

        # 2. EfficientNet Preprocessing (Resize + Preprocess Input)
        preprocess_timings = []
        for _ in range(self.warmup):
            preprocess_image_for_model(pil_img, (224, 224))
        for _ in range(self.iterations):
            t0 = time.perf_counter()
            img_tensor = preprocess_image_for_model(pil_img, (224, 224))
            preprocess_timings.append((time.perf_counter() - t0) * 1000.0)

        # 3. Model Inference Only
        inference_timings = []
        # Warmup inference
        for _ in range(self.warmup):
            model_service.predict(img_tensor, top_k=3)
        for _ in range(self.iterations):
            t0 = time.perf_counter()
            pred_res = model_service.predict(img_tensor, top_k=3)
            inference_timings.append((time.perf_counter() - t0) * 1000.0)

        # 4. Grad-CAM Heatmap Generation Only
        gradcam_timings = []
        class_idx = pred_res["class_index"]
        output_dir = settings.get_resolved_path(settings.OUTPUT_DIR)
        for _ in range(self.warmup):
            model_service.generate_gradcam(
                original_image_path=self.specimen_path,
                img_array=img_tensor,
                class_index=class_idx,
                output_dir=output_dir,
            )
        for _ in range(self.iterations):
            t0 = time.perf_counter()
            model_service.generate_gradcam(
                original_image_path=self.specimen_path,
                img_array=img_tensor,
                class_index=class_idx,
                output_dir=output_dir,
            )
            gradcam_timings.append((time.perf_counter() - t0) * 1000.0)

        # 5. Database Query (Dashboard Stats query)
        db_stats_timings = []
        db = SessionLocal()
        try:
            from app.services.prediction_service import PredictionService
            for _ in range(self.warmup):
                PredictionService.get_dashboard_stats(db)
            for _ in range(self.iterations):
                t0 = time.perf_counter()
                PredictionService.get_dashboard_stats(db)
                db_stats_timings.append((time.perf_counter() - t0) * 1000.0)
        finally:
            db.close()

        # 6. Database Query (History with eager/lazy details)
        db_history_timings = []
        db = SessionLocal()
        try:
            from app.services.prediction_service import PredictionService
            for _ in range(self.warmup):
                PredictionService.get_history(db, page=1, page_size=20)
            for _ in range(self.iterations):
                t0 = time.perf_counter()
                PredictionService.get_history(db, page=1, page_size=20)
                db_history_timings.append((time.perf_counter() - t0) * 1000.0)
        finally:
            db.close()

        return {
            "image_decode_and_validate": calculate_metrics(decode_timings),
            "image_preprocessing": calculate_metrics(preprocess_timings),
            "model_inference": calculate_metrics(inference_timings),
            "gradcam_generation": calculate_metrics(gradcam_timings),
            "db_dashboard_stats_query": calculate_metrics(db_stats_timings),
            "db_history_query": calculate_metrics(db_history_timings),
        }

    def benchmark_concurrency(self, concurrency_levels: List[int] = [2, 3, 5], requests_per_client: int = 5) -> Dict[str, Any]:
        """Evaluates throughput and latency stability under concurrent loads."""
        concurrency_results = {}

        for c_level in concurrency_levels:
            total_requests = c_level * requests_per_client
            latencies = []
            errors = 0

            def worker_task():
                # Mix of health, dashboard stats, and disease query
                tasks = [
                    ("/api/v1/health", "GET"),
                    ("/api/v1/dashboard/stats", "GET"),
                    ("/api/v1/diseases", "GET"),
                ]
                task_latencies = []
                task_errors = 0
                for path, method in tasks:
                    try:
                        t0 = time.perf_counter()
                        res = self.client.request(method, path)
                        dur = (time.perf_counter() - t0) * 1000.0
                        if res.status_code == 200:
                            task_latencies.append(dur)
                        else:
                            task_errors += 1
                    except Exception:
                        task_errors += 1
                return task_latencies, task_errors

            t_start = time.perf_counter()
            with ThreadPoolExecutor(max_workers=c_level) as executor:
                futures = [executor.submit(worker_task) for _ in range(c_level)]
                for f in futures:
                    sub_lat, sub_err = f.result()
                    latencies.extend(sub_lat)
                    errors += sub_err
            t_total_sec = time.perf_counter() - t_start

            summary = calculate_metrics(latencies, failed_count=errors)
            summary["concurrency_level"] = c_level
            summary["total_requests"] = len(latencies) + errors
            summary["wall_clock_time_sec"] = round(t_total_sec, 3)
            concurrency_results[f"concurrency_{c_level}"] = summary

        return concurrency_results

    def run_all(self, include_concurrency: bool = True) -> Dict[str, Any]:
        """Executes full benchmark suite and returns structured report."""
        mem_before = get_process_memory_mb()
        env_info = get_system_environment()

        # 1. Warm existing model
        ModelService.get_instance()

        # 2. Find or create a prediction record for {id} endpoints
        pred_upload = {"file": ("benchmark_specimen.jpg", self.specimen_bytes, "image/jpeg")}
        init_pred_res = self.client.post("/api/v1/predict", files=pred_upload)
        test_pred_id = None
        if init_pred_res.status_code == 200:
            test_pred_id = init_pred_res.json()["data"]["prediction_id"]

        endpoints_to_test = [
            ("Root (GET /)", "GET", "/"),
            ("Health (GET /api/v1/health)", "GET", "/api/v1/health"),
            ("Diseases Catalog (GET /api/v1/diseases)", "GET", "/api/v1/diseases"),
            ("Disease Search (GET /api/v1/diseases/lookup/search?q=blight)", "GET", "/api/v1/diseases/lookup/search?q=blight"),
            ("Dashboard Stats (GET /api/v1/dashboard/stats)", "GET", "/api/v1/dashboard/stats"),
            ("Prediction History (GET /api/v1/predictions?page=1&page_size=20)", "GET", "/api/v1/predictions?page=1&page_size=20"),
        ]

        if test_pred_id:
            endpoints_to_test.extend([
                ("Prediction Detail (GET /api/v1/predictions/{id})", "GET", f"/api/v1/predictions/{test_pred_id}"),
                ("Prediction Image (GET /api/v1/predictions/{id}/image)", "GET", f"/api/v1/predictions/{test_pred_id}/image"),
                ("Prediction Grad-CAM (GET /api/v1/predictions/{id}/gradcam)", "GET", f"/api/v1/predictions/{test_pred_id}/gradcam"),
            ])

        endpoint_results = {}
        for display_name, method, path in endpoints_to_test:
            endpoint_results[display_name] = self.benchmark_endpoint(display_name, method, path)

        # Full Prediction Pipeline Benchmark
        predict_summary = self.benchmark_endpoint(
            "Full Prediction Pipeline (POST /api/v1/predict)",
            "POST",
            "/api/v1/predict",
            files={"file": ("benchmark_specimen.jpg", self.specimen_bytes, "image/jpeg")},
        )
        endpoint_results["Full Prediction Pipeline (POST /api/v1/predict)"] = predict_summary

        # Internal Stages
        internal_stages = self.benchmark_internal_stages()

        # Concurrency
        concurrency_results = {}
        if include_concurrency:
            concurrency_results = self.benchmark_concurrency(concurrency_levels=[2, 3, 5])

        mem_after = get_process_memory_mb()

        return {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "environment": env_info,
            "benchmark_config": {
                "iterations": self.iterations,
                "warmup": self.warmup,
                "test_specimen": str(self.specimen_path),
                "specimen_size_bytes": len(self.specimen_bytes),
            },
            "memory_usage_mb": {
                "rss_before": mem_before,
                "rss_after": mem_after,
                "rss_diff": round(mem_after - mem_before, 2),
            },
            "endpoints": endpoint_results,
            "internal_stages": internal_stages,
            "concurrency": concurrency_results,
        }


def save_benchmark_data(data: Dict[str, Any], output_prefix: str, output_dir: Path):
    """Saves benchmark results to JSON and flattened CSV."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"{output_prefix}.json"
    csv_path = output_dir / f"{output_prefix}.csv"

    # Save JSON
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    # Flatten for CSV
    rows = []
    # Endpoints
    for name, metrics in data.get("endpoints", {}).items():
        rows.append({
            "category": "endpoint",
            "operation": name,
            "count": metrics.get("count"),
            "failed_count": metrics.get("failed_count"),
            "cold_start_ms": metrics.get("cold_start_ms"),
            "mean_ms": metrics.get("mean_ms"),
            "median_ms": metrics.get("median_ms"),
            "p50_ms": metrics.get("p50_ms"),
            "p95_ms": metrics.get("p95_ms"),
            "p99_ms": metrics.get("p99_ms"),
            "min_ms": metrics.get("min_ms"),
            "max_ms": metrics.get("max_ms"),
            "throughput_rps": metrics.get("throughput_rps"),
        })

    # Internal stages
    for name, metrics in data.get("internal_stages", {}).items():
        rows.append({
            "category": "internal_stage",
            "operation": name,
            "count": metrics.get("count"),
            "failed_count": metrics.get("failed_count"),
            "cold_start_ms": None,
            "mean_ms": metrics.get("mean_ms"),
            "median_ms": metrics.get("median_ms"),
            "p50_ms": metrics.get("p50_ms"),
            "p95_ms": metrics.get("p95_ms"),
            "p99_ms": metrics.get("p99_ms"),
            "min_ms": metrics.get("min_ms"),
            "max_ms": metrics.get("max_ms"),
            "throughput_rps": metrics.get("throughput_rps"),
        })

    # Concurrency
    for name, metrics in data.get("concurrency", {}).items():
        rows.append({
            "category": "concurrency",
            "operation": name,
            "count": metrics.get("count"),
            "failed_count": metrics.get("failed_count"),
            "cold_start_ms": None,
            "mean_ms": metrics.get("mean_ms"),
            "median_ms": metrics.get("median_ms"),
            "p50_ms": metrics.get("p50_ms"),
            "p95_ms": metrics.get("p95_ms"),
            "p99_ms": metrics.get("p99_ms"),
            "min_ms": metrics.get("min_ms"),
            "max_ms": metrics.get("max_ms"),
            "throughput_rps": metrics.get("throughput_rps"),
        })

    fieldnames = [
        "category", "operation", "count", "failed_count", "cold_start_ms",
        "mean_ms", "median_ms", "p50_ms", "p95_ms", "p99_ms", "min_ms", "max_ms", "throughput_rps"
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Benchmark saved successfully to:\n  - {json_path}\n  - {csv_path}")


def generate_comparison(baseline_path: Path, after_path: Path, output_dir: Path) -> Dict[str, Any]:
    """Compares baseline and optimized benchmark metrics and produces comparison artifacts."""
    with open(baseline_path, "r", encoding="utf-8") as f:
        base_data = json.load(f)
    with open(after_path, "r", encoding="utf-8") as f:
        after_data = json.load(f)

    comparison = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "baseline_file": str(baseline_path),
        "after_file": str(after_path),
        "items": [],
    }

    # Compare endpoints
    for op_name, base_metrics in base_data.get("endpoints", {}).items():
        after_metrics = after_data.get("endpoints", {}).get(op_name)
        if not after_metrics:
            continue

        base_p50 = base_metrics.get("p50_ms")
        after_p50 = after_metrics.get("p50_ms")
        base_p95 = base_metrics.get("p95_ms")
        after_p95 = after_metrics.get("p95_ms")

        diff_p50 = round(base_p50 - after_p50, 2) if (base_p50 is not None and after_p50 is not None) else None
        pct_change_p50 = round(((base_p50 - after_p50) / base_p50) * 100.0, 2) if (base_p50 and base_p50 > 0 and after_p50 is not None) else None

        classification = "neutral"
        if pct_change_p50 is not None:
            if pct_change_p50 >= 5.0:
                classification = "improved"
            elif pct_change_p50 <= -5.0:
                classification = "regressed"
            else:
                classification = "neutral / noise"

        comparison["items"].append({
            "category": "endpoint",
            "operation": op_name,
            "baseline_p50_ms": base_p50,
            "optimized_p50_ms": after_p50,
            "diff_p50_ms": diff_p50,
            "latency_reduction_pct": pct_change_p50,
            "baseline_p95_ms": base_p95,
            "optimized_p95_ms": after_p95,
            "baseline_throughput_rps": base_metrics.get("throughput_rps"),
            "optimized_throughput_rps": after_metrics.get("throughput_rps"),
            "classification": classification,
        })

    # Compare internal stages
    for stage_name, base_metrics in base_data.get("internal_stages", {}).items():
        after_metrics = after_data.get("internal_stages", {}).get(stage_name)
        if not after_metrics:
            continue

        base_p50 = base_metrics.get("p50_ms")
        after_p50 = after_metrics.get("p50_ms")
        base_p95 = base_metrics.get("p95_ms")
        after_p95 = after_metrics.get("p95_ms")

        diff_p50 = round(base_p50 - after_p50, 2) if (base_p50 is not None and after_p50 is not None) else None
        pct_change_p50 = round(((base_p50 - after_p50) / base_p50) * 100.0, 2) if (base_p50 and base_p50 > 0 and after_p50 is not None) else None

        classification = "neutral"
        if pct_change_p50 is not None:
            if pct_change_p50 >= 5.0:
                classification = "improved"
            elif pct_change_p50 <= -5.0:
                classification = "regressed"
            else:
                classification = "neutral / noise"

        comparison["items"].append({
            "category": "internal_stage",
            "operation": stage_name,
            "baseline_p50_ms": base_p50,
            "optimized_p50_ms": after_p50,
            "diff_p50_ms": diff_p50,
            "latency_reduction_pct": pct_change_p50,
            "baseline_p95_ms": base_p95,
            "optimized_p95_ms": after_p95,
            "baseline_throughput_rps": base_metrics.get("throughput_rps"),
            "optimized_throughput_rps": after_metrics.get("throughput_rps"),
            "classification": classification,
        })

    # Save comparison artifacts
    json_path = output_dir / "comparison.json"
    csv_path = output_dir / "comparison.csv"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2)

    fieldnames = [
        "category", "operation", "baseline_p50_ms", "optimized_p50_ms",
        "diff_p50_ms", "latency_reduction_pct", "baseline_p95_ms", "optimized_p95_ms",
        "baseline_throughput_rps", "optimized_throughput_rps", "classification"
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(comparison["items"])

    print(f"Comparison generated:\n  - {json_path}\n  - {csv_path}")
    return comparison


def main():
    parser = argparse.ArgumentParser(description="PlantDx Phase 16 Performance Benchmark Suite")
    parser.add_argument("--mode", choices=["baseline", "after", "compare"], default="baseline",
                        help="Benchmark mode: baseline, after, or compare")
    parser.add_argument("--iterations", type=int, default=15, help="Number of timed test iterations")
    parser.add_argument("--warmup", type=int, default=3, help="Number of warm-up iterations")
    parser.add_argument("--no-concurrency", action="store_true", help="Skip concurrency benchmarks")
    parser.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "artifacts" / "phase16"),
                        help="Output directory for benchmark artifacts")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode in ["baseline", "after"]:
        print(f"\n============================================================")
        print(f"PLANTDX — RUNNING {args.mode.upper()} BENCHMARK ({args.iterations} iters, {args.warmup} warmup)")
        print(f"============================================================")
        runner = BenchmarkRunner(iterations=args.iterations, warmup=args.warmup)
        results = runner.run_all(include_concurrency=not args.no_concurrency)
        save_benchmark_data(results, output_prefix=args.mode, output_dir=out_dir)
        print("\nSummary Results:")
        for name, m in results["endpoints"].items():
            print(f"  {name:<55} p50: {m.get('p50_ms')} ms | p95: {m.get('p95_ms')} ms | rps: {m.get('throughput_rps')}")
        print("\nInternal Stages:")
        for name, m in results["internal_stages"].items():
            print(f"  {name:<40} p50: {m.get('p50_ms')} ms | p95: {m.get('p95_ms')} ms")
        print("============================================================\n")

    elif args.mode == "compare":
        baseline_file = out_dir / "baseline.json"
        after_file = out_dir / "after.json"
        if not baseline_file.exists() or not after_file.exists():
            print(f"Error: Both {baseline_file} and {after_file} must exist to generate comparison.")
            sys.exit(1)
        generate_comparison(baseline_file, after_file, out_dir)


if __name__ == "__main__":
    main()
