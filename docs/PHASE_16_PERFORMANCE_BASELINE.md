# PlantDx — Phase 16 Performance Baseline Report

**Project**: Plant Disease Detection and Explainable Diagnosis Using Deep Learning (**PlantDx**)  
**Phase**: Phase 16 — Performance Optimization, Profiling & Benchmarking  
**Status**: Baseline Established  
**Measurement Date**: October 9, 2026  
**Artifact References**:  
- `artifacts/phase16/baseline.json`  
- `artifacts/phase16/baseline.csv`  

---

## 1. Executive Summary

This report establishes the empirical, reproducible performance baseline for PlantDx prior to code optimizations. Measurements were collected using high-resolution monotonic timers (`time.perf_counter()`), statistical percentiles ($p_{50}$, $p_{95}$, $p_{99}$), and process memory tracking (`psutil`).

The primary finding is that **Grad-CAM visual explainability generation** constitutes approximately **80% of total prediction latency** (median $1,953.63\text{ ms}$ out of $2,440.65\text{ ms}$ total request latency). The root cause is the dynamic reconstruction of a multi-output Keras `Model` on every single prediction request. Substantial optimization opportunities also exist in model inference invocation, image decoding redundancy, SQLite queries (e.g., N+1 relations and multiple aggregate queries), and client-side search input debouncing.

---

## 2. Benchmark Environment

The baseline was measured under the following documented hardware and software environment:

| Attribute | Specification |
|---|---|
| **Operating System** | Windows 11 Home (Build 10.0.26200-SP0) |
| **CPU Architecture** | Intel64 Family 6 Model 154 Stepping 4, GenuineIntel (8 Logical Cores) |
| **GPU Acceleration** | None (CPU-only execution path) |
| **Python Runtime** | Python 3.12.5 |
| **TensorFlow** | 2.19.0 (oneDNN enabled, SSE3/SSE4/AVX/AVX2/FMA) |
| **FastAPI** | 0.135.3 |
| **SQLAlchemy** | 2.0.43 (SQLite engine) |
| **Pillow** | 11.1.0 |
| **Node / Vite** | Node v24.19.0 / Vite 8.3.2 |
| **Test Specimen** | PlantVillage Test Split (`Tomato___Early_blight` specimen `0012b9d2-2130-4a06-a834-b1f3af34f57e___RS_Erly.B 8389.JPG`, 18,261 bytes) |
| **Iterations** | 15 timed iterations after 3 warm-up iterations |

---

## 3. Historical vs. Newly Measured Baseline

| Operation / Metric | Historical Phase 14 Baseline | Phase 16 Measured Baseline ($p_{50}$) | Phase 16 Measured Baseline ($p_{95}$) |
|---|---|---|---|
| **GET /** (Root) | ~10 ms | 13.88 ms | 18.64 ms |
| **GET /api/v1/health** | < 10 ms | 7.11 ms | 8.28 ms |
| **GET /api/v1/diseases** | ~15 ms | 13.49 ms | 16.04 ms |
| **GET /api/v1/diseases/lookup/search** | ~20 ms | 12.10 ms | 23.98 ms |
| **GET /api/v1/dashboard/stats** | ~19 ms | 30.14 ms | 38.74 ms |
| **GET /api/v1/predictions** (History) | ~45 ms | 50.35 ms | 62.90 ms |
| **GET /api/v1/predictions/{id}** (Detail) | ~25 ms | 23.95 ms | 26.96 ms |
| **GET /api/v1/predictions/{id}/image** | ~20 ms | 22.57 ms | 31.91 ms |
| **GET /api/v1/predictions/{id}/gradcam** | ~30 ms | 32.50 ms | 34.50 ms |
| **POST /api/v1/predict** (End-to-End) | ~943 ms | 2,440.65 ms | 2,712.32 ms |

*Note*: The historical Phase 14 prediction timing reported in earlier docs was measured on a different host environment with GPU acceleration. On this CPU-only host with TensorFlow 2.19, the full end-to-end prediction pipeline requires approximately 2.44 seconds.

---

## 4. Internal Pipeline Stage Breakdown

Profiling isolated stages of the prediction pipeline revealed where time is spent during a prediction request:

| Pipeline Stage | Mean (ms) | Median ($p_{50}$, ms) | $p_{95}$ (ms) | Min (ms) | Max (ms) | % of Total Request |
|---|---|---|---|---|---|---|
| **Image Decode & Validation** | 2.76 | 2.73 | 3.37 | 1.76 | 3.82 | ~0.1% |
| **Image Preprocessing** | 2.30 | 2.12 | 2.78 | 1.94 | 3.51 | ~0.1% |
| **Model Inference Only** | 305.93 | 295.61 | 341.33 | 277.55 | 406.16 | ~12.1% |
| **Grad-CAM Generation** | 1,972.33 | 1,953.63 | 2,148.77 | 1,813.44 | 2,246.09 | **~80.0%** |
| **Database Stats Query** | 5.65 | 5.41 | 7.32 | 4.21 | 7.69 | — |
| **Database History Query** | 21.63 | 21.00 | 26.06 | 18.25 | 30.87 | — |

---

## 5. Concurrency Baseline

Safe concurrency testing with 2, 3, and 5 concurrent client workers exercising representative read endpoints:

| Concurrency Level | Requests | Mean Latency (ms) | Median ($p_{50}$, ms) | $p_{95}$ (ms) | Throughput (req/s) | Errors |
|---|---|---|---|---|---|---|
| **2 Clients** | 6 | 35.51 | 38.31 | 40.55 | 28.16 | 0 |
| **3 Clients** | 9 | 56.68 | 53.77 | 75.63 | 17.64 | 0 |
| **5 Clients** | 15 | 89.60 | 95.98 | 137.83 | 11.16 | 0 |

Zero locking errors or connection timeouts were encountered at these safe concurrency levels.

---

## 6. Process Memory Profile

Process Resident Set Size (RSS) recorded via `psutil`:
- **Initial Process RSS**: 473.38 MB (following initial model loading and TensorFlow runtime initialization).
- **Final Process RSS**: 547.14 MB (after running 18 full prediction cycles, Grad-CAM overlays, and concurrent queries).
- **RSS Delta**: +73.76 MB (associated with TensorFlow execution buffers, Keras graph caches, and PIL memory).

---

## 7. Performance Bottleneck Inventory

Based on actual inspection and empirical measurement:

1. **Bottleneck 1 — Grad-CAM Model Re-instantiation (`gradcam_service.py`)**:
   - `GradCAMService.generate_heatmap` constructs `tf.keras.models.Model(inputs=model.inputs, outputs=[target_layer.output, model.output])` dynamically on every prediction.
   - Graph construction on CPU consumes ~1.8 seconds per call.
   - **Fix**: Pre-construct or lazily cache the gradient model once per loaded model instance.

2. **Bottleneck 2 — Inference Invocation Method (`model_service.py`)**:
   - `model.predict(img_array, verbose=0)` is designed for batch dataset iterators and introduces unnecessary iteration overhead for a single $1 \times 224 \times 224 \times 3$ tensor.
   - Calling the model directly as a callable (`model(img_array, training=False)`) or with `@tf.function` reduces Python-to-C++ dispatch overhead while generating bitwise identical probability outputs.

3. **Bottleneck 3 — Redundant Image Decoding (`validate_and_save_upload` + `ModelService.preprocess_image`)**:
   - Uploaded images are opened, verified, converted to RGB, and loaded in `validate_and_save_upload`.
   - Then in `ModelService.preprocess_image`, the exact same image file is read from disk and re-validated from scratch with `validate_image_file()`.
   - Reusing the pre-validated PIL image or avoiding double I/O eliminates duplicate disk and decoding cycles.

4. **Bottleneck 4 — N+1 Queries in History Listing (`prediction_service.py`)**:
   - `PredictionService.get_history` iterates through `predictions` and queries `p.details.gradcam_path` for each row.
   - Since `Prediction.details` is lazy-loaded, each row fires an individual `SELECT` query against `prediction_details`.
   - **Fix**: Use `joinedload(Prediction.details)` in SQLAlchemy query.

5. **Bottleneck 5 — Multiple Round-Trips for Dashboard Aggregates (`prediction_service.py`)**:
   - `PredictionService.get_dashboard_stats` executes 7 separate queries to count total, healthy, low-confidence, diseased, avg confidence, min confidence, and max confidence.
   - **Fix**: Combine into a single aggregated query with SQL `CASE` expressions.

6. **Bottleneck 6 — Un-debounced Frontend Search (`History.jsx`)**:
   - Every keystroke in the History filter immediately re-renders and triggers an HTTP fetch request against the backend.
   - **Fix**: Implement 300ms debounce for the search filter input.

7. **Bottleneck 7 — Frontend Bundle Size & Code Splitting (`vite.config.js` / `App.jsx`)**:
   - Single initial JavaScript bundle is 358.85 kB.
   - Lazy loading top-level pages (`React.lazy`) or optimizing vendor chunks provides cleaner modular loading.
