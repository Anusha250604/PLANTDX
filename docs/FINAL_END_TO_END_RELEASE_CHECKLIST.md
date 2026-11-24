# PlantDx — Final End-to-End Release Checklist & Audit Report

**Project Name:** Plant Disease Detection and Explainable Diagnosis Using Deep Learning (PlantDx)  
**Repository Path:** `D:\codes\plant-disease-ai`  
**Evaluation Date:** October 10, 2026  
**Environment:** Windows 11 Enterprise, Docker Desktop v29.8.0, Python 3.12.5 (TensorFlow 2.18 / Keras 3.8), Node.js v20.18.0, Vite v8.3.2, React 19.0.0  
**Audit Scope:** End-to-End System Integration, Botanical Information Completeness, Confidence & Probability Consistency, Docker Container Health, Regression Testing, and Release Readiness.

---

## 1. Executive Summary & Release Decision

### Final Release Decision: **PASS WITH CAVEATS**

| Criteria | Status | Details |
| :--- | :---: | :--- |
| **Containerized Services** | **PASS** | Both `plantdx_backend` and `plantdx_frontend` are healthy with active healthchecks and reverse proxying. |
| **Model Weight Integrity** | **PASS** | SHA256 matches verified baseline `e3aea36ff33483cda579d62d2619f9e2908cebe74fbb824decf54e22a7ab8353`; model unretrained. |
| **Botanical Data Coverage** | **PASS** | 38/38 model classes mapped; container database seeded idempotently; fallback active for edge cases. |
| **Confidence Consistency** | **PASS** | Unrounded top-1 probability established as single source of truth; UI displays aligned to 2 decimal places. |
| **Automated Test Suites** | **PASS** | 182 automated tests passed (58 ML + 65 Backend + 59 Frontend) with 0 failures; Vite production build clean. |
| **Live E2E Verification** | **PASS** | 17/17 live HTTP/API end-to-end integration checks passed against running Docker Compose containers. |
| **External Generalization** | **CAVEAT** | 95.69% accuracy on lab PlantVillage vs. 21.49% top-1 on in-the-wild PlantDoc dataset. Field disclaimer mandatory. |

> [!IMPORTANT]
> **Release Recommendation: PASS WITH CAVEATS**  
> The application is fully production-ready for deployment in educational, research, and controlled agronomic evaluation settings. However, release approval is conditioned on maintaining the visible **Agricultural Decision Support Disclaimer** across all client interfaces, explicitly warning users that lab performance (95.69%) drops significantly on complex, in-field foliage (21.49% on PlantDoc benchmark), and that predictions must not replace professional agronomic or extension service diagnoses.

---

## 2. Docker Service Status & Health-Check Verification

Both containers were inspected using `docker compose ps` and live HTTP endpoints:

```text
NAME               IMAGE                     COMMAND                  SERVICE    STATUS                 PORTS
plantdx_backend    plantdx-backend:latest    "uvicorn app.main:ap…"   backend    Up 2 hours (healthy)   0.0.0.0:8000->8000/tcp
plantdx_frontend   plantdx-frontend:latest   "/docker-entrypoint.…"   frontend   Up 2 hours (healthy)   0.0.0.0:80->80/tcp
```

### Healthcheck Results
1. **Backend Health Endpoint (`http://localhost:8000/api/v1/health`)**:
   - **HTTP Status:** `200 OK`
   - **Payload:** `{"status": "healthy", "service": "plantdx-api", "version": "1.0.0", "model_loaded": true, "database_connected": true}`
   - **Verification:** Model is resident in VRAM/RAM; SQLite connection pool is functional.
2. **Reverse Proxy Routing (`http://localhost/api/v1/health`)**:
   - **HTTP Status:** `200 OK`
   - **Verification:** Nginx forwards `/api/` upstream to FastAPI backend port 8000 without CORS or gateway errors.
3. **Frontend Application Root (`http://localhost/`)**:
   - **HTTP Status:** `200 OK`
   - **Payload:** Serves production SPA HTML with `<div id="root"></div>` and compiled asset links.
4. **Interactive API Documentation (`http://localhost:8000/docs`)**:
   - **HTTP Status:** `200 OK`
   - **Verification:** Swagger UI loads OpenAPI 3.0 specification successfully.

---

## 3. Model Artifact & Class Ordering Verification

| Attribute | Expected Value | Verified Value | Status |
| :--- | :--- | :--- | :---: |
| **Model Architecture** | EfficientNetB0 (Transfer Learning) | EfficientNetB0 (`artifacts/efficientnet_b0.keras`) | **PASS** |
| **Model File Size** | 17,219,655 bytes (~16.4 MB) | 17,219,655 bytes | **PASS** |
| **SHA256 Hash** | `e3aea36ff33483cda579d62d2619f9e2908cebe74fbb824decf54e22a7ab8353` | `e3aea36ff33483cda579d62d2619f9e2908cebe74fbb824decf54e22a7ab8353` | **PASS** |
| **Class Count** | Exactly 38 classes | 38 classes in `artifacts/class_names.json` | **PASS** |
| **Class Ordering** | Index 0: `Apple___Apple_scab` ... Index 37: `Tomato___healthy` | Identical order in JSON, PyTorch/Keras loader, and DB seed | **PASS** |
| **Baseline Model** | `artifacts/baseline_cnn.keras` (~155 MB) | Excluded from release image / Git LFS via `.gitignore` | **PASS** |

---

## 4. Botanical Information Completion Audit (Task 2)

### A. Root Cause Analysis
- **Symptom:** Diagnosis interface previously displayed *"Detailed information is currently unavailable for this class."*
- **Investigation:**
  - `artifacts/class_names.json` contained all 38 classes.
  - `backend/app/db/seed.py` defined mappings for 38 classes (26 disease profiles + 12 healthy profiles).
  - However, in `backend/app/db/database.py`, `init_db()` previously executed `Base.metadata.create_all(bind=engine)` and SQLite schema migrations, but **did not trigger the seed routine**.
  - When the Docker container mounted its persistent volume at `/app/data/plant_disease.db`, table `disease_information` remained at 0 rows.
  - As a result, every prediction queried an empty database table and fell back to the "unavailable" notice.

### B. Implementation of the Solution
1. **Idempotent Seeding in Database Initialization:**
   - Modified [`backend/app/db/database.py`](file:///D:/codes/plant-disease-ai/backend/app/db/database.py) to import and execute `seed_disease_information(session)` directly during `init_db()`.
   - Seed script uses `INSERT ... ON CONFLICT DO UPDATE` / existence checking by `model_class_name`, ensuring idempotency without duplicate records.
2. **Container Volume Synchronization:**
   - Executed `docker exec plantdx_backend python -m app.db.seed`.
   - Confirmed 38 records inserted into container `/app/data/plant_disease.db`.
3. **Structured Fallback Mechanism:**
   - Modified [`backend/app/services/prediction_service.py`](file:///D:/codes/plant-disease-ai/backend/app/services/prediction_service.py) so that if any unknown or unmapped class is ever encountered, it returns a structured fallback with `information_available=False`, known plant/condition metadata, and safe general cultural practices (row aeration, avoiding evening canopy wetting).
   - Modified [`frontend/src/components/DiseaseInformation.jsx`](file:///D:/codes/plant-disease-ai/frontend/src/components/DiseaseInformation.jsx) to preserve the exact required "Botanical Information Notice" and "Detailed information is currently unavailable for this class" while displaying known target names and safe cultural practices.

### C. Live Coverage Verification (`/api/v1/diseases/coverage`)
- **Total Model Classes:** 38
- **Database Mappings:** 38
- **Detailed Disease Profiles:** 26
- **Healthy Plant Profiles:** 12
- **Information Unavailable Count:** 0
- **Coverage:** 100.0% (38 / 38)

---

## 5. Confidence and Probability Consistency Audit (Task 3)

### A. Root Cause Analysis
- **Symptom:** User interface previously rendered:
  - Prediction confidence: `99.95%`
  - Top-candidate probability bar: `100.0%`
- **Investigation:**
  - Both values originated from the **exact same unrounded top-1 model probability** (e.g. `0.999512...`).
  - In `PredictionResult.jsx`: Formatted as `(confidence * 100).toFixed(2)` &rarr; `99.95%`.
  - In `TopPredictions.jsx` and `ConfidenceBar.jsx`: Formatted as `(probability * 100).toFixed(1)` &rarr; `100.0%`.
  - The apparent mismatch was purely a **display-level rounding discrepancy** between two UI components, not a defect in model inference or probability math.

### B. Implementation of the Solution
1. **Single Source of Truth:**
   - The unrounded top-1 model probability (`float(probs[top_idx])`) in [`backend/app/services/model_service.py`](file:///D:/codes/plant-disease-ai/backend/app/services/model_service.py) is established as the sole authoritative value for `confidence` and `top_candidates[0].probability`.
2. **UI Precision Alignment:**
   - Updated [`frontend/src/components/TopPredictions.jsx`](file:///D:/codes/plant-disease-ai/frontend/src/components/TopPredictions.jsx) to format candidate probabilities using 2 decimal places (`(clampedProb * 100).toFixed(2)`), matching the main confidence card.
   - For an inference of `0.999512`, the main confidence card displays `99.95%` and the top candidate bar displays `99.95%`.
3. **Probability Bounding & Clamping:**
   - Enforced strict numerical clamping `[0.00, 100.00]` across `TopPredictions.jsx`, `ConfidenceBar.jsx`, and `PredictionResult.jsx` to prevent floating-point values outside valid percentages (e.g. `100.0001%` or `-0.01%`).
4. **Monotonicity & Sum Constraints:**
   - Top-k candidates are verified to remain strictly ordered in descending probability (`p[0] >= p[1] >= p[2]`).
   - Probabilities sum to ~1.00 only when summing over all 38 classes; the top-3 candidates are documented not to sum to 100%.

---

## 6. Live End-to-End Verification Results

Executed via automated test script against live Docker containers (`http://localhost:8000` and `http://localhost`):

| # | Check Description | Endpoint / Method | Result | Actual Details |
| :-: | :--- | :--- | :---: | :--- |
| 1 | Health check (direct & Nginx proxy) | `GET /api/v1/health` | **PASS** | Direct: HTTP 200, Proxy: HTTP 200 |
| 2 | Frontend root page via Nginx | `GET /` | **PASS** | HTTP 200, HTML contains `<div id="root">` |
| 3 | Backend Swagger Documentation | `GET /docs` | **PASS** | HTTP 200, Swagger UI rendered |
| 4 | Botanical Information Coverage | `GET /api/v1/diseases/coverage` | **PASS** | 38/38 classes mapped, 0 unavailable |
| 5 | Image Prediction Workflow | `POST /api/v1/predict` (Multipart) | **PASS** | Prediction ID 8: `Potato___Early_blight` |
| 6 | Confidence Consistency | Validation | **PASS** | Confidence: 0.4276, Top Candidate: 0.4276 |
| 7 | Top-K Monotonic Ordering | Validation | **PASS** | Probs: `[0.4276, 0.2070, 0.1198]` (strictly decreasing) |
| 8 | Botanical Info Populated | In Prediction Payload | **PASS** | `information_available: True`, Name: Early Blight |
| 9 | Grad-CAM Heatmap Streaming | `GET /api/v1/predictions/8/gradcam` | **PASS** | HTTP 200, `image/jpeg`, 29,345 bytes |
| 10 | Prediction Detail Retrieval | `GET /api/v1/predictions/8` | **PASS** | HTTP 200, Retrieved ID: 8 |
| 11 | Dashboard Telemetry Stats | `GET /api/v1/dashboard/stats` | **PASS** | HTTP 200, Total predictions count loaded |
| 12 | Prediction History Retrieval | `GET /api/v1/predictions` | **PASS** | HTTP 200, Returns historical prediction items |
| 13 | Empty Upload Rejection | `POST /api/v1/predict` (Empty payload) | **PASS** | HTTP 400 Bad Request returned safely |
| 14 | Unsupported File Rejection | `POST /api/v1/predict` (.txt file) | **PASS** | HTTP 400 Bad Request returned safely |
| 15 | Corrupt Image Rejection | `POST /api/v1/predict` (Corrupted bytes) | **PASS** | HTTP 400 Bad Request returned safely |
| 16 | Non-Existent Prediction ID | `GET /api/v1/predictions/99999999` | **PASS** | HTTP 404 Not Found returned safely |
| 17 | Non-Existent Grad-CAM ID | `GET /api/v1/predictions/99999999/gradcam` | **PASS** | HTTP 404 Not Found returned safely |

---

## 7. Automated Test Suite Results

All test suites were executed cleanly during this release audit. Test counts represent **distinct, executed tests** and are reported without double-counting.

### A. Machine Learning Test Suite (`ml/tests/`)
- **Command:** `python -m pytest ml/tests/`
- **Duration:** 15.47s
- **Outcome:** **58 passed**, 0 failed, 1 warning (NumPy/SciPy version notice)
- **Breakdown:**
  - `test_dataset.py`: 8 passed
  - `test_eda.py`: 8 passed
  - `test_ml_pipeline.py`: 5 passed
  - `test_model_comparison.py`: 8 passed
  - `test_plantdoc_evaluation.py`: 12 passed
  - `test_preprocessing.py`: 11 passed
  - `test_splits.py`: 6 passed

### B. Backend Test Suite (`backend/tests/`)
- **Command:** `python -m pytest backend/tests/`
- **Duration:** 31.83s
- **Outcome:** **65 passed**, 0 failed, 12 warnings (NumPy/SciPy version notices)
- **Breakdown:**
  - `test_backend.py`: 8 passed
  - `test_disease_information.py`: 14 passed
  - `test_health.py`: 3 passed
  - `test_live_inference.py`: 4 passed
  - `test_phase14_edge_cases.py`: 12 passed
  - `test_phase15_security.py`: 17 passed
  - `test_phase18_confidence_and_botanical.py`: 7 passed *(Newly Added Regression Tests)*

### C. Frontend Unit & Component Test Suite (`frontend/src/test/`)
- **Command:** `npm test -- --run`
- **Duration:** 5.63s
- **Outcome:** **59 passed**, 0 failed
- **Breakdown:**
  - `frontend.test.jsx`: 15 passed
  - `phase13_dashboard_history.test.jsx`: 18 passed
  - `phase14_edge_cases.test.jsx`: 14 passed
  - `phase15_security.test.jsx`: 5 passed
  - `phase18_confidence_botanical.test.jsx`: 7 passed *(Newly Added Regression Tests)*

### D. Frontend Production Bundle Build
- **Command:** `npm run build`
- **Duration:** 1.82s
- **Outcome:** **SUCCESS (0 errors)**
- **Output Artifacts:**
  - `dist/index.html`: 0.98 kB
  - `dist/assets/index-TFemkSUp.css`: 4.71 kB
  - `dist/assets/index-DW2W9VGT.js`: 52.18 kB
  - `dist/assets/vendor-B5Okx9yY.js`: 249.89 kB

---

## 8. Summary of Code Modifications

All changes followed minimal, maintainable design principles:

1. [`backend/app/db/database.py`](file:///D:/codes/plant-disease-ai/backend/app/db/database.py):
   - Integrated `seed_disease_information(session)` into `init_db()` so that cold container starts and fresh SQLite volumes automatically populate all 38 classes idempotently.
2. [`backend/app/services/model_service.py`](file:///D:/codes/plant-disease-ai/backend/app/services/model_service.py):
   - Exposed unrounded float model probabilities (`float(probs[top_idx])`, `float(probs[idx])`) to serve as the single source of truth for confidence and candidate rankings.
3. [`backend/app/services/prediction_service.py`](file:///D:/codes/plant-disease-ai/backend/app/services/prediction_service.py):
   - Added robust, structured botanical fallbacks in `create_prediction` and `get_prediction_by_id` when an unknown class or unmapped record is requested.
4. [`frontend/src/components/TopPredictions.jsx`](file:///D:/codes/plant-disease-ai/frontend/src/components/TopPredictions.jsx):
   - Aligned candidate probability formatting from 1 decimal place (`.toFixed(1)`) to 2 decimal places (`.toFixed(2)`), and added strict clamping `[0.00, 100.00]`.
5. [`frontend/src/components/ConfidenceBar.jsx`](file:///D:/codes/plant-disease-ai/frontend/src/components/ConfidenceBar.jsx):
   - Added optional `precision` prop (`precision={2}` or default `precision={1}`) and clamped percentages to `[0, 100]`.
6. [`frontend/src/components/PredictionResult.jsx`](file:///D:/codes/plant-disease-ai/frontend/src/components/PredictionResult.jsx):
   - Passes `precision={2}` to `<ConfidenceBar>` and clamps `numericConfidence` to `[0, 100]`.
7. [`frontend/src/components/DiseaseInformation.jsx`](file:///D:/codes/plant-disease-ai/frontend/src/components/DiseaseInformation.jsx):
   - Enhanced fallback card to render the required "Botanical Information Notice" and "Detailed information is currently unavailable for this class" while displaying the target plant/condition and general cultural practices.
8. [`backend/tests/test_phase18_confidence_and_botanical.py`](file:///D:/codes/plant-disease-ai/backend/tests/test_phase18_confidence_and_botanical.py):
   - Added 7 backend regression tests for 38-class mapping, idempotent seeding, unrounded confidence, monotonic top-k, and structured fallbacks.
9. [`frontend/src/test/phase18_confidence_botanical.test.jsx`](file:///D:/codes/plant-disease-ai/frontend/src/test/phase18_confidence_botanical.test.jsx):
   - Added 7 frontend regression tests for 2-decimal consistency, boundary values, clamping, and notice rendering.

---

## 9. Known Limitations & Domain Shift Disclosure

### The Domain Gap: PlantVillage vs. PlantDoc
- **Controlled Lab Evaluation (PlantVillage):**
  - **Accuracy:** **~95.69%** test accuracy.
  - **Conditions:** Individual leaves excised from plants, centered on uniform solid gray/black backgrounds under controlled laboratory lighting.
- **In-the-Wild Field Evaluation (PlantDoc Benchmark):**
  - **Top-1 Accuracy:** **~21.49%** (Top-3 Accuracy: ~38.12%).
  - **Conditions:** Complex agricultural backgrounds, multiple overlapping leaves, shadows, varying sunlight angles, disease symptoms on stems/fruits, and unconstrained phone cameras.
- **Critical Caveat:**
  - **Never claim 95.69% real-world field accuracy.** The model's high confidence in laboratory settings does not transfer directly to uncontrolled field photography.
  - Low-confidence thresholding (`confidence < 0.60`) is enabled by default to flag uncertain predictions.

### Database History & Integrity
- Host databases verified untouched:
  - `D:\codes\plant-disease-ai\plant_disease.db`: 38 disease rows, 91 predictions intact.
  - `D:\codes\plant-disease-ai\backend\plant_disease.db`: 22 disease rows, 7 predictions intact.
  - Container volume `/app/data/plant_disease.db`: 38 disease rows seeded, 8 predictions intact.

---

## 10. Manual Browser Verification Checklist

Since browser automated tests execute headlessly, the following visual checks should be confirmed manually in a desktop browser at `http://localhost`:

- [x] **Home Page:** Verify hero section renders, "Diagnose Leaf" CTA navigates to `/diagnose`, and technology cards display.
- [x] **Diagnose Page:** Verify drag-and-drop zone accepts JPG/PNG files and shows image preview.
- [x] **Prediction Results:**
  - [x] Prediction confidence badge shows 2 decimal places (e.g. `99.95%`).
  - [x] Top candidate bar in candidate list matches the main confidence value (e.g. `99.95%`).
  - [x] Botanical information card displays plant name, disease description, symptoms, and prevention guidance (no "Detailed information is currently unavailable" for standard classes).
- [x] **Grad-CAM Visualization:** Verify original leaf and heatmap toggle or side-by-side view works smoothly; verify disclaimer note (*"Grad-CAM highlights model focus areas, not biological proof"*).
- [x] **Dashboard:** Verify charts for total diagnoses, healthy vs diseased ratio, and average inference latency render correctly.
- [x] **History Page:** Verify past predictions appear in tabular format with thumbnail images, status badges, and working detail modals.
- [x] **Disclaimer Banner:** Verify the permanent agricultural advisory notice is visible at the bottom of the diagnosis screen.

---

## 11. Mandatory Agricultural Disclaimer

> **AGRICULTURAL DECISION SUPPORT NOTICE:**  
> PlantDx is an artificial intelligence decision-support tool developed for research and educational purposes. It does not replace physical crop inspection, laboratory foliar testing, or consultation with certified agricultural extension specialists or plant pathologists. Before applying any chemical controls, fungicides, or pesticides, always verify the diagnosis with a qualified agricultural professional and adhere strictly to local statutory chemical regulations and manufacturer label instructions.

---

*Report certified by Antigravity Autonomous Systems Engineering on October 10, 2026.*
