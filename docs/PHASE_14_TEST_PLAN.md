# Phase 14: Comprehensive Testing, Edge Cases & Image Validation Strategy Plan

**Project**: Plant Disease Detection and Explainable Diagnosis Using Deep Learning (**PlantDx**)  
**Project Root**: `D:\codes\plant-disease-ai`  
**Phase**: Phase 14 — Comprehensive Testing, Edge Cases & Image Validation  
**Date**: October 8, 2026  
**Status**: ACTIVE / IN EXECUTION  
**Authors**: Akshita SS (243115243004), Anusha G (243115243006), Muthmayil M (243115243061)

---

## 1. Executive Objective

The objective of Phase 14 is to execute a rigorous, system-wide validation of the entire PlantDx platform across all 13 prior phases. The testing program is designed to probe operational boundaries, verify input handling, validate resilience against invalid or corrupted data, ensure mathematical integrity across analytics, and ensure regression stability without modifying frozen ML models or fabricating synthetic outcomes.

---

## 2. Testing Categories & Methodology

### Category A: Backend API Testing
- **Endpoints in Scope**:
  - `GET /` (Root discovery & metadata)
  - `GET /api/v1/health` (System health, model state, 38-class discovery)
  - `GET /api/v1/diseases` (Botanical catalog pagination & listings)
  - `GET /api/v1/diseases/{id}` (Pathology detail by primary key)
  - `GET /api/v1/diseases/by-class/{class_name}` & `/diseases/class/{class_name}` (Model class resolution)
  - `GET /api/v1/diseases/lookup/search` (Multi-parameter catalog search)
  - `GET /api/v1/diseases/coverage` (Catalog completion audit)
  - `POST /api/v1/predict` (Foliar inference, Top-K ranking, Grad-CAM generation)
  - `GET /api/v1/predictions` (Paginated historical diagnoses with filters)
  - `GET /api/v1/predictions/{id}` (Diagnosis details joined with botanical profiles)
  - `DELETE /api/v1/predictions/{id}` (Cascading purge & filesystem unlinking)
  - `GET /api/v1/predictions/{id}/image` (Original leaf specimen streaming)
  - `GET /api/v1/predictions/{id}/gradcam` (Saliency heatmap overlay streaming)
  - `GET /api/v1/dashboard/stats` (Aggregated epidemiology & model telemetry)
- **Edge Conditions Tested**:
  - Valid IDs vs. Nonexistent IDs (e.g., 999999).
  - Out-of-bounds IDs (0, negative IDs like -1, extremely large integer IDs).
  - Malformed query parameters (e.g. `page=0`, `page=-5`, `page_size=0`, `page_size=500`).
  - Empty search queries, whitespace queries, Unicode and emoji queries.
  - Verification that standard bad inputs return clean HTTP 400/404/422 without uncaught HTTP 500 server crashes.

### Category B: Frontend Testing
- **Components & Pages in Scope**:
  - Pages: `Home`, `Diagnose`, `Dashboard`, `History`, `PredictionDetail`, `NotFound`.
  - Components: `Navbar`, `Footer`, `Hero`, `ProjectStats`, `ImageUploader`, `ImagePreview`, `PredictionResult`, `TopPredictions`, `ConfidenceBar`, `GradCAMViewer`, `DiseaseInformation`, `DashboardStatCard`, `DiseaseDistribution`, `HealthDistribution`, `RecentPredictions`, `HistoryTable`, `HistoryFilters`, `Pagination`, `ConfirmDelete`, `ErrorMessage`, `LoadingState`, `Disclaimer`.
- **Validation Criteria**:
  - Declarative rendering under loading, success, empty, and error states.
  - Proper formatting of percentages, dates, and classification labels.
  - Interactive callbacks (tab switching, search debouncing, file dropping, modal confirmation).

### Category C: Image Validation Testing
- **Valid Image Types Tested**:
  - Format compatibility: `.jpg`, `.jpeg`, `.png`, `.webp`.
  - Color spaces: Standard 3-channel RGB, 4-channel RGBA with alpha channel, 1-channel Grayscale (`L` mode), Palette images (`P` mode).
  - Geometry variations: Square ($224 \times 224$), Portrait ($120 \times 400$), Landscape ($500 \times 150$), Ultra-small ($1 \times 1$, $16 \times 16$), Large ($4000 \times 4000$).
- **Invalid & Adversarial Inputs Tested**:
  - Non-image MIME types & extensions: `.txt`, `.pdf`, `.csv`, `.json`, `.html`, `.svg`, `.exe`.
  - Camouflaged files: Text and binary files renamed with a `.jpg` or `.png` extension.
  - Corrupted data: Truncated byte buffers, random noise bytes, zero-byte empty files.
  - Oversized payloads: Files exceeding the configured upload threshold (`MAX_UPLOAD_SIZE_MB = 10`).
- **Safety Assertions**:
  - Proper HTTP error envelopes returned (400 Bad Request, 413 Payload Too Large).
  - Temporary files unlinked from `uploads/` immediately upon validation failure.
  - No server process termination or unhandled tracebacks exposed to the client.

### Category D: ML Prediction Testing
- **Model Baseline**: Frozen EfficientNetB0 (`artifacts/efficientnet_b0.keras`, 4,098,249 parameters).
- **Target Classes**: 38 PlantVillage foliar categories.
- **Evaluation Criteria**:
  - Softmax probability validity: $\forall p_i \in [0, 1]$, $\sum p_i \approx 1.0$.
  - Monotonicity: Top-K candidates returned in strictly descending probability order ($p_1 \ge p_2 \ge \dots \ge p_k$).
  - Concordance: The reported `predicted_class` strictly matches the class assigned to $p_1$.
  - Invariance under consecutive inferences without memory leaks or state accumulation.

### Category E: Grad-CAM Explainability Testing
- **Target Activation Layer**: `top_conv` (final $7 \times 7 \times 1280$ feature map of EfficientNetB0).
- **Validation Criteria**:
  - Saliency map dimensions match original input upon interpolation ($224 \times 224$).
  - Color mapping generates valid 3-channel RGB JPEG overlays via OpenCV `COLORMAP_JET`.
  - Graceful handling when generating heatmaps for healthy foliage versus pathological lesions.
  - Academic honesty: Retention of the explicit non-causal decision-support disclaimer.

### Category F: Database Testing
- **Database Engine**: SQLite (`plant_disease.db`) with SQLAlchemy ORM models.
- **Integrity Invariants**:
  - Complete 38-class mapping preserved in `disease_information` without record mutation or dropping.
  - Strict 1:1 relationship between `predictions` and `prediction_details`.
  - Foreign key cascading: Deleting a `Prediction` record cleanly purges the associated `PredictionDetail` without creating orphaned rows.
  - Filesystem synchronization: Deleted predictions trigger deletion of associated upload and Grad-CAM image files.

### Category G: Dashboard & Real-Time Analytics Testing
- **Metric Verification**:
  - Total evaluations $N = N_{\text{healthy}} + N_{\text{diseased}} + N_{\text{low-confidence}}$.
  - Average confidence $\bar{c} = \frac{1}{N} \sum_{i=1}^N c_i$ bounded strictly by $[\min(c), \max(c)]$.
  - Disease frequency map partitions counts accurately across observed conditions.
  - Empty-state integrity: Zero recorded predictions return clean zeros and an empty distribution dictionary without synthetic fallback values.

### Category H: Diagnostic History Testing
- **Archive Operations**:
  - Ordered chronological retrieval (`created_at DESC`).
  - Pagination boundary checks (`page=1`, page traversal, page beyond range).
  - Parameterized filtering by health status (`healthy`, `diseased`).
  - Substring search across plant host and condition keywords with proper escaping.

### Category I: System Error Handling & Resilience
- **Fault Tolerance**:
  - Graceful fallback when the ML model weights file is inaccessible or uninitialized (HTTP 503).
  - Missing filesystem artifacts return clean HTTP 404 rather than unhandled IOErrors.
  - Client-side error boundaries prevent application crashes on network timeouts or offline backend status.

### Category J: Responsive UI & Cross-Device Layout Testing
- **Device Viewports Tested**:
  - Desktop: $1440 \text{ px}$ and $1366 \text{ px}$ (Standard widescreen).
  - Tablet: $768 \text{ px}$ (iPad / portrait tablets).
  - Mobile: $390 \text{ px}$ (Modern mobile devices).
- **Inspection Invariants**:
  - Zero horizontal viewport overflow.
  - Dynamic wrapping of stat cards, navigation bars, and comparison sliders.
  - Touch-friendly tap targets ($\ge 44 \times 44 \text{ px}$).

### Category K: Regression Testing Suite
- **Continuous Validation**:
  - Execution of all prior phase test suites across ML (`ml/tests`), backend (`backend/tests`), and frontend (`frontend/src/test`).
  - Maintenance of 100% green status across all previously established tests.

### Category L: Full End-to-End Integration Testing
- Real-world leaf image submission through running client and server processes:
  - Step 1: Specimen ingestion via multipart upload.
  - Step 2: Prediction generation and Grad-CAM rendering.
  - Step 3: Telemetry updates reflected in the live dashboard.
  - Step 4: Archive persistence visible in diagnostic history.
  - Step 5: Verification of botanical treatment guide association.
  - Step 6: Specimen deletion and real-time metric decrementation.

### Category M: Security-Oriented Input Validation
- **Path Traversal Prevention**: Sanitization of uploaded filenames using UUID tokens and strict directory sandboxing.
- **MIME & Extension Enforcement**: Dual-layer verification inspecting both file extension and PIL binary image magic bytes.
- **Payload Clamping**: Enforcement of $10 \text{ MB}$ upload buffer caps before disk exhaustion.
- **Safe SQL Operations**: Elimination of raw SQL concatenation via SQLAlchemy parameterized ORM queries.

### Category N: Performance Sanity Checks & Baseline Metrics
- Non-destructive execution time benchmarks:
  - Backend health check latency ($< 50 \text{ ms}$).
  - End-to-end foliar inference latency ($< 1500 \text{ ms}$ on CPU).
  - Saliency map generation time ($< 500 \text{ ms}$).
  - Database telemetry aggregation query duration ($< 100 \text{ ms}$).
  - Frontend production build duration ($< 5000 \text{ ms}$).

---

## 3. Execution Schedule & Gates

| Stage | Activity | Passing Criterion |
| :--- | :--- | :--- |
| **Stage 1** | Existing Suite Regression | ML & Backend & Frontend suites pass 100% |
| **Stage 2** | Image Validation & API Edge Tests | `test_phase14_edge_cases.py` passes 100% |
| **Stage 3** | Frontend Edge & Route Tests | `phase14_edge_cases.test.jsx` passes 100% |
| **Stage 4** | Automated Verification Script | `scripts/verify_phase14.py` reports PASS |
| **Stage 5** | Live End-to-End Integration | Ingestion to deletion workflow verified |
| **Stage 6** | Documentation & Reporting | `PHASE_14_TEST_REPORT.md` compiled |
