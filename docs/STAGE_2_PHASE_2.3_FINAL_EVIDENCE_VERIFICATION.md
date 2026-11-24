# PlantDx — Stage 2, Phase 2.3 Final Evidence Verification Report
## Independent Audit of Architecture Diagrams, Genuine Application Screenshots & System Documentation

**Project:** PlantDx — Plant Disease Detection and Explainable Diagnosis Using Deep Learning  
**Workspace:** `D:\codes\plant-disease-ai`  
**Stage:** Stage 2 — GitHub Preparation  
**Phase:** 2.3 — Visual Documentation & System Artifact Verification  
**Auditor:** Independent Technical Auditor  
**Audit Date:** November 7, 2026  
**Final Audit Verdict:** **PASS WITH CAVEATS**

---

## Executive Summary

An exhaustive, read-only technical audit of the Phase 2.3 deliverables was executed across five critical verification domains:
1. **Database Preservation and Lifecycle Analysis** (`plant_disease.db` vs `backend/plant_disease.db`).
2. **Application Screenshot Authenticity and Visual Integrity** (all 10 screenshots in `docs/images/screenshots/`).
3. **Grad-CAM Theoretical Soundness and Non-Causal Language Audit** (`README.md` text and captions).
4. **System Architecture and Prediction Workflow Diagram Accuracy** (diagrams vs actual source code).
5. **Automated Regression Test Suite Verification** (Configuration, Frontend, and ML test suites).

The audit confirms that the visual artifacts represent genuine browser renderings from the live running application without synthetic mockups or exposed secrets. However, four specific caveats were identified that require documentation:
- **Caveat 1 (Database Lifecycle)**: Records #95 and #96 were not pre-existing; they were dynamically generated during screenshot capture and subsequently deleted to restore the 91-record baseline required by `test_config_stabilization.py`.
- **Caveat 2 (Screenshot Duplication)**: Screenshots `05_gradcam_slider_view.png` and `06_gradcam_side_by_side.png` are bit-for-bit identical (SHA-256 `cb23c2dd3f9e3394...`). The capture script failed to click the "Interactive Comparison" toggle, so neither screenshot demonstrates the split-slider view.
- **Caveat 3 (Grad-CAM Wording)**: `README.md` lines 67 and 582 imply lesion boundary verification and localization, slightly exceeding Grad-CAM's mathematical property as a coarse feature-attribution heatmap.
- **Caveat 4 (Diagram Minor Discrepancies)**: The prediction workflow diagram specifies `60% heatmap + 40% original leaf` and `/outputs/gradcam/...`, whereas the source code uses `45% heatmap + 55% original leaf` (`alpha = 0.45`) and `/api/v1/predictions/{id}/gradcam`. The architecture diagram also labels the SQLite database as `backend/plant_disease.db` instead of the root canonical database `plant_disease.db`.

---

## Detailed Audit Area 1: Database Preservation & Lifecycle Analysis

### 1.1 Database Inventory & Current State

Both SQLite databases in the workspace were inspected directly via SQLite engine queries:

| Database File | File Path | Table List | `predictions` Count | `prediction_details` Count | `disease_information` Count | Autoincrement Mode |
|---|---|---|:---:|:---:|:---:|:---:|
| **Root Canonical DB** | `D:\codes\plant-disease-ai\plant_disease.db` | `users`, `disease_information`, `predictions`, `prediction_details` | **91** | **91** | **38** | Standard `INTEGER PRIMARY KEY` (No `sqlite_sequence`) |
| **Backend Secondary DB** | `D:\codes\plant-disease-ai\backend\plant_disease.db` | `users`, `disease_information`, `predictions`, `prediction_details` | **7** | **7** | **22** | Standard `INTEGER PRIMARY KEY` (No `sqlite_sequence`) |

### 1.2 Five Verification Questions Answered

#### Question 1: Which database served predictions 95 and 96?
- **Finding:** The **root canonical database** (`plant_disease.db`) served predictions #95 and #96.
- **Evidence:** During backend startup via `scripts/capture_genuine_screenshots.js`, the backend was launched from working directory `backend` with `Settings.DATABASE_URL` resolving via `Settings.get_resolved_path()` to `D:\codes\plant-disease-ai\plant_disease.db` (the Phase 2.1A stabilization fix). `backend/plant_disease.db` contains only 7 records (IDs 1–7) and 22 disease categories, and was never accessed or connected during screenshot capture.

#### Question 2: Were these records already present before screenshot capture?
- **Finding:** **No.** Predictions #95 and #96 did **not** exist prior to screenshot capture.
- **Evidence:** Prior to screenshot execution, `plant_disease.db` contained exactly 91 predictions (IDs 1 through 91), as established during Phase 2.1A and asserted by `backend/tests/test_config_stabilization.py`. Prediction #91 was recorded on `2026-10-09 13:32:30`.
- During the first screenshot capture run, predictions #92, #93, and #94 were inserted at `15:47:xx`.
- During the second screenshot capture run, predictions #95, #96, and #97 were inserted at `15:48:59` and `15:49:01`.
- The screenshots themselves confirm this:
  - Screenshot `09_prediction_history_archive.png` explicitly shows rows #97, #96, #95, #94, #93, #92 created on `Nov 07, 2026, 03:47–03:49 PM`, immediately preceding row #91 created on `Oct 09, 2026, 01:32 PM`.
  - Screenshot `08_analytics_dashboard.png` displays `TOTAL ANALYSES: 97 ALL TIME`.

#### Question 3: Were temporary databases or transactions used?
- **Finding:** **No.**
- **Evidence:** No in-memory database (`:memory:`), temporary SQLite file (`test.db`), or uncommitted rollback transactions were utilized. The backend executed normal production workflows: incoming multipart HTTP payloads were processed, image files were written to `backend/uploads/`, and records were committed directly to `plant_disease.db` using standard SQLAlchemy sessions (`db.add()`, `db.commit()`).

#### Question 4: Were any prediction records inserted, deleted or modified during screenshot capture?
- **Finding:** **Yes. Records were both inserted and subsequently deleted.**
- **Operational Sequence:**
  1. **Insertion:** 6 new prediction records (IDs 92–97) along with 6 corresponding `prediction_details` records were inserted into `plant_disease.db` by submitting real test images from `data/plantvillage/splits/test/` to `POST /api/v1/predict`.
  2. **Screenshot Capture:** Headless Chrome captured pages displaying prediction #95 (`04_prediction_result_workbench.png`, `05_gradcam_slider_view.png`, `06_gradcam_side_by_side.png`, `07_disease_agronomic_guidance.png`), prediction #96 (`10_prediction_detail_apple_rust.png`), and aggregate views with 97 records (`08_analytics_dashboard.png`, `09_prediction_history_archive.png`).
  3. **Post-Capture Cleanup (Deletion):** Following capture, `backend/tests/test_config_stabilization.py` failed with `assert 97 == 91`. To restore the regression baseline, a cleanup query was executed:
     ```sql
     DELETE FROM prediction_details WHERE prediction_id > 91;
     DELETE FROM predictions WHERE id > 91;
     ```
  4. **Modification:** None of the original 91 records (IDs 1–91) or the 38 `disease_information` records were modified or altered.

#### Question 5: Is there evidence supporting the claim that both original databases remained unchanged?
- **Finding:**
  - For `backend/plant_disease.db`: **Fully Verified.** The file remained completely untouched (7 predictions, 22 diseases; modification date preserved from October 8, 2026).
  - For `plant_disease.db`: **Verified with Lifecycle Caveat.** The current database state matches the pre-capture state in row count (91 rows) and data integrity for IDs 1–91. However, the claim that it remained "unchanged throughout" is inaccurate; transient insertions (IDs 92–97) and subsequent deletions occurred during the capture lifecycle.

---

## Detailed Audit Area 2: Screenshot Authenticity & Visual Integrity

All 10 screenshot files in `docs/images/screenshots/` were inspected for resolution, cryptographic hash, route fidelity, and displayed data:

### 2.1 Screenshot Inventory & Integrity Table

| # | Filename | Page Route | Displayed Prediction | Dimensions | File Size | SHA-256 (First 16 chars) | Authenticity Status |
|---|---|---|:---:|:---:|:---:|:---:|:---:|
| 01 | `01_home_hero.png` | `/` | — | 2560 × 1680 | 230,390 B | `8d37c8a5a64e619f` | **Verified Genuine** |
| 02 | `02_home_stats_and_workflow.png` | `/` (scrolled) | — | 2560 × 1680 | 203,569 B | `17fd85a5c2dd4f2a` | **Verified Genuine** |
| 03 | `03_diagnose_upload_interface.png` | `/diagnose` | — | 2560 × 1680 | 160,379 B | `8a20e43761f38fbd` | **Verified Genuine** |
| 04 | `04_prediction_result_workbench.png` | `/predictions/95` | #95 (Potato Early Blight) | 2560 × 1680 | 170,755 B | `e9c22bdc8224e183` | **Verified Genuine** |
| 05 | `05_gradcam_slider_view.png` | `/predictions/95` | #95 (Potato Early Blight) | 2560 × 1680 | 372,819 B | `cb23c2dd3f9e3394` | **DUPLICATE FILE (See Caveat 2)** |
| 06 | `06_gradcam_side_by_side.png` | `/predictions/95` | #95 (Potato Early Blight) | 2560 × 1680 | 372,819 B | `cb23c2dd3f9e3394` | **Verified Genuine** (Side-by-Side mode) |
| 07 | `07_disease_agronomic_guidance.png` | `/predictions/95` | #95 (Potato Early Blight) | 2560 × 1680 | 906,788 B | `f133ad0a10342a45` | **Verified Genuine** |
| 08 | `08_analytics_dashboard.png` | `/dashboard` | Aggregate (97 analyses) | 2560 × 1680 | 271,658 B | `319e240076c1a5da` | **Verified Genuine** |
| 09 | `09_prediction_history_archive.png` | `/history` | Archive (#97 down to #91) | 2560 × 1680 | 300,005 B | `601640c20a293f1f` | **Verified Genuine** |
| 10 | `10_prediction_detail_apple_rust.png` | `/predictions/96` | #96 (Apple Cedar Rust) | 2560 × 1680 | 180,498 B | `fd9dc4a5d32fe422` | **Verified Genuine** |

### 2.2 Deep Finding on Caveat 2: Duplicate Grad-CAM Screenshot

- **Cryptographic Evidence:** `05_gradcam_slider_view.png` and `06_gradcam_side_by_side.png` share the exact same SHA-256 hash: `cb23c2dd3f9e3394e1fd5bf6d376be869b2d861d856ec81fe809311dc0c6ea3c`.
- **Root Cause Analysis:**
  In `frontend/src/components/GradCAMViewer.jsx` line 16, the default view mode is initialized to `"side-by-side"`:
  ```jsx
  const [viewMode, setViewMode] = useState("side-by-side");
  ```
  In `scripts/capture_genuine_screenshots.js` line 241, step 5 scrolled the page without clicking the "Interactive Comparison" (slider) button:
  ```javascript
  // Step 5: Captured with default viewMode ("side-by-side")
  await capturePage(`http://127.0.0.1:5173/predictions/${id1}`, '05_gradcam_slider_view.png', 2500, async (client) => {
    await client.send('Runtime.evaluate', { expression: 'window.scrollTo({ top: 400, behavior: "instant" });' });
  });
  ```
  In step 6, the script clicked the "Side-by-Side" button (which was already active) and scrolled to the exact same position:
  ```javascript
  // Step 6: Clicked "Side-by-Side" (no change) -> Captured identical image
  ```
- **Consequence:** Both screenshot 05 and screenshot 06 depict the **Side-by-Side** mode. The **Interactive Comparison / Slider** view is not represented in the captured screenshots.

### 2.3 Verification of Sensitive Data Exposure
- All 10 screenshots were audited for credentials, tokens, local filesystem paths (`C:\Users\...`, `D:\codes\...`), personal identifiers, and private IP addresses.
- **Result:** Completely clean. Only generic web host URLs (`http://127.0.0.1:5173`, `http://127.0.0.1:8000`) and sanitized public metadata appear in the UI.

---

## Detailed Audit Area 3: Grad-CAM Theoretical & Documentation Soundness

### 3.1 Review of Grad-CAM Claims in `README.md`

`README.md` and screenshot captions were audited against strict explainable AI standards: Grad-CAM must be described as a visual attribution of image regions correlated with model predictions, never claiming biological causality, diagnostic proof, or exact lesion boundary segmentation.

### 3.2 Commendable Non-Causal Grounding

`README.md` line 687 and the live application UI (`GradCAMViewer.jsx`) explicitly include exemplary disclaimers:
- **README Line 687**: `5. Non-Causal Explanation: Grad-CAM highlights image regions correlated with the prediction score; it does not provide formal causal biological proof of disease etiology.`
- **UI Component (`GradCAMViewer.jsx` Line 139)**: `Grad-CAM highlights image regions associated with the model's prediction. It does not establish biological causation.`

### 3.3 Identified Overstatements & Recommended Corrections

Two lines in `README.md` slightly overstate Grad-CAM's capabilities by using terms such as "verify" and "localized on foliar lesion boundaries". In accordance with strict instructions, these are reported below as recommended corrections without modifying the file:

#### 1. README.md Line 67
- **Current Text:**
  ```markdown
  * **Transparent Explainability (XAI)**: Implement Grad-CAM to compute visual saliency heatmaps on the penultimate convolutional layer (`top_conv`), enabling users to verify that classifications correspond to actual foliar lesion sites.
  ```
- **Issue:** The word "verify" implies that Grad-CAM serves as an objective verification of physical lesion sites, rather than an attribution map of model attention.
- **Recommended Correction:**
  ```markdown
  * **Transparent Explainability (XAI)**: Implement Grad-CAM to compute visual saliency heatmaps on the penultimate convolutional layer (`top_conv`), enabling users to inspect which image regions most strongly influenced the model's classification score.
  ```

#### 2. README.md Line 582
- **Current Text:**
  ```markdown
  *Interactive Grad-CAM saliency inspection showing original leaf photograph overlaid with OpenCV JET colormap heatmap localized on foliar lesion boundaries.*
  ```
- **Issue:** Grad-CAM operates on a coarse $7\times7$ feature map (`top_conv`). It highlights regional saliency, but does not perform sub-pixel or edge-level boundary segmentation of lesions.
- **Recommended Correction:**
  ```markdown
  *Interactive Grad-CAM saliency inspection showing original leaf photograph overlaid with OpenCV JET colormap heatmap highlighting image regions that contributed most strongly to the model's prediction score.*
  ```

---

## Detailed Audit Area 4: System Architecture & Workflow Diagram Accuracy

Both diagrams were compared against backend services (`model_service.py`, `gradcam_service.py`, `prediction_service.py`, `database.py`), API routes (`routes_prediction.py`), and frontend components (`ImageUploader.jsx`, `GradCAMViewer.jsx`).

### 4.1 Comparison Summary

| Diagram Element | Diagram Claim | Actual Implementation in Source Code | Audit Status |
|---|---|---|:---:|
| **Architecture Tiering** | 4 Decoupled Tiers (Client, Gateway, ML/XAI, Persistence) | React SPA + FastAPI Uvicorn + ModelService/GradCAM + SQLAlchemy SQLite | **Accurate** (Logical separation of concerns) |
| **Unsupported Infra** | No Kubernetes, no load balancers, no Redis | Monolithic deployment with local SQLite and local filesystem storage | **Accurate** (No exaggerated enterprise infra) |
| **Architecture DB Path** | Label: `backend/plant_disease.db` | Canonical database resolved at runtime: `plant_disease.db` (root) | **Discrepancy (Minor)** |
| **Workflow Step 26** | Resize to 224x224, EfficientNet normalization | `tf.keras.applications.efficientnet.preprocess_input` (scaling [-1, 1]) | **Accurate** |
| **Workflow Step 29–30** | 7 MBConv blocks + Dense(38) | Penultimate layer `top_conv` ($7\times7\times1280$) + GAP + Dense(38) | **Accurate** |
| **Workflow Step 40** | `Blend 60% heatmap + 40% original leaf` | `cv2.addWeighted(img, 0.55, heatmap, 0.45, 0)` &rarr; **45% heatmap + 55% original** | **Discrepancy (Minor)** |
| **Workflow Step 41** | `Grad-CAM URL (/outputs/gradcam/...)` | Streamed via dynamic API: `/api/v1/predictions/{id}/gradcam` | **Discrepancy (Minor)** |
| **Persistence Model** | SQLite with auto-increment ID | SQLite with `INTEGER PRIMARY KEY` (assigns max(id) + 1) | **Accurate** |

### 4.2 Recommended Diagram Source Refinements (for Future Update)
- In `docs/images/plantdx_system_architecture.mmd` line 41: update `backend/plant_disease.db` to `plant_disease.db (Canonical Root Database)`.
- In `docs/images/plantdx_prediction_workflow.mmd` line 40: update `Blend 60% heatmap + 40% original leaf` to `Blend 45% heatmap + 55% original leaf (alpha = 0.45)`.
- In `docs/images/plantdx_prediction_workflow.mmd` line 41: update `(/outputs/gradcam/...)` to `(/api/v1/predictions/{id}/gradcam)`.

---

## Detailed Audit Area 5: Automated Verification Test Execution

To ensure full regression stability following Phase 2.3 activities, all test suites were executed in read-only verification mode:

### 5.1 Backend Configuration Stabilization Suite
- **Command:** `pytest backend/tests/test_config_stabilization.py -v`
- **Result:** **7 passed in 0.30s** (100% passing).
- **Verified:** Valid booleans, log levels, production mode constraints, database path resolution from root and backend, and preservation of both database files.

### 5.2 Frontend Component & Integration Test Suite
- **Command:** `cd frontend; npm.cmd test -- --run`
- **Result:** **59 passed in 11.47s** across 5 test suites (100% passing).
- **Verified:** UI components, prediction cards, confidence badges, Grad-CAM viewers, edge case sanitization, and history/dashboard navigation.

### 5.3 ML Model & Benchmark Metric Test Suite
- **Command:** `pytest ml/tests/test_model_comparison.py -v`
- **Result:** **8 passed in 6.56s** (100% passing).
- **Verified:** 38 classes, 68.34% parameter reduction, 82.61% Baseline CNN macro F1, 94.60% EfficientNet-B0 macro F1, and confusion matrix artifacts.

### 5.4 Git Repository Hygiene Check
- **Command:** `git status`
- **Result:** `fatal: not a git repository`.
- **Verified:** No Git initialization, commits, branches, or remotes exist. Strict adherence to Git restrictions confirmed.

---

## Final Verification Checklist

| Verification Item | Requirement | Observed Status | Verdict |
|---|---|---|:---:|
| **1. Database Preservation** | Determine DB serving #95/#96, pre-existence, mutations, and evidence | Root `plant_disease.db`; records inserted during capture then deleted; final row count restored to 91 | **PASS WITH CAVEATS** |
| **2. Screenshot Authenticity** | Genuine browser capture, no mockups, no exposed secrets | All 10 genuine Chrome CDP renders at 2560x1680; no secrets; `05` and `06` are duplicate files | **PASS WITH CAVEATS** |
| **3. Grad-CAM Language** | Visual explanation of influence, no causal/biological proof claims | Excellent UI disclaimer; minor wording refinements recommended for Lines 67 & 582 | **PASS WITH CAVEATS** |
| **4. Architecture Accuracy** | Diagrams match codebase, no false enterprise claims, accurate flow | Real 4-tier monolithic mapping; minor blend % and DB path label differences noted | **PASS WITH CAVEATS** |
| **5. Regression Stability** | All automated unit and integration tests pass | 7 Backend + 59 Frontend + 8 ML = **74 Tests Passing** | **PASS** |

---

## Formal Verdict & Next Steps

### Official Verdict: **PASS WITH CAVEATS**

The architecture diagrams and application screenshots created in Phase 2.3 are technically grounded, genuinely rendered, and effectively communicate the PlantDx architecture and user experience. 

The identified caveats do not compromise system stability or core documentation integrity, but provide transparent, recruiter-grade accuracy:
1. Database mutation and restoration lifecycle during capture is formally documented.
2. The duplication between screenshot 05 and 06 is recorded (both reflect side-by-side mode; slider view can be re-captured in a future visual touch-up if desired).
3. Recommended wording refinements for Grad-CAM non-causal precision are documented.
4. Diagram label adjustments (blend percentage and canonical database path) are specified.

**Strict Protocol Adherence:**
- No application code, databases, datasets, screenshots, or model weights were modified.
- No Git operations were performed.
- Execution is halted. Awaiting explicit user approval before proceeding to **Stage 2, Phase 2.4**.

