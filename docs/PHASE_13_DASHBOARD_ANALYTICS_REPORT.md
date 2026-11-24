# Phase 13 Report: Telemetry Dashboard & Real-Time Diagnostic Analytics

**Project**: Plant Disease Detection and Explainable Diagnosis Using Deep Learning (**PlantDx**)  
**Project Root**: `D:\codes\plant-disease-ai`  
**Phase**: Phase 13 — Dashboard & Real-Time Diagnostic Analytics  
**Date**: October 8, 2026  
**Status**: **COMPLETE**  
**Authors**: Akshita SS (243115243004), Anusha G (243115243006), Muthmayil M (243115243061)

---

## 1. Executive Summary

Phase 13 establishes the operational intelligence, historical monitoring, and aggregate epidemiological telemetry layer of the **PlantDx** system. Building upon the verified EfficientNetB0 classification pipeline (Phase 10), the 38-class relational botanical knowledge base (Phase 11), and the client diagnosis workflow (Phase 12), Phase 13 provides agricultural stakeholders and researchers with real-time insight into:
1. **Aggregated Diagnostic Telemetry**: Quantitative tracking of total specimens evaluated, proportions of healthy versus pathological foliage, and model confidence distributions without synthetic or fabricated data.
2. **Empirical Pathogen Frequency Analysis**: Dynamic frequency distribution ranking observed crop disorders and identifying prevalent foliar diseases.
3. **Historical Audit & Inspection**: Comprehensive, searchable, and filterable diagnostic history with pagination and individual record lifecycle controls (inspection and cascading deletion).
4. **End-to-End Explainable Retrospective**: Detailed diagnosis view linking past classifications with top-k probability distributions, Grad-CAM heatmaps, and botanical pathology management guidelines.

---

## 2. Architecture & Data Flow

The Phase 13 analytics architecture adheres strictly to the decoupled, verifiable design of the PlantDx platform:

```text
┌────────────────────────────────────────────────────────────────────────┐
│                   React 19 Frontend (Vite Client)                      │
│                                                                        │
│   ┌────────────────────┐   ┌─────────────────────┐   ┌───────────────┐ │
│   │   Dashboard.jsx    │   │     History.jsx     │   │Prediction...jsx││
│   │ (Metrics & Charts) │   │ (Search & Filters)  │   │(Detail & Grad)│ │
│   └─────────┬──────────┘   └──────────┬──────────┘   └───────┬───────┘ │
└─────────────┼─────────────────────────┼──────────────────────┼─────────┘
              │                         │                      │
              ▼                         ▼                      ▼
┌────────────────────────────────────────────────────────────────────────┐
│                     FastAPI REST Service (v1 APIs)                     │
│                                                                        │
│  GET /dashboard/stats       GET /predictions       GET /predictions/{id}│
│                             DELETE /predictions/{id}                    │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│               SQLite Relational Engine (SQLAlchemy ORM)                │
│                                                                        │
│   ┌───────────────────────┐            ┌───────────────────────────┐   │
│   │      predictions      │◄───────────┤    prediction_details     │   │
│   │ (Class, Plant, Conf)  │ 1        1 │ (Top-K JSON, Grad-CAM Path│   │
│   └───────────┬───────────┘            └───────────────────────────┘   │
│               │                                                        │
│               ▼                                                        │
│   ┌───────────────────────┐                                            │
│   │  disease_information  │                                            │
│   │ (38 Curated Profiles) │                                            │
│   └───────────────────────┘                                            │
└────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Backend Analytics & History API Endpoints

All telemetry endpoints are exposed under `/api/v1/` and operate directly on persistent SQLite tables:

### 3.1 Aggregated Dashboard Statistics (`GET /api/v1/dashboard/stats`)
- **Controller**: `routes_prediction.py` &rarr; `PredictionService.get_dashboard_stats(db)`
- **Schema**: `DashboardStats`
- **Output Parameters**:
  - `total_predictions` (int): Total foliar evaluations on record.
  - `healthy_count` (int): Number of evaluations classified as healthy foliage.
  - `diseased_count` (int): Number of evaluations with identified pathology.
  - `low_confidence_count` (int): Inferences where the top candidate probability fell below the operational confidence threshold ($< 0.60$).
  - `average_confidence` (float): Arithmetic mean of top-1 probabilities ($\frac{1}{N} \sum_{i=1}^N c_i$).
  - `min_confidence` / `max_confidence` (float): Probability boundaries of the recorded sample set.
  - `disease_distribution` (dict): Key-value dictionary mapping condition names to observed frequencies.
- **Data Integrity**: When zero records exist, the endpoint returns explicit zero counts and an empty distribution dictionary—strictly rejecting synthetic filler metrics.

### 3.2 Paginated Diagnostic History (`GET /api/v1/predictions`)
- **Query Parameters**:
  - `page` (int, default 1): 1-indexed page selector.
  - `page_size` (int, default 20): Maximum items returned per page.
  - `status` (string, optional): Filter by `"healthy"` or `"diseased"`.
  - `search` (string, optional): Substring query applied across `plant_name`, `disease_name`, and `predicted_class`.
- **Response Structure**: `ApiResponse[List[PredictionHistoryItem]]` accompanied by HTTP header `X-Total-Count` conveying the unpaginated match count.

### 3.3 Historical Prediction Detail (`GET /api/v1/predictions/{id}`)
- Retrieves the complete diagnostic breakdown for a historical specimen.
- Dynamically joins `predictions` and `prediction_details` with the authoritative `disease_information` table via `DiseaseService.get_by_model_class`.
- Populates top candidate probabilities and stream URLs for both the original uploaded leaf (`/image`) and the precomputed Grad-CAM visualization (`/gradcam`).

### 3.4 Deletion & Dynamic Recalculation (`DELETE /api/v1/predictions/{id}`)
- Removes database records in `predictions` and automatically cascades to `prediction_details`.
- Unlinks physical upload and Grad-CAM image artifacts from the filesystem.
- Future invocations of `/api/v1/dashboard/stats` dynamically decrement counts in real time.

---

## 4. Frontend Component System

The client user interface provides a responsive, accessible dashboard implemented in React 19:

| Component | File Location | Responsibility |
| :--- | :--- | :--- |
| **`Dashboard`** | [`frontend/src/pages/Dashboard.jsx`](file:///d:/codes/plant-disease-ai/frontend/src/pages/Dashboard.jsx) | Primary analytics page coordinating stats loading, error boundaries, empty states, and layout. |
| **`DashboardStatCard`** | [`frontend/src/components/DashboardStatCard.jsx`](file:///d:/codes/plant-disease-ai/frontend/src/components/DashboardStatCard.jsx) | High-contrast KPI tile featuring agricultural iconography, semantic tags, and accent borders. |
| **`DashboardStats`** | [`frontend/src/components/DashboardStats.jsx`](file:///d:/codes/plant-disease-ai/frontend/src/components/DashboardStats.jsx) | Modular analytics grid providing quick summary metrics and disease frequencies. |
| **`DiseaseDistribution`** | [`frontend/src/components/DiseaseDistribution.jsx`](file:///d:/codes/plant-disease-ai/frontend/src/components/DiseaseDistribution.jsx) | Ranked bar visualization displaying relative prevalence and percentages per identified pathogen. |
| **`HealthDistribution`** | [`frontend/src/components/HealthDistribution.jsx`](file:///d:/codes/plant-disease-ai/frontend/src/components/HealthDistribution.jsx) | Visual proportion meter contrasting Healthy, Diseased, and Uncertain foliar evaluations. |
| **`RecentPredictions`** | [`frontend/src/components/RecentPredictions.jsx`](file:///d:/codes/plant-disease-ai/frontend/src/components/RecentPredictions.jsx) | Specimen activity feed with timestamp formatting, status chips, and one-click inspection links. |
| **`History`** | [`frontend/src/pages/History.jsx`](file:///d:/codes/plant-disease-ai/frontend/src/pages/History.jsx) | Complete historical archive table with live status filtering, keyword debouncing, and pagination. |
| **`PredictionDetail`** | [`frontend/src/pages/PredictionDetail.jsx`](file:///d:/codes/plant-disease-ai/frontend/src/pages/PredictionDetail.jsx) | Deep-dive diagnostic view combining prediction result, Top-K list, GradCAMViewer, and botanical guidance. |
| **`ConfirmDelete`** | [`frontend/src/components/ConfirmDelete.jsx`](file:///d:/codes/plant-disease-ai/frontend/src/components/ConfirmDelete.jsx) | Accessible confirmation dialog preventing accidental deletion of historical records. |

---

## 5. Verification & Test Execution

Phase 13 verification was validated across three automated test tiers:

### 5.1 Standalone 10-Point Verification Script
The dedicated script [`scripts/verify_phase13_dashboard.py`](file:///d:/codes/plant-disease-ai/scripts/verify_phase13_dashboard.py) executes automated validation against the live application context:
1. **Database & Table Readiness**: Verified connection to SQLite database and presence of 38 catalog profiles.
2. **Baseline Stats Integrity**: Verified `/api/v1/dashboard/stats` returns accurate non-hallucinated baseline counts.
3. **Multi-Specimen Ingestion**: Ingested isolated test cases across Healthy, Diseased, and Low-Confidence conditions.
4. **Aggregate Telemetry Math**: Confirmed exact arithmetic calculation for total count, healthy proportion, diseased proportion, low-confidence tracking, and confidence range ($[\text{min}, \text{max}]$).
5. **Pathogen Distribution Mapping**: Confirmed distinct condition mapping and frequencies for all ingested pathogens.
6. **History API Pagination**: Confirmed Page 1 vs. Page 2 partitioning and `X-Total-Count` header consistency.
7. **Multi-Parameter Filtering**: Validated selective querying by `status=healthy` and `status=diseased`.
8. **Crop & Pathology Keyword Search**: Validated full-text queries for `"Tomato"` and `"Apple"`.
9. **Botanical Knowledge Association**: Verified `/api/v1/predictions/{id}` correctly resolved and embedded agricultural guidance.
10. **Deletion & Dynamic Recalculation**: Verified DELETE endpoint removes database records, decrements dashboard metrics immediately, and returns 404 for purged identifiers.

**Result**: **10 / 10 checks passed (100%)**.

### 5.2 Backend Test Suite (`pytest`)
- Test files: `backend/tests/test_backend.py`, `backend/tests/test_disease_information.py`, `backend/tests/test_health.py`, `backend/tests/test_live_inference.py`
- Execution: `pytest backend/tests/ -v`
- **Result**: **29 / 29 tests passed (100%)**.

### 5.3 Frontend Unit & Integration Tests (`vitest`)
- Test files: `frontend/src/test/frontend.test.jsx` (15 tests) and `frontend/src/test/phase13_dashboard_history.test.jsx` (18 tests).
- Covered components: `Dashboard`, `DashboardStatCard`, `DiseaseDistribution`, `HealthDistribution`, `RecentPredictions`, `History`, `HistoryFilters`, `Pagination`, `PredictionDetail`, and `ConfirmDelete`.
- Execution: `npm test`
- **Result**: **33 / 33 tests passed (100%)**.

### 5.4 Production Build Verification
- Bundle compilation: `npm run build` via Vite.
- Output: Single production bundle (`dist/index.html`, `dist/assets/index-*.js`, `dist/assets/index-*.css`) compiled in **2.19s** with zero syntax or bundling errors.

---

## 6. Conclusion & Roadmap Progression

With the completion of **Phase 13 (Dashboard & Analytics)**, the PlantDx platform possesses a complete, production-grade intelligence and diagnostic tracking system. 

According to the **Project Implementation Plan** (`docs/IMPLEMENTATION_PLAN.md`), the roadmap status is updated as follows:
- **Phase 10: FastAPI Backend Integration** &rarr; `[COMPLETED]`
- **Phase 11: Database & Disease Information Completion** &rarr; `[COMPLETED]`
- **Phase 12: React Frontend Feature Expansion** &rarr; `[COMPLETED]`
- **Phase 13: Dashboard & Analytics** &rarr; `[COMPLETED]`
- **Next Phase: Phase 14 — Comprehensive Testing & Edge Cases** (Fuzz testing image inputs, corrupted payloads, network resilience, and CI validation).
