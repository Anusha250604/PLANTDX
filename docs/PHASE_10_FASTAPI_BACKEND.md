# Phase 10 — FastAPI Backend Integration Report

## 1. Overview & Objective

Phase 10 transitions the platform from the initial Phase 1 foundation placeholders to a **production-style, end-to-end Deep Learning inference and explainability API server**. It wires together:
- The trained **EfficientNetB0** transfer learning model (`artifacts/efficientnet_b0.keras`, 38 PlantVillage pathology classes).
- **Grad-CAM (Gradient-weighted Class Activation Mapping)** computed dynamically on the target convolutional layer (`top_conv`).
- Structured **botanical pathology profiles** and non-prescriptive cultural management recommendations.
- Relational persistence in **SQLite** via SQLAlchemy ORM (`predictions`, `prediction_details`, `disease_information`, `users`).
- Real-time diagnostic artifact streaming for JPEG Grad-CAM heatmaps and original foliage imagery.

---

## 2. Architecture & Service Layer Implementation

```text
                  Client (HTTP Multipart Request)
                                ↓
                 POST /api/v1/predict [routes_prediction.py]
                                ↓
                 PredictionService [prediction_service.py]
     ┌──────────────────────────┼──────────────────────────┐
     ↓                          ↓                          ↓
Image Validation         ModelService               GradCAMService
& Sanitization         [model_service.py]         [gradcam_service.py]
(PIL verify + RGB)     (224x224 RGB input)        (tf.GradientTape on
                       (EfficientNetB0 Model)      'top_conv' layer)
                                ↓                          ↓
                       Softmax Distribution        Colormap Overlay
                       Top-K Predictions           (OpenCV COLORMAP_JET)
     └──────────────────────────┬──────────────────────────┘
                                ↓
                         DiseaseService
                      [disease_service.py]
                   (Curated Botanical Profiles)
                                ↓
                     Database Persistence
                      [app/db/models.py]
                  (predictions + details table)
                                ↓
                Structured JSON Response (Envelope)
              + Streaming Links (/gradcam & /image)
```

### Key Services

1. **`ModelService` ([model_service.py](file:///d:/codes/plant-disease-ai/backend/app/services/model_service.py))**:
   - Singleton pattern ensuring single Keras graph load in memory.
   - Loads `artifacts/efficientnet_b0.keras` and `artifacts/class_names.json` (38 classes).
   - Validates model output dimensionality (`shape[-1] == 38`).
   - Standardizes inputs via `tf.keras.applications.efficientnet.preprocess_input` matching training pipelines.
   - Extracts top-$k$ candidate predictions with plant, disease, and confidence metrics.
   - Flags low-confidence predictions when top probability $< 0.50$.

2. **`GradCAMService` ([gradcam_service.py](file:///d:/codes/plant-disease-ai/backend/app/services/gradcam_service.py))**:
   - Dynamically targets the last convolutional layer (`top_conv`).
   - Uses `tf.GradientTape` to compute gradients of the top predicted class with respect to convolutional feature activations.
   - Globally pools gradients across spatial dimensions and applies channel-weighting.
   - Applies ReLU rectification to isolate positive contributions and normalizes heatmap strictly to $[0.0, 1.0]$.
   - Blends `cv2.COLORMAP_JET` heatmap onto original leaf image ($\alpha=0.45$) and persists JPEG visualization.

3. **`DiseaseService` ([disease_service.py](file:///d:/codes/plant-disease-ai/backend/app/services/disease_service.py))**:
   - Queries `disease_information` table by crop host and pathogen name.
   - Provides symptoms, causal descriptions, non-prescriptive cultural management practices, and prevention advice.

4. **`PredictionService` ([prediction_service.py](file:///d:/codes/plant-disease-ai/backend/app/services/prediction_service.py))**:
   - Orchestrates end-to-end pipeline: validation $\rightarrow$ disk storage $\rightarrow$ preprocessing $\rightarrow$ inference $\rightarrow$ Grad-CAM $\rightarrow$ disease info lookup $\rightarrow$ database persistence $\rightarrow$ response serialization.
   - Records discrete inference timings (`preprocessing_ms`, `inference_ms`, `gradcam_ms`, `total_ms`).
   - Manages pagination for diagnostic history and cascades deletes for DB records and disk files.
   - Aggregates live analytics for `GET /api/v1/dashboard/stats`.

---

## 3. Verified API Endpoints

| Method | Endpoint | Description | Verified Status |
| :--- | :--- | :--- | :---: |
| `GET` | `/` | Root status with server state, documentation link, and version | **200 OK** |
| `GET` | `/api/v1/health` | Diagnostic status reporting model readiness (38 classes), model path, target conv layer | **200 OK** |
| `GET` | `/docs` | Interactive Swagger UI API documentation | **200 OK** |
| `GET` | `/api/v1/diseases/lookup/search` | Search disease knowledge by plant, disease name, or raw class token | **200 OK** |
| `GET` | `/api/v1/diseases` | Paginated catalog of all botanical disease profiles | **200 OK** |
| `GET` | `/api/v1/diseases/{id}` | Single disease profile by primary key | **200 OK** |
| `POST`| `/api/v1/predict` | Multipart leaf upload, inference, Grad-CAM generation, and DB record persistence | **200 OK** |
| `GET` | `/api/v1/predictions` | Paginated diagnostic history | **200 OK** |
| `GET` | `/api/v1/predictions/{id}` | Detailed prediction record with top-$k$ breakdown and disease info | **200 OK** |
| `DELETE`| `/api/v1/predictions/{id}`| Deletion of prediction record and physical image/Grad-CAM files | **200 OK** |
| `GET` | `/api/v1/predictions/{id}/gradcam` | Streaming JPEG response of Grad-CAM heatmap overlay | **200 OK** |
| `GET` | `/api/v1/predictions/{id}/image` | Streaming JPEG response of original uploaded leaf image | **200 OK** |
| `GET` | `/api/v1/dashboard/stats` | Aggregated metrics: total predictions, healthy/diseased counts, pathogen distribution | **200 OK** |

---

## 4. Key Fixes Applied in Phase 10

1. **Database Table Registration ([database.py](file:///d:/codes/plant-disease-ai/backend/app/db/database.py))**:
   - Explicitly imported `app.db.models` inside `init_db()` and on module load to guarantee that all ORM entities (`User`, `Prediction`, `PredictionDetail`, `DiseaseInformation`) register with `Base.metadata` before table creation.
2. **Health Route Diagnostics ([routes_health.py](file:///d:/codes/plant-disease-ai/backend/app/api/v1/routes_health.py))**:
   - Upgraded from Phase 1 static stub to live model readiness reporting: `model_loaded=True`, `classes_count=38`, `configured_target_conv_layer="top_conv"`, and sample classes.
   - Retained backward-compatible envelopes for Phase 1 client contracts.
3. **Disease Search Route ([routes_disease.py](file:///d:/codes/plant-disease-ai/backend/app/api/v1/routes_disease.py))**:
   - Added `@router.get("/diseases/lookup/search")` before dynamic path `/diseases/{disease_id}` to avoid routing collisions. Integrated with `DiseaseService.find_disease_info`.
4. **Root Endpoint Enhancement ([main.py](file:///d:/codes/plant-disease-ai/backend/app/main.py))**:
   - Added `"status": "online"` and `"documentation": "/docs"` to `GET /`.
   - Mounted `/outputs` directory as `StaticFiles` alongside dedicated streaming routes.
5. **Standardized Grad-CAM URLs ([prediction_service.py](file:///d:/codes/plant-disease-ai/backend/app/services/prediction_service.py))**:
   - Standardized `gradcam_url` to `/api/v1/predictions/{id}/gradcam` matching documentation and integration tests.
6. **Backend Test Suite Modernization ([backend/tests/](file:///d:/codes/plant-disease-ai/backend/tests))**:
   - Updated class count assertions from obsolete 3 classes to true production 38 classes.
   - Fixed sample image resolution to point to real PlantVillage leaf imagery (`data/plantvillage/raw/Tomato___Early_blight/`).
   - Mocked `ModelService.is_loaded` with `monkeypatch` in the 503 test without touching or deleting real model artifacts.
   - Properly scoped dependency overrides in test fixtures to prevent test contamination between in-memory SQLite and production databases.

---

## 5. Automated Test Verification Results

### Backend Test Suite (`pytest backend/tests`)
```text
backend\tests\test_backend.py .......                                    [ 50%]
backend\tests\test_health.py ...                                         [ 71%]
backend\tests\test_live_inference.py ....                                [100%]

======================= 14 passed, 1 warning in 17.41s ========================
```
* **Status**: 14/14 tests passing (100% green).

### ML Test Suite (`pytest ml/tests`)
```text
ml\tests\test_dataset.py ........                                        [ 13%]
ml\tests\test_eda.py ........                                            [ 27%]
ml\tests\test_ml_pipeline.py .....                                       [ 36%]
ml\tests\test_model_comparison.py ........                               [ 50%]
ml\tests\test_plantdoc_evaluation.py ............                        [ 70%]
ml\tests\test_preprocessing.py ...........                               [ 89%]
ml\tests\test_splits.py ......                                           [100%]

======================= 58 passed, 1 warning in 32.10s ========================
```
* **Status**: 58/58 tests passing (100% green).

**Combined Test Suite**: **72 / 72 tests passed**.

---

## 6. End-to-End Integration Verification

Executed through [scripts/verify_phase10_integration.py](file:///d:/codes/plant-disease-ai/scripts/verify_phase10_integration.py):
- **Root Status**: Verified `status="online"`, `docs="/docs"`.
- **Health Check**: Verified `model_loaded=True`, `classes=38`, `target_conv_layer="top_conv"`.
- **Swagger Docs**: Verified HTML payload at `/docs`.
- **Disease Search**: Verified query for `Tomato` + `Early Blight` returned causal organism `Alternaria solani`.
- **Live Model Inference**: Tested with verified leaf image `0012b9d2-2130-4a06-a834-b1f3af34f57e___RS_Erly.B 8389.JPG`.
  - Returned top predictions, confidence distribution, and disclaimer.
  - Preprocessing time: ~2.5 ms, Model inference: ~2022 ms (CPU), Grad-CAM: ~1135 ms.
- **Grad-CAM Streaming**: Verified 29,358 byte JPEG image stream from `/api/v1/predictions/{id}/gradcam`.
- **Original Image Streaming**: Verified 18,261 byte JPEG image stream from `/api/v1/predictions/{id}/image`.
- **Database Persistence**: Verified record insertion in `predictions` and `prediction_details`.
- **Analytics Dashboard**: Verified aggregated metrics at `/api/v1/dashboard/stats`.

---

## 7. Integrity Checklist

- [x] EfficientNetB0 model was **NOT** retrained.
- [x] `artifacts/efficientnet_b0.keras` was **NOT** modified or corrupted.
- [x] PlantVillage splits were **NOT** altered.
- [x] PlantDoc evaluation metrics and reports from Phase 9 remain **completely untouched**.
- [x] No predictions, test scores, or numbers were fabricated.
