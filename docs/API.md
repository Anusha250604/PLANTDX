# REST API Documentation

Base URL: `http://localhost:8000/api/v1`  
Interactive Swagger UI: `http://localhost:8000/docs`  
ReDoc Reference: `http://localhost:8000/redoc`

---

## 1. Response Envelope Format

### Success Envelope
```json
{
  "success": true,
  "data": { ... }
}
```

### Error Envelope
```json
{
  "success": false,
  "error": {
    "code": "ERROR_CODE",
    "message": "Human readable explanation.",
    "details": null
  }
}
```

---

## 2. API Endpoints Reference

### 2.1 System & Health

#### `GET /`
Root server status endpoint.

**Response (200 OK):**
```json
{
  "success": true,
  "status": "online",
  "message": "Plant Disease Detection API is running",
  "documentation": "/docs",
  "version": "1.0.0"
}
```

#### `GET /api/v1/health`
Returns system status, model readiness, and Grad-CAM target layer configuration.

**Response (200 OK):**
```json
{
  "success": true,
  "status": "ok",
  "service": "Plant Disease Detection and Explainable Diagnosis API",
  "version": "1.0.0",
  "model_loaded": true,
  "details": {
    "model_loaded": true,
    "model_name": "EfficientNetB0",
    "model_path": "d:/codes/plant-disease-ai/artifacts/efficientnet_b0.keras",
    "configured_target_conv_layer": "top_conv",
    "classes_count": 38,
    "classes_sample": [
      "Apple___Apple_scab",
      "Apple___Black_rot",
      "Apple___Cedar_apple_rust",
      "Apple___healthy",
      "Blueberry___healthy"
    ],
    "metadata": { ... }
  },
  "confidence_threshold": 0.50,
  "data": {
    "status": "healthy",
    "service": "plant-disease-api",
    "model_loaded": true,
    "classes_count": 38,
    "target_conv_layer": "top_conv"
  }
}
```

---

### 2.2 Prediction & Explainable AI

#### `POST /api/v1/predict`
Uploads a foliage image, validates format/integrity, runs EfficientNetB0 classification, computes Grad-CAM heatmap overlay, attaches authoritative disease profile, and persists the record to SQLite.

* **Content-Type**: `multipart/form-data`
* **Form Field**: `image` or `file` (binary image)
* **Allowed Formats**: `.jpg`, `.jpeg`, `.png`, `.webp` (Max 10MB)

**Response (200 OK):**
```json
{
  "success": true,
  "data": {
    "prediction_id": 3,
    "predicted_class": "Tomato___Early_blight",
    "display_name": "Tomato Early Blight",
    "plant": "Tomato",
    "disease": "Early Blight",
    "status": "Diseased",
    "confidence": 0.9421,
    "is_low_confidence": false,
    "top_predictions": [
      {
        "class": "Tomato___Early_blight",
        "confidence": 0.9421,
        "plant": "Tomato",
        "disease": "Early Blight"
      },
      {
        "class": "Tomato___Late_blight",
        "confidence": 0.0315,
        "plant": "Tomato",
        "disease": "Late Blight"
      },
      {
        "class": "Tomato___Target_Spot",
        "confidence": 0.0120,
        "plant": "Tomato",
        "disease": "Target Spot"
      }
    ],
    "gradcam_available": true,
    "gradcam_path": "outputs/gradcam/gradcam_img_4af358399cd3.jpg",
    "gradcam_url": "/api/v1/predictions/3/gradcam",
    "original_image_url": "/api/v1/predictions/3/image",
    "information_available": true,
    "disease_information": {
      "id": 29,
      "model_class_name": "Tomato___Early_blight",
      "display_name": "Tomato Early Blight",
      "plant_name": "Tomato",
      "disease_name": "Early Blight",
      "is_healthy": false,
      "information_available": true,
      "description": "Early blight of tomato is caused by the necrotrophic fungal pathogen Alternaria linariae...",
      "symptoms": "Dark brown to black necrotic spots with characteristic concentric rings (target-like pattern)...",
      "general_management": "Apply drip irrigation to minimize leaf wetness duration; remove and destroy lower infected leaves...",
      "prevention": "Rotate with non-solanaceous crops for a minimum of 2-3 years; use certified disease-free seed...",
      "source": "Penn State Extension / Cornell Vegetable MD",
      "source_url": "https://extension.psu.edu/early-blight-of-tomato"
    },
    "disease_information_available": true,
    "disease_info": { ... },
    "message": null,
    "inference_timing": {
      "preprocessing_ms": 2.51,
      "inference_ms": 2022.53,
      "gradcam_ms": 1135.06,
      "total_ms": 3165.20
    },
    "created_at": "2026-10-07T20:35:30Z",
    "disclaimer": "Disclaimer: This prediction is an AI-based preliminary classification for educational and decision-support purposes, not a definitive agricultural or biological diagnosis."
  }
}
```

*Note: If detailed information is not currently available for a class, the response safely returns `information_available: false`, `disease_information: null`, and `message: "Detailed disease information is not currently available for this class."`.*

---

### 2.3 Diagnostic History & Artifact Streaming

#### `GET /api/v1/predictions`
Lists historical diagnostic predictions with pagination.
* **Query Parameters**: `page` (default 1), `page_size` (default 20), `skip` (optional offset), `limit` (optional count)

#### `GET /api/v1/predictions/{id}`
Returns full record, candidate probabilities, Grad-CAM links, and linked botanical disease profile.

#### `DELETE /api/v1/predictions/{id}`
Deletes record and cascading details, unlinking associated saved images and Grad-CAM overlays from disk.

#### `GET /api/v1/predictions/{id}/gradcam`
Streams the JPEG Grad-CAM visualization overlay (`image/jpeg`).

#### `GET /api/v1/predictions/{id}/image`
Streams the original uploaded leaf image (`image/jpeg`).

---

### 2.4 Disease Knowledge Catalog

#### `GET /api/v1/diseases`
Retrieves all 38 botanical profiles, including 26 disease profiles and 12 healthy foliar baselines.
* **Query Parameters**: `skip` (default 0), `limit` (default 100)

#### `GET /api/v1/diseases/coverage`
Returns automated database coverage metrics across all 38 model classes.

**Response (200 OK):**
```json
{
  "success": true,
  "data": {
    "total_model_classes": 38,
    "database_mappings": 38,
    "detailed_disease_profiles": 26,
    "healthy_classes": 12,
    "information_unavailable": 0
  }
}
```

#### `GET /api/v1/diseases/{id}`
Retrieves a single disease profile by primary key.

#### `GET /api/v1/diseases/class/{model_class_name}`
Retrieves botanical profile for an exact model class token (e.g., `Tomato___Early_blight` or `Tomato___healthy`).

#### `GET /api/v1/diseases/plant/{plant_name}`
Lists all disease and healthy profile entries associated with a host plant (e.g., `Tomato`, `Apple`).

#### `GET /api/v1/diseases/lookup/search`
Searches knowledge repository with multi-parameter, case-insensitive, deterministic query filtering.
* **Query Parameters**:
  - `plant` (optional string, e.g., `Tomato`)
  - `disease` (optional string, e.g., `Early Blight`)
  - `class_name` / `model_class` (optional string, e.g., `Tomato___Early_blight`)
  - `q` (optional string, free-text query across crop, disease, symptoms, or etiology)

**Response (200 OK):**
```json
{
  "success": true,
  "data": {
    "id": 29,
    "model_class_name": "Tomato___Early_blight",
    "display_name": "Tomato Early Blight",
    "plant_name": "Tomato",
    "disease_name": "Early Blight",
    "is_healthy": false,
    "information_available": true,
    "description": "Early blight of tomato is caused by the necrotrophic fungal pathogen Alternaria linariae...",
    "symptoms": "Dark brown to black necrotic spots with characteristic concentric rings...",
    "general_management": "Apply drip irrigation to minimize leaf wetness duration; remove lower infected leaves...",
    "prevention": "Rotate with non-solanaceous crops for a minimum of 2-3 years...",
    "source": "Penn State Extension / Cornell Vegetable MD",
    "source_url": "https://extension.psu.edu/early-blight-of-tomato"
  }
}
```

---

### 2.5 Analytics Dashboard

#### `GET /api/v1/dashboard/stats`
Returns total predictions, healthy vs. diseased counts, average confidence, and pathogen frequency distributions.

**Response (200 OK):**
```json
{
  "success": true,
  "data": {
    "total_predictions": 3,
    "healthy_count": 0,
    "diseased_count": 1,
    "low_confidence_count": 2,
    "average_confidence": 0.4411,
    "disease_distribution": {
      "Early Blight": 3
    }
  }
}
```
