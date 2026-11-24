# System Architecture

## 1. Overview
The **Plant Disease Detection and Explainable Diagnosis** system is an end-to-end AI platform engineered to analyze foliar crop images, classify pathological diseases, and provide interpretable visual heatmaps via Grad-CAM (Gradient-weighted Class Activation Mapping).

The system strictly adheres to production software engineering standards:
* Decoupled backend (FastAPI), frontend (React + Vite), and machine learning (TensorFlow / Keras) modules.
* Model-agnostic abstraction layer with explicit runtime state distinction (development vs. production).
* Comprehensive relational persistence using SQLAlchemy ORM (SQLite for local, PostgreSQL-ready).
* Transparent explainability ensuring agricultural users and researchers can verify what leaf regions influenced predictions.

---

## 2. High-Level Architecture Diagram

```
+-------------------------------------------------------------+
|                      React 18 Frontend                      |
|  (Image Uploader, Grad-CAM Viewer, Prediction Card, Stats)  |
+------------------------------+------------------------------+
                               |
                        HTTP / JSON REST API
                               |
+------------------------------v------------------------------+
|                     FastAPI Backend v1                      |
|                                                             |
|  +--------------------+  +-------------------------------+  |
|  |   Health Router    |  |       Prediction Router       |  |
|  +--------------------+  +---------------+---------------+  |
|                                          |                  |
|                                  PredictionService          |
|                                  /               \          |
|                        ModelService        GradCAMService   |
|                             |                     |         |
|              +--------------v-------+             |         |
|              | EfficientNetB0 Model |-------------+         |
|              | (Transfer Learning)  |                       |
|              +----------------------+                       |
|                             |                               |
|                  SQLAlchemy ORM Layer                       |
|                             |                               |
|                 +-----------v-----------+                   |
|                 |  SQLite / PostgreSQL  |                   |
|                 +-----------------------+                   |
+-------------------------------------------------------------+
```

---

## 3. Component Breakdown

### 3.1 Backend Service (`backend/app/`)
* **`core/config.py`**: Centralized configuration management using Pydantic Settings and environment variables.
* **`api/v1/`**: Versioned REST routing:
  * `/health`: System heartbeat and model readiness state.
  * `/predict`: Image ingestion, preprocessing, inference, Grad-CAM generation, and database persistence.
  * `/predictions`: Chronological history, single-entry lookup, image streaming, and record deletion.
  * `/diseases`: Pathological knowledge catalog with descriptions, symptoms, management, and prevention.
  * `/dashboard/stats`: Aggregated analytics (healthy vs diseased, distribution, confidence averages).
* **`services/model_service.py`**: Singleton abstraction for loading TensorFlow models, running inference, computing top-k probabilities, and guarding against uninitialized states.
* **`services/gradcam_service.py`**: Automatic convolutional layer discovery, gradient extraction via `tf.GradientTape`, ReLU activation filtering, and JET colormap superimposition.
* **`db/`**: Declarative models (`User`, `Prediction`, `PredictionDetail`, `DiseaseInformation`) and seed data scripts.

### 3.2 Machine Learning Pipeline (`ml/src/`)
* **`dataset.py`**: Dynamic class discovery from folder structures, automated class mapping generation (`class_names.json`), and high-throughput `tf.data` dataset generation.
* **`augmentation.py`**: Botanical domain-preserving transformations (horizontal flips, subtle rotations, mild zoom/contrast) designed not to distort lesion characteristics.
* **`model.py`**: Factory for both a Baseline Convolutional Neural Network and the primary EfficientNetB0 transfer learning architecture with fine-tuning support.
* **`train.py`**: Two-stage training pipeline (Stage 1: frozen backbone; Stage 2: top convolutional layers fine-tuning with low learning rate).
* **`evaluate.py`**: Independent evaluation computing accuracy, macro/weighted precision, recall, F1, confusion matrices, and loss/accuracy curves.

### 3.3 Frontend Application (`frontend/src/`)
* **Vite + React 18**: Fast single-page application with responsive CSS design tokens.
* **Agricultural / AI Aesthetic**: Dark forest theme, emerald accents, glassmorphic panels, and glowing status indicators.
* **Visual Grad-CAM Inspection**: Interactive viewer allowing side-by-side or overlay comparison of the original leaf against model activation hotspots.
