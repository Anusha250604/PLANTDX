# PlantDx — Plant Disease Detection and Explainable Diagnosis Using Deep Learning

[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB.svg?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688.svg?style=flat&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-19.2-61DAFB.svg?style=flat&logo=react&logoColor=black)](https://react.dev/)
[![Vite](https://img.shields.io/badge/Vite-8.3-646CFF.svg?style=flat&logo=vite&logoColor=white)](https://vitejs.dev/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.19.0-FF6F00.svg?style=flat&logo=tensorflow&logoColor=white)](https://tensorflow.org/)
[![Docker](https://img.shields.io/badge/Docker-20.10%2B-2496ED.svg?style=flat&logo=docker&logoColor=white)](https://www.docker.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg?style=flat)](LICENSE)
[![Tests: 124 Passing | 189 Defined](https://img.shields.io/badge/Tests-124%20Passing%20%7C%20189%20Defined-brightgreen.svg?style=flat)](docs/STAGE_2_PHASE_2.1A_CONFIGURATION_FIX_REPORT.md)

An end-to-end Deep Learning and Explainable Artificial Intelligence (XAI) decision-support platform for preliminary foliar plant disease classification and visual model interpretation. The platform pairs an optimized **EfficientNet-B0** transfer-learning classifier spanning **38 agricultural classes** (across 14 crop species) with **Gradient-weighted Class Activation Mapping (Grad-CAM)** visual interpretability, an asynchronous **FastAPI** backend, an interactive **React 19** Single-Page Application, and an integrated **agronomic disease knowledge base**.

---

## 📑 Table of Contents

- [01. Project Title and Badges](#01-project-title-and-badges)
- [02. Project Overview](#02-project-overview)
- [03. Problem Statement](#03-problem-statement)
- [04. Project Objectives](#04-project-objectives)
- [05. Key Features](#05-key-features)
- [06. System Architecture](#06-system-architecture)
- [07. Application Diagnostic Workflow](#07-application-diagnostic-workflow)
- [08. Technology Stack](#08-technology-stack)
- [09. Dataset Details](#09-dataset-details)
- [10. Deep Learning Model — EfficientNet-B0](#10-deep-learning-model--efficientnet-b0)
- [11. Explainable AI — Grad-CAM](#11-explainable-ai--grad-cam)
- [12. Model Comparison](#12-model-comparison)
- [13. External Dataset Evaluation — PlantDoc](#13-external-dataset-evaluation--plantdoc)
- [14. Model Artifact Placement Strategy](#14-model-artifact-placement-strategy)
- [15. Model Reproducibility](#15-model-reproducibility)
- [16. Installation Prerequisites](#16-installation-prerequisites)
- [17. Local Installation and Execution](#17-local-installation-and-execution)
- [18. Docker Deployment](#18-docker-deployment)
- [19. REST API Documentation](#19-rest-api-documentation)
- [20. Repository Structure](#20-repository-structure)
- [21. Application Screenshots](#21-application-screenshots)
- [22. Experimental Results and Visualizations](#22-experimental-results-and-visualizations)
- [23. Security Measures](#23-security-measures)
- [24. Automated Testing](#24-automated-testing)
- [25. Limitations](#25-limitations)
- [26. Future Enhancements](#26-future-enhancements)
- [27. Academic Attribution](#27-academic-attribution)
- [28. License](#28-license)

---

## 01. Project Title and Badges

**PlantDx — Plant Disease Detection and Explainable Diagnosis Using Deep Learning**  
*Academic Capstone Project | B.Tech Artificial Intelligence and Data Science (2025–2026)*

The badges rendered at the top of this repository signify active software dependencies and verified testing states:
* **Python 3.11 | 3.12**: Core runtime supporting TensorFlow 2.19 and FastAPI.
* **FastAPI 0.110+**: Asynchronous web gateway and REST schema generation.
* **React 19.2**: High-performance UI rendering and client-side state.
* **Vite 8.3**: Frontend bundling, development server, and HMR engine.
* **TensorFlow 2.19.0**: Model training, transfer learning, and gradient backpropagation.
* **Docker 20.10+**: Containerized multi-service deployment.
* **MIT License**: Open-source educational permissive license.
* **Tests (124 Passing | 189 Defined)**: **124 verified passing** in the sandbox execution environment across ML, frontend, and configuration suites (**189 total unit test definitions** in codebase).

---

## 02. Project Overview

PlantDx is an academic research and decision-support system designed to automate foliar plant pathology screening while addressing the fundamental "black-box" dilemma of computer vision models.

```
+-----------------------------------------------------------------------------------+
|                                 PlantDx Overview                                  |
|                                                                                   |
|   [Foliar Leaf Photo]                                                             |
|           │                                                                       |
|           ▼                                                                       |
|   ┌───────────────────────────────┐     ┌─────────────────────────────────────┐   |
|   │     Deep Learning (ML)        │     │       Explainable AI (XAI)          │   |
|   │  EfficientNet-B0 Classifier   │ ──► │  Grad-CAM Saliency Engine           │   |
|   │  38 Classes across 14 Crops   │     │  Layer: top_conv (7x7x1280)         │   |
|   │  95.69% Test Benchmark Acc    │     │  Visual Attribution Heatmap         │   |
|   └───────────────────────────────┘     └─────────────────────────────────────┘   |
|                   │                                        │                      |
|                   ▼                                        ▼                      |
|   ┌───────────────────────────────┐     ┌─────────────────────────────────────┐   |
|   │      FastAPI REST Gateway     │     │        React 19 Interactive UI      │   |
|   │  Async inference coordination │ ──► │  Side-by-Side & Slider views        │   |
|   │  Pydantic validation schemas  │     │  Top-3 confidence distribution      │   |
|   │  Relational SQLite guidance   │     │  Agronomic management profiles      │   |
|   └───────────────────────────────┘     └─────────────────────────────────────┘   |
+-----------------------------------------------------------------------------------+
```

### ⚠️ Responsible Use & Agricultural Decision-Support Disclaimer

> [!IMPORTANT]
> **PlantDx is engineered strictly as an educational and preliminary decision-support tool.**  
> It does **NOT** provide a definitive biological diagnosis and must never substitute for professional on-site crop scouting, microscopic fungal analysis, or certified laboratory testing by licensed agronomists or plant pathologists.

### Domain Generalization Notice
* **Controlled Benchmark Accuracy (PlantVillage)**: **95.69%** test accuracy on the held-out 8,147-image test split, drawn from 54,305 controlled, uniform-background foliar images.
* **In-The-Wild Field Accuracy (PlantDoc)**: **21.49%** Top-1 Accuracy across 2,578 natural agricultural specimens without field fine-tuning.

High diagnostic accuracy achieved on uniform laboratory photographs **does not establish equivalent accuracy under in-field agricultural conditions**, where variable sunlight, deep shadows, leaf occlusions, complex weed/soil backgrounds, and multi-pathogen co-infections introduce severe domain shift.

---

## 03. Problem Statement

Agricultural productivity faces persistent threats from foliar fungal, bacterial, and viral pathologies:

1. **Scouting Bottlenecks**: Crop diseases cause an estimated 20% to 40% loss in global agricultural yields annually. Traditional manual foliar scouting by certified plant pathologists is slow, labor-intensive, and inaccessible to millions of smallholder farmers in remote regions.
2. **The "Black-Box" AI Dilemma**: Standard deep learning classifiers output probability distributions without spatial accountability. Farmers and extension agents cannot evaluate whether a neural network made a classification based on genuine pathological symptoms or spurious background artifacts (e.g., soil, fingers, staging sheets).
3. **The Laboratory-to-Field Domain Gap**: Published agricultural vision models frequently report exceeding 95% accuracy on clean, laboratory-photographed datasets. When evaluated against uncurated field images containing variable lighting, shadows, and natural clutter, model accuracy drops sharply.

---

## 04. Project Objectives

PlantDx was designed to address these technical challenges through six concrete objectives:

* **Multiclass Disease Classification**: Construct an optimized 38-class plant pathology classifier spanning 14 agricultural crops using transfer learning.
* **Transfer Learning Efficiency**: Deploy EfficientNet-B0 with a two-stage training schedule to minimize parameter overhead and model footprint while maximizing classification performance.
* **Transparent Explainability (XAI)**: Implement Gradient-weighted Class Activation Mapping (Grad-CAM) to compute visual saliency heatmaps on the penultimate convolutional layer (`top_conv`), enabling users to inspect which image regions most strongly influenced the model's classification score.
* **Scientific Empirical Benchmarking**: Train and evaluate a custom 4-block Baseline CNN on the identical data split to quantify transfer learning gains (+8.62% test accuracy, 68.34% parameter reduction).
* **Domain Shift Quantification**: Systematically evaluate the trained classifier on an independent in-the-wild dataset (**PlantDoc**, 2,578 natural images) to measure and document the real-world generalization gap.
* **Actionable Agronomic Integration**: Pair every disease classification with authoritative agronomic management guidance (symptoms, causal pathogen, chemical fungicides/bactericides, cultural practices, and prevention) retrieved from a relational database.

---

## 05. Key Features

| Capability | Technical Specification |
|---|---|
| **38-Class Foliar Taxonomy** | Detects 26 distinct plant diseases and 12 healthy foliar varieties across 14 crops (Apple, Blueberry, Cherry, Corn, Grape, Orange, Peach, Bell Pepper, Potato, Raspberry, Soybean, Squash, Strawberry, Tomato). |
| **EfficientNet-B0 Architecture** | Pretrained compound-scaled CNN backbone with 4.10M parameters (68.34% parameter reduction vs Baseline CNN) and a 28.36 MB footprint. |
| **Grad-CAM Visual Saliency** | Computes gradient-weighted class activation heatmaps on layer `top_conv` (7 × 7 × 1280), dynamically upsampled to 224 × 224 and blended with an OpenCV JET colormap. |
| **Dual Comparison UI Modes** | Allows interactive inspection via **Side-by-Side** view or dynamic split **Slider** view with draggable overlay opacity. |
| **Agronomic Disease Advisory** | Provides disease and healthy-class profiles for all 38 model classes: pathogen etiology, characteristic symptoms, chemical fungicides/bactericides, cultural management, and preventive rotations. |
| **Confidence & Triage Alerts** | Displays confidence percentages formatted to 2 decimal places alongside Top-3 alternative candidates; flags low-confidence predictions (under 50%) with a triage warning. |
| **Telemetry & Diagnostic History** | Persists predictions to an SQLite relational database via SQLAlchemy 2.0; renders aggregate telemetry charts on the Analytics Dashboard. |
| **Defensive Security** | Whitelist-only MIME/extension validation, deep PIL byte verification, server-generated UUID filenames, safe path containment guards (`is_safe_path`), and security headers (CSP, nosniff, DENY). |
| **Containerized Orchestration** | Multi-stage Docker builds with unprivileged user (`appuser`, UID 1000), internal healthchecks, and volume-isolated database persistence. |

---

## 06. System Architecture

PlantDx is built on a decoupled, four-tier modular research and educational decision-support architecture:

![PlantDx System Architecture](docs/images/plantdx_system_architecture.png)  
*Figure 1: PlantDx decoupled 4-tier modular architecture showing client SPA, FastAPI gateway, ML/XAI tier, and SQLAlchemy persistence layer. (Editable Mermaid source: [`docs/images/plantdx_system_architecture.mmd`](docs/images/plantdx_system_architecture.mmd))*

```
+-----------------------------------------------------------------------------------+
|                                  Client Tier                                      |
|  - React 19.2 + Vite 8.3 SPA (React Router DOM v7 client-side routing)             |
|  - Pages: Home, Diagnose, Dashboard, History, Diseases, Prediction, PredictionDetail, NotFound         |
|  - Components: ImageUploader, GradCAMViewer (Side-by-Side / Slider), TopPredictions|
|  - Styling: Custom CSS with Semantic Design Tokens (CSS Custom Properties)        |
+-----------------------------------------------------------------------------------+
                                         │  HTTP / Multipart Form-Data
                                         ▼
+-----------------------------------------------------------------------------------+
|                              FastAPI Gateway Tier                                 |
|  - Asynchronous REST API (Port 8000), Uvicorn ASGI Server, Pydantic v2 validation |
|  - Security & Logging Middleware (CSP, X-Frame-Options, Request Timing)           |
|  - Endpoints: /api/v1/health, /api/v1/predict, /api/v1/predictions,               |
|               /api/v1/diseases, /api/v1/dashboard/stats                           |
|  - Business Services: PredictionService, ModelService, GradCAMService             |
+-----------------------------------------------------------------------------------+
                  │                                                 │
                  ▼                                                 ▼
+------------------------------------+             +--------------------------------+
|       ML & Explainability Tier     |             |       Persistence Tier         |
|  - ModelService (Singleton):       |             |  - SQLAlchemy 2.0 ORM Engine   |
|    EfficientNet-B0 (38 classes)    |             |  - Canonical SQLite DB:        |
|  - GradCAMService:                 |             |    plant_disease.db            |
|    Target layer: 'top_conv'        |             |  - Models: Prediction,         |
|  - OpenCV overlay & JET colormap   |             |    PredictionDetail,           |
|  - Artifacts: .keras native archive|             |    DiseaseInformation, User    |
+------------------------------------+             +--------------------------------+
```

### Architectural Tier Responsibilities
1. **Client Tier (React 19 SPA)**: Handles drag-and-drop foliar uploads, responsive client-side routing, dual-mode Grad-CAM inspection (split slider vs side-by-side), interactive top-3 confidence bars, and telemetry visualizations.
2. **Gateway Tier (FastAPI 0.110+)**: Enforces defensive security guards (MIME whitelisting, deep PIL byte verification, path traversal prevention), orchestrates asynchronous prediction workflows, and validates request/response payloads via strict Pydantic schemas.
3. **ML & Explainability Tier (TensorFlow / Keras)**: Manages in-memory singleton model weights (`artifacts/efficientnet_b0.keras`), runs inference over normalized tensors, and computes gradient attribution maps w.r.t. `top_conv` via `tf.GradientTape`.
4. **Persistence Tier (SQLAlchemy 2.0 & SQLite)**: Anchors prediction history, top-3 candidates, execution latency, and curated botanical profiles to the canonical database (`plant_disease.db`).

---

## 07. Application Diagnostic Workflow

![PlantDx Prediction Data-Flow](docs/images/plantdx_prediction_workflow.png)  
*Figure 2: End-to-end 10-step foliar diagnosis data flow from client upload through image validation, EfficientNet-B0 inference, Grad-CAM saliency computation, and relational persistence. (Editable Mermaid source: [`docs/images/plantdx_prediction_workflow.mmd`](docs/images/plantdx_prediction_workflow.mmd))*

```text
[Foliar Leaf Image]
        │
        ▼
1. Foliar Upload ─────────────► User selects or drops leaf photo (.jpg, .png, .webp) in React UI
        │
        ▼
2. Client-Side Validation ────► Checks MIME whitelist and enforces 10 MB file payload limit
        │
        ▼
3. API Ingestion ─────────────► FastAPI receives multipart payload; PIL img.verify() checks magic bytes; UUID allocated
        │
        ▼
4. Preprocessing Pipeline ────► Resizes to 224x224 RGB; applies EfficientNet normalization ([-1, 1] scaling)
        │
        ▼
5. Forward Model Inference ───► EfficientNet-B0 forward pass through 7 MBConv blocks + Dense(38) classification head
        │
        ▼
6. Candidate Scoring ─────────► Softmax logits computed; extracts top predicted class and Top-3 alternative candidates
        │
        ▼
7. Grad-CAM Computation ──────► GradientTape backpropagates predicted class score to 'top_conv' -> 7x7 heatmap
        │
        ▼
8. Colormap Blend ────────────► Bilinear upsample to 224x224; blends OpenCV JET colormap at 45% alpha (0.45 heatmap + 0.55 image)
        │
        ▼
9. Relational Persistence ────► Persists UUID, diagnosis, confidence, and top-3 candidates to SQLite plant_disease.db
        │
        ▼
10. UI Presentation ──────────► Displays diagnosis card, Top-3 breakdown, interactive Grad-CAM viewer, and agronomic advice
```

---

## 08. Technology Stack

| Category | Technology | Version | Purpose in Architecture |
|---|---|---|---|
| **Core Language** | **Python** | 3.12.5 (3.11+ compatible) | Backend REST API, ML pipeline, and evaluation scripts |
| **Deep Learning** | **TensorFlow / Keras** | 2.19.0 (2.15+ compatible) | EfficientNet-B0 transfer learning and inference engine |
| **Model Architecture** | **EfficientNet-B0** | ImageNet pretrained | 38-class compound-scaled convolutional neural network |
| **Explainable AI (XAI)** | **Grad-CAM & OpenCV** | OpenCV 4.11.0 | Gradient backpropagation and JET colormap saliency generation |
| **Image Processing** | **Pillow (PIL) & NumPy** | Pillow 11.1.0, NumPy 2.2.6 | Deep magic-byte verification, color transforms, matrix operations |
| **Backend Framework** | **FastAPI** | 0.135.3 (0.110+ compatible) | Asynchronous REST routing, OpenAPI 3.0 schema generation |
| **ASGI Server** | **Uvicorn** | 0.44.0 | High-performance asynchronous HTTP server |
| **Data Validation** | **Pydantic & Settings** | v2.12.5 | Strict schema validation, environment variable parsing |
| **ORM & Database** | **SQLAlchemy & SQLite** | SQLAlchemy 2.0.43 | Relational data models, transactional persistence, ACID queries |
| **Frontend Framework** | **React & React DOM** | 19.2.8 | Reactive component UI and client state management |
| **Frontend Bundler** | **Vite** | 8.3.2 | Fast HMR development server and optimized Rollup builds |
| **Client Routing** | **React Router DOM** | 7.18.4 | Single-Page Application client-side route navigation |
| **UI Iconography** | **Lucide React** | 1.49.0 | Semantic agricultural and diagnostic iconography |
| **Styling System** | **Custom Modern CSS** | Semantic Design Tokens | Responsive CSS custom properties (Tailwind CSS is not part of dependencies) |
| **JavaScript Linter** | **Oxlint** | 1.81.0 | Fast static analysis and linting for React frontend code |
| **Containerization** | **Docker & Compose** | Docker 20.10+ / Compose v2+ | Hardened multi-stage container builds and service orchestration |
| **Web Server / Proxy** | **Nginx** | 1.27-alpine | Reverse proxy routing `/api/` traffic and serving compiled frontend distribution assets |
| **Backend Testing** | **pytest, pytest-asyncio** | pytest 9.1.1 | Automated testing across configuration, ML, and API routes |
| **Frontend Testing** | **Vitest & Testing Library**| Vitest 5.0.3 | Component unit tests, user interaction simulation |

---

## 09. Dataset Details

> [!NOTE]
> 📖 **Comprehensive Dataset Documentation**: For an in-depth analysis of data leakage prevention, MD5 duplicate clustering, 38-class distribution, and PlantDoc label mapping, see [docs/DATASET_DOCUMENTATION.md](docs/DATASET_DOCUMENTATION.md).

### 1. Primary Benchmark: PlantVillage (Controlled Laboratory Dataset)
* **Total Image Count**: **54,305** foliar photographs.
* **Taxonomy**: **38 distinct classes** comprising **14 host crops**:
  * **Apple** (4 classes: Scab, Black Rot, Cedar Apple Rust, Healthy)
  * **Blueberry** (1 class: Healthy)
  * **Cherry** (2 classes: Powdery Mildew, Healthy)
  * **Corn / Maize** (4 classes: Cercospora Leaf Spot / Gray Leaf Spot, Common Rust, Northern Leaf Blight, Healthy)
  * **Grape** (4 classes: Black Rot, Esca / Black Measles, Leaf Blight / Isariopsis, Healthy)
  * **Orange** (1 class: Huanglongbing / Citrus Greening)
  * **Peach** (2 classes: Bacterial Spot, Healthy)
  * **Bell Pepper** (2 classes: Bacterial Spot, Healthy)
  * **Potato** (3 classes: Early Blight, Late Blight, Healthy)
  * **Raspberry** (1 class: Healthy)
  * **Soybean** (1 class: Healthy)
  * **Squash** (1 class: Powdery Mildew)
  * **Strawberry** (2 classes: Leaf Scorch, Healthy)
  * **Tomato** (10 classes: Bacterial Spot, Early Blight, Late Blight, Leaf Mold, Septoria Leaf Spot, Spider Mites, Target Spot, Yellow Leaf Curl Virus, Mosaic Virus, Healthy)
* **Composition**: 26 pathological categories (diseases) and 12 healthy baseline classes.
* **Stratified Data Partitioning** (Zero Data Leakage, Random Seed 42):
  * **Training Split (70%)**: **38,012** images.
  * **Validation Split (15%)**: **8,146** images.
  * **Test Split (15%)**: **8,147** images.
  * **Duplicate Handling**: 21 duplicate image groups identified via MD5 hash analysis and resolved during partitioning (`ml/reports/split_statistics.json`).

### 2. Generalization Benchmark: PlantDoc (In-The-Wild Agricultural Dataset)
* **Total Evaluated Specimens**: **2,578** natural in-field leaf images across 13 common crop categories.
* **Characteristics**: Uncontrolled natural sunlight, harsh shadows, complex background clutter (soil, weeds, hands), overlapping leaves, and physical insect damage.
* **Role in Project**: Used strictly as an external generalization evaluation benchmark to quantify the real-world domain gap.

---

## 10. Deep Learning Model — EfficientNet-B0

> [!NOTE]
> 📖 **Comprehensive Model Documentation**: For full layer-by-layer parameter breakdowns (12,943,334 vs 4,098,249 params), two-stage transfer learning schedules, Grad-CAM mathematical formulations, and per-class metrics, see [docs/MODEL_DOCUMENTATION.md](docs/MODEL_DOCUMENTATION.md).

PlantDx deploys **EfficientNet-B0** as its primary diagnostic classifier. EfficientNet utilizes compound scaling to uniformly balance network depth, width, and resolution using a fixed compound coefficient:

$$\text{Depth: } d = \alpha^\phi, \quad \text{Width: } w = \beta^\phi, \quad \text{Resolution: } r = \gamma^\phi$$

### Network Architecture Specifications
* **Base Architecture**: EfficientNet-B0 pretrained on ImageNet (7 inverted residual MBConv blocks).
* **Input Tensor Shape**: `(None, 224, 224, 3)` (RGB normalized to [-1, 1]).
* **Feature Extraction**: Output of penultimate convolutional layer `top_conv` produces a `(None, 7, 7, 1280)` spatial feature tensor.
* **Classification Head**:
  1. `GlobalAveragePooling2D()`: Reduces spatial dimensions to a 1,280-dimensional feature vector.
  2. `Dropout(rate=0.3)`: Mitigates co-adaptation of features and regularizes dense weights.
  3. `Dense(units=38, activation='softmax')`: Produces normalized probability distribution across the 38 classes.
* **Total Parameters**: **4,098,249** (vs 12,943,334 for the Baseline CNN &rarr; **68.34% parameter reduction**).

### Two-Stage Transfer Learning Protocol
1. **Stage 1 (Feature Extraction)**:
   * EfficientNet-B0 backbone weights frozen.
   * Classification head trained for 2 epochs using Adam optimizer with learning rate 10⁻³ (1e-3).
   * Adapts randomly initialized dense head weights to foliar feature representations.
2. **Stage 2 (Fine-Tuning)**:
   * Top 20 layers of the EfficientNet-B0 backbone unfrozen.
   * Entire model fine-tuned for 1 epoch using Adam with reduced learning rate 10⁻⁵ (1e-5).
   * Calibrates high-level feature extractors specifically for subtle agricultural foliar symptoms.

---

## 11. Explainable AI — Grad-CAM

Standard deep learning classification outputs class probabilities without spatial interpretability. PlantDx integrates **Gradient-weighted Class Activation Mapping (Grad-CAM)** to visually highlight image regions that contributed to the model's classification score.

### Mathematical Formulation
Grad-CAM computes the gradient of the score for class $c$ ($y^c$, prior to softmax) with respect to feature activation map $A^k$ of convolutional layer `top_conv`:

$$\alpha_k^c = \frac{1}{Z} \sum_{i} \sum_{j} \frac{\partial y^c}{\partial A_{i,j}^k}$$

Where:
* Z = U × V = 7 × 7 = 49 is the spatial area of the feature map.
* alpha_k^c captures the importance weight of feature map $k$ for target class $c$.

The final heat map $L_{\text{Grad-CAM}}^c$ is computed via a rectified linear combination:

$$L_{\text{Grad-CAM}}^c = \text{ReLU}\left( \sum_{k} \alpha_k^c A^k \right)$$

Applying **ReLU** retains positive contributions in the activation map while suppressing features that negatively influence the target class.

### Saliency Overlay Pipeline
1. Forward pass extracts `top_conv` feature maps $A$ and logit $y^c$ for predicted class $c$.
2. Backward pass with `tf.GradientTape` extracts exact gradients ∂y^c / ∂A.
3. Global average pooling calculates importance weights alpha_k^c.
4. Linear combination is computed, passed through ReLU, and normalized to [0.0, 1.0].
5. Normalized 2D heatmap is resized to 224 × 224 using bilinear interpolation.
6. OpenCV applies the **JET colormap** (blue = lower activation, red = higher activation).
7. Heatmap is blended with the original leaf image using weighted linear addition:
   `Overlay = 0.45 * Heatmap + 0.55 * Original` (blended at 45% heatmap opacity)
8. Generated overlay is streamed to the frontend via `GET /api/v1/predictions/{id}/gradcam`.

### Non-Causal Explanation Disclaimer
> [!NOTE]
> Grad-CAM operates on a coarse 7 × 7 grid at `top_conv`. It is an attribution method that visualizes image regions correlated with the model's prediction score. It does **NOT** prove biological causality, pathological etiology, or provide sub-pixel lesion boundary segmentation.

---

## 12. Model Comparison

To evaluate transfer learning scientifically, a custom 4-block **Baseline CNN** was trained and evaluated on the exact same stratified data split (8,147 test images) as EfficientNet-B0.

### Empirical Head-to-Head Comparison (PlantVillage Test Split: 8,147 Images)

| Performance Metric | Custom Baseline CNN | EfficientNet-B0 Transfer Learning | Empirical Advantage |
|:---|:---:|:---:|:---:|
| **Test Accuracy** | 87.07% (0.8707) | **95.69% (0.9569)** | **+8.62 percentage points** |
| **Macro Precision** | 85.69% (0.8569) | **95.55% (0.9555)** | **+9.86 percentage points** |
| **Macro Recall** | 82.05% (0.8205) | **94.10% (0.9410)** | **+12.05 percentage points** |
| **Macro F1-Score** | 82.61% (0.8261) | **94.60% (0.9460)** | **+11.99 percentage points** |
| **Weighted Precision** | 87.93% (0.8793) | **95.94% (0.9594)** | **+8.01 percentage points** |
| **Weighted Recall** | 87.07% (0.8707) | **95.69% (0.9569)** | **+8.62 percentage points** |
| **Weighted F1-Score** | 86.87% (0.8687) | **95.65% (0.9565)** | **+8.78 percentage points** |
| **Test Categorical Loss** | 0.4088 | **0.1382** | **-66.19% loss reduction** |
| **Total Parameters** | 12,943,334 | **4,098,249** | **68.34% parameter reduction** |
| **Model Size on Disk** | 155.37 MB | **28.36 MB** | **81.75% smaller footprint** |
| **Total Training Time** | 5,024.84 s (83.75 min) | 5,946.29 s (99.10 min) | +15.36 min (2 stages) |

*All metrics reconciled from original JSON experiment logs: `artifacts/model_comparison_summary.json` and `artifacts/efficientnet_b0_metrics.json`.*

```text
Test Accuracy Comparison:
Baseline CNN:    [█████████████████████████████████████░░░░░] 87.07%
EfficientNet-B0: [█████████████████████████████████████████░] 95.69% (+8.62 percentage points)

Parameter Footprint:
Baseline CNN:    [██████████████████████████████████████████] 12.94M parameters (155.37 MB)
EfficientNet-B0: [█████████████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░]  4.10M parameters ( 28.36 MB, -68.34%)
```

---

## 13. External Dataset Evaluation — PlantDoc

An essential component of the PlantDx investigation was quantifying the domain shift when transferring from laboratory photography to natural agricultural environments.

### Empirical PlantDoc Benchmark (2,578 Natural Field Images)
When evaluated on the independent **PlantDoc** external dataset without field fine-tuning:

| Metric | Evaluated Result | Technical Interpretation |
|---|:---:|---|
| **Top-1 Accuracy** | **21.49%** (554 correct / 2,024 incorrect) | Demonstrates severe domain shift on complex uncurated field photography |
| **Top-3 Accuracy** | **40.92%** (1,055 / 2,578) | True class appears in top-3 candidates in 40.92% of field cases |
| **Macro Precision** | **25.45%** | False positive rate elevated by natural soil and weed clutter |
| **Macro Recall** | **14.12%** | Sensitivity reduced when foliar lesions are small or partially obscured |
| **Macro F1-Score** | **13.98%** | Severe drop from laboratory benchmark (94.60% &rarr; 13.98%) |
| **Weighted F1-Score** | **21.66%** | Accounted across common agricultural crop categories |
| **Mean Confidence (Correct)** | **76.22%** | Correct predictions exhibited higher mean confidence |
| **Mean Confidence (Incorrect)**| **62.74%** | Substantial mean confidence on incorrect predictions indicates risk of overconfident errors |

*Metrics reconciled from `data/plantdoc/evaluation/plantdoc_metrics.json`.*

### Why Does the Generalization Gap Occur?
1. **Background Confounding**: PlantVillage leaves are photographed detached on flat laboratory staging sheets (gray/black paper). PlantDoc leaves are photographed attached to plants with soil, weeds, sky, and human hands in the background. The model occasionally correlates background patterns with classes.
2. **Illumination Variability**: Natural daylight produces intense specular highlights, deep shadows, and chromatic distortion compared to diffuse laboratory lighting.
3. **Compound Foliage**: Multiple overlapping leaves and varying camera distances cause scale variations that confuse fixed 224 × 224 feature representations.
4. **Co-Infections**: Field specimens often exhibit insect chewing damage, nutritional chlorosis, and multiple fungal pathogens simultaneously.

---

## 14. Model Artifact Placement Strategy

The primary authoritative trained model artifact is approximately **28.36 MB** (28,363,901 bytes):

```text
artifacts/
├── efficientnet_b0.keras          # Trained model weights (28,363,901 bytes / 27.05 MiB)
├── class_names.json               # Required 38-class mapping dictionary (1.6 KB)
├── efficientnet_b0_metadata.json  # Training parameters and test metrics (2.5 KB)
├── gradcam/                       # Verified Grad-CAM overlay sample artifacts
└── *.png                          # Comparative benchmark and confusion matrix charts
```

### Authoritative Model Specifications
* **Filename**: `efficientnet_b0.keras`
* **File Size**: `28,363,901` bytes (~27.05 MiB)
* **SHA-256 Hash**: `e3aea36ff33483cda579d62d2619f9e2908cebe74fbb824decf54e22a7ab8353`
* **Architecture**: EfficientNet-B0 (38 foliar classes, ImageNet pre-trained base)

### Primary Distribution: GitHub Releases (Recommended)
To keep the core Git repository lightweight (< 20 MB) and avoid Git LFS bandwidth quotas, binary model weights (`*.keras`) are excluded from normal Git tracking and distributed as release assets via GitHub Releases.

> [!NOTE]
> **Pre-Publication Status**: The official GitHub Release has not yet been published. The release tag `<release-tag>` (e.g., `v1.0.0`) is a placeholder that will become active once published to [GitHub Releases](https://github.com/Anusha250604/PLANTDX/releases).

You can automatically download and verify the model using the provided cross-platform helper script:

```powershell
# Automated download and SHA-256 verification via helper script
python scripts/download_model.py --tag <release-tag>

# Example once v1.0.0 is published:
python scripts/download_model.py --tag v1.0.0
```

Alternatively, manually download `efficientnet_b0.keras` from the [GitHub Releases](https://github.com/Anusha250604/PLANTDX/releases) tab and place it directly into the `artifacts/` directory.

### Alternative Distribution: Git Large File Storage (Git LFS) (Optional)
Git LFS is supported as an optional alternative if developers choose to track binary weights in a fork:
```powershell
git lfs install
git clone https://github.com/Anusha250604/PLANTDX.git
cd PLANTDX
git lfs pull
```

*Note: Baseline CNN models (`baseline_cnn.keras`) and intermediate training checkpoints (`checkpoints/`) remain excluded from release distribution and can be reproduced using `python ml/src/train.py`.*

---

## 15. Model Reproducibility

> [!NOTE]
> 📖 **Complete Reproducibility Guide**: For deterministic random seeds, training schedules, and evaluation scripts, refer to [docs/MODEL_REPRODUCIBILITY.md](docs/MODEL_REPRODUCIBILITY.md).

All data splits, model architectures, and benchmark evaluations can be deterministically reproduced using the provided Python scripts in `ml/src/`:

```powershell
# Ensure working directory is project root and cache directories are set
$env:KERAS_HOME = "$pwd\.keras_cache"
$env:MPLCONFIGDIR = "$pwd\.matplotlib_cache"

# 1. Generate Stratified Splits (70% train, 15% val, 15% test, seed=42)
python ml/src/create_splits.py

# 2. Train Custom Baseline CNN (4 conv blocks, 3 epochs)
python ml/src/train.py --model baseline

# 3. Train EfficientNet-B0 (Stage 1: 2 epochs head, Stage 2: 1 epoch fine-tuning)
python ml/src/train.py --model efficientnet

# 4. Evaluate Models on Held-out PlantVillage Test Split (8,147 images)
python ml/src/evaluate.py --model efficientnet
python ml/src/evaluate.py --model baseline

# 5. Generate Head-to-Head Comparison Metrics and Plots
python ml/src/compare_models.py

# 6. Evaluate Domain Generalization on PlantDoc Dataset (2,578 field images)
python ml/src/evaluate_plantdoc.py

# 7. Run Single-Image Inference with Grad-CAM Visualization
python ml/src/predict.py --image data/plantvillage/splits/test/Tomato___Early_blight/sample_leaf.jpg
```

---

## 16. Installation Prerequisites

Ensure your host system meets the following specifications:

| Requirement | Minimum Supported | Verified Active Environment | Purpose |
|---|---|---|---|
| **Python** | 3.11+ | Python 3.12.5 | Backend API and ML inference pipelines |
| **Node.js** | v18+ | Node.js v20.11+ / v24.19+ (npm v10+) | React 19 frontend development and bundling |
| **Git** (Git LFS Optional) | Git 2.30+ (LFS 3.0+ optional) | Git 2.45+ (LFS 3.7+ optional) | Source control; Git LFS optional if using GitHub Releases model distribution |
| **Docker** (Optional) | Docker 20.10+ / Compose v2+ | Docker 24+ / Compose v2.20+ | Multi-container reference deployment |
| **Hardware** | 4-Core CPU, 4 GB RAM | 8-Core CPU, 16 GB RAM | EfficientNet-B0 CPU inference takes ~1.5s per image |

---

## 17. Local Installation and Execution

### 1. Backend Setup & Startup
Open a terminal in the project root:

```powershell
# 0. Clone repository (if not already cloned)
git clone https://github.com/Anusha250604/PLANTDX.git
cd PLANTDX

# 0.5. Download authoritative model weights (GitHub Releases)
# Note: Replace <release-tag> with published release tag (e.g. v1.0.0 once published)
python scripts/download_model.py --tag <release-tag>
# Alternatively, manually place efficientnet_b0.keras into artifacts/

# 1. Navigate to backend directory
cd backend

# 2. Create and activate a Python virtual environment
python -m venv .venv
# On Windows PowerShell:
.venv\Scripts\Activate.ps1
# On Linux/macOS:
source .venv/bin/activate

# 3. Upgrade pip and install backend dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 4. Configure environment variables
copy .env.example .env    # On Linux/macOS: cp .env.example .env

# 5. Seed the relational database with 38 agronomic disease profiles
python -m app.db.seed

# 6. Start FastAPI development server
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

* **API Server**: `http://localhost:8000/`
* **Health Check**: `http://localhost:8000/api/v1/health`
* **Interactive Swagger UI**: `http://localhost:8000/docs`
* **ReDoc Documentation**: `http://localhost:8000/redoc`

> [!IMPORTANT]
> **Model Loading Prerequisite**: Ensure `artifacts/efficientnet_b0.keras` is in place before initiating inference. If the model is absent, the backend server will still initialize successfully in degraded mode (`status: degraded`, `model_loaded: false`), but diagnostic prediction requests to `/api/v1/predict` will return HTTP 503 (`ModelNotAvailableException`).

> [!TIP]
> **Database Path Resolution (Phase 2.1A Fix)**: The backend automatically anchors relative SQLite paths to `plant_disease.db` at the project root regardless of whether launched from the project root or the `backend/` directory.

### 2. Frontend Setup & Startup
Open a second terminal in the project root:

```powershell
# 1. Navigate to frontend directory
cd frontend

# 2. Install JavaScript dependencies
npm install

# 3. Configure frontend environment variables
copy .env.example .env    # On Linux/macOS: cp .env.example .env

# 4. Start Vite development server
npm run dev
```

* **Web Application UI**: `http://localhost:5173/`

---

## 18. Docker Deployment

PlantDx includes a multi-container Docker configuration with unprivileged non-root users, healthchecks, and volume isolation.

> [!WARNING]
> **Docker Build Prerequisite**: The backend container build copies `artifacts/efficientnet_b0.keras` into the image (`COPY artifacts/efficientnet_b0.keras /app/artifacts/efficientnet_b0.keras`). Ensure the model file is downloaded (via `python scripts/download_model.py --tag <release-tag>`) before running `docker compose up --build`. Missing model weights will cause the Docker build to fail at the copy step.

```powershell
# 1. Build and launch services in detached mode
docker compose up --build -d

# 2. Inspect container status and healthchecks
docker compose ps

# 3. View live unified logs
docker compose logs -f

# 4. Stop containers safely
docker compose down
```

* **Frontend Web Application (via Nginx)**: `http://localhost:80`
* **Backend API (Direct access)**: `http://localhost:8000`

---

## 19. REST API Documentation

All API endpoints follow a standardized JSON envelope (`ApiResponse[T]`) with `success`, `data`, and `error` keys:

| HTTP Method | Endpoint | Description | Parameters / Payload |
|---|---|---|---|
| `GET` | `/` | Root server status and documentation link | None |
| `GET` | `/api/v1/health` | Comprehensive health check, model readiness, target layer status | None |
| `POST` | `/api/v1/predict` | Uploads foliar image, runs EfficientNet-B0 + Grad-CAM, returns diagnosis | `file` or `image` (multipart), `top_k` (1–38) |
| `GET` | `/api/v1/predictions` | Paginated diagnostic prediction history | `page`, `page_size`, `status` |
| `GET` | `/api/v1/predictions/{id}` | Detailed diagnostic record with linked disease profile | `id` (integer) |
| `DELETE`| `/api/v1/predictions/{id}` | Deletes prediction record and securely unlinks image files | `id` (integer) |
| `GET` | `/api/v1/predictions/{id}/image` | Securely streams original uploaded leaf image (`image/jpeg`) | `id` (integer) |
| `GET` | `/api/v1/predictions/{id}/gradcam` | Securely streams generated Grad-CAM overlay image (`image/jpeg`) | `id` (integer) |
| `GET` | `/api/v1/diseases` | Full catalog of all 38 botanical conditions | `skip`, `limit` |
| `GET` | `/api/v1/diseases/coverage` | Verification summary of database disease profile coverage | None |
| `GET` | `/api/v1/diseases/{id}` | Retrieves botanical profile by database ID | `id` (integer) |
| `GET` | `/api/v1/diseases/class/{class_name}` | Retrieves profile by exact model class name (e.g., `Tomato___Early_blight`) | `class_name` (string) |
| `GET` | `/api/v1/diseases/plant/{plant_name}` | Lists all conditions associated with host plant (e.g., `Apple`) | `plant_name` (string) |
| `GET` | `/api/v1/diseases/lookup/search` | Multi-parameter search across crop, disease, or symptoms | `plant`, `disease`, `q` |
| `GET` | `/api/v1/dashboard/stats` | Aggregated diagnosis statistics, healthy vs diseased ratio, pathogen breakdown | None |

*For complete request/response schemas and examples, refer to [`docs/API.md`](docs/API.md).*

---

## 20. Repository Structure

```text
plant-disease-ai/
├── .github/                         # GitHub Actions CI workflow & issue templates
│   ├── ISSUE_TEMPLATE/              # Bug report and feature request templates
│   ├── pull_request_template.md     # Standard PR checklist
│   └── workflows/ci.yml             # Automated CI pipeline (Backend, Frontend, Compose)
├── artifacts/                       # Trained model artifacts, class maps, metadata
│   ├── class_names.json             # Authoritative 38-class mapping array
│   ├── efficientnet_b0.keras        # Deployed EfficientNet-B0 model weights (28.36 MB)
│   ├── efficientnet_b0_metadata.json# Training hyperparameters and test metrics
│   ├── gradcam/                     # Verified Grad-CAM overlay output examples
│   └── *.png                        # Empirical model comparison & confusion matrix plots
├── backend/                         # FastAPI backend application
│   ├── app/                         # Core application package
│   │   ├── api/v1/                  # REST endpoints: routes_health.py, routes_prediction.py, routes_disease.py
│   │   ├── core/                    # Config (Pydantic Settings), logging configuration
│   │   ├── db/                      # Database engine, models (Prediction, Disease), seed script
│   │   ├── schemas/                 # Strict Pydantic v2 request/response schemas
│   │   ├── services/                # prediction_service.py, model_service.py, gradcam_service.py, disease_service.py
│   │   └── utils/                   # File validation, image processing, path containment
│   ├── requirements.txt             # Python backend dependencies
│   └── tests/                       # Backend pytest suite (72 unit test definitions)
├── data/                            # Dataset directories (excluded by .gitignore)
│   ├── plantvillage/                # 54,305 raw and partitioned foliar images
│   └── plantdoc/                    # 2,578 external generalization benchmark images
├── docs/                            # In-depth architectural & audit documentation
│   ├── API.md                       # Comprehensive REST endpoint specification
│   ├── ARCHITECTURE.md              # System design and component breakdown
│   ├── DATASET_DOCUMENTATION.md     # Detailed dataset and split documentation
│   ├── MODEL_DOCUMENTATION.md       # Detailed layer, parameter, and transfer learning documentation
│   ├── MODEL_REPRODUCIBILITY.md     # Exact reproduction and execution commands
│   ├── SECURITY.md                  # Security guidelines and threat mitigations
│   ├── SECURITY_THREAT_MODEL.md     # STRIDE security threat analysis (21 vectors)
│   ├── images/                      # Architecture diagrams and workflow charts (.png & .mmd)
│   └── images/screenshots/          # All 10 genuine high-DPI application screenshots
├── frontend/                        # React 19 + Vite Single-Page Application
│   ├── src/                         # Application source code
│   │   ├── components/              # ImageUploader, GradCAMViewer, PredictionResult, etc.
│   │   ├── pages/                   # Home.jsx, Diagnose.jsx, Dashboard.jsx, History.jsx, Diseases.jsx, Prediction.jsx, PredictionDetail.jsx, NotFound.jsx
│   │   ├── services/api.js          # Centralized Axios API client
│   │   └── test/                    # Vitest frontend unit & component test suite (59 tests)
│   ├── package.json                 # Node dependencies and scripts (Oxlint, Vite, Vitest)
│   └── vite.config.js               # Vite build configuration
├── ml/                              # Machine Learning research and training pipeline
│   ├── models/                      # Training checkpoints and exported weights
│   ├── reports/                     # Data split statistics, EDA, and evaluation logs
│   ├── src/                         # Preprocessing, training, Grad-CAM, PlantDoc eval scripts
│   └── tests/                       # ML pipeline automated unit tests (58 tests)
├── scripts/                         # Verification, benchmarking, and database seed scripts
├── .dockerignore                    # Build ignore rules preventing leaks into Docker
├── .gitignore                       # Git ignore preventing leaks of datasets, DBs, secrets
├── docker-compose.yml               # Multi-container orchestration specification
├── Dockerfile.backend               # Hardened Python 3.12-slim backend container
├── Dockerfile.frontend              # Multi-stage Node build -> Nginx frontend container
├── CONTRIBUTING.md                  # Guidelines for open-source contributors
├── CODE_OF_CONDUCT.md              # Contributor Covenant v2.1
├── LICENSE                          # MIT Open-Source License
├── README.md                        # Primary project documentation (this document)
└── SECURITY.md                      # GitHub vulnerability disclosure policy
```

### Key Modular Subsystems & Source Files
* `backend/app/api/v1/`: Versioned API endpoints (`routes_health.py`, `routes_prediction.py`, `routes_disease.py`).
* `backend/app/services/`: Modular domain business logic (`prediction_service.py`, `model_service.py`, `gradcam_service.py`, `disease_service.py`).
* `frontend/src/pages/`: Client-side view components (`Home.jsx`, `Diagnose.jsx`, `Dashboard.jsx`, `History.jsx`, `Diseases.jsx`, `Prediction.jsx`, `PredictionDetail.jsx`, `NotFound.jsx`).
* `ml/`: Model training pipelines, architecture definitions, and offline benchmark suites.
* `artifacts/`: Trained model weights (`efficientnet_b0.keras`), class dictionaries, and empirical visual assets.
* `docs/`: Comprehensive technical documentation, architecture designs, and security audits.

---

## 21. Application Screenshots

All ten screenshots represent genuine browser captures from the live running application at 2560 × 1680 resolution (2x Retina):

### 1. Home Page & Agricultural Overview
![PlantDx Home Page](docs/images/screenshots/01_home_hero.png)  
*Figure 3: PlantDx landing portal featuring hero headline, value proposition, quick diagnostic entry point, and responsible-use disclaimer banner.*

### 2. Home Page Statistics & Diagnostic Workflow Overview
![Home Page Statistics and Workflow](docs/images/screenshots/02_home_stats_and_workflow.png)  
*Figure 4: Scrolled home view rendering verified laboratory benchmark metrics (38 classes, 95.69% accuracy, 94.60% macro F1), the diagnostic workflow overview, and core technology stack badges.*

### 3. Diagnostic Workbench & Upload Interface
![Diagnostic Workbench & Upload Interface](docs/images/screenshots/03_diagnose_upload_interface.png)  
*Figure 5: Foliar leaf upload workbench with drag-and-drop zone, format restrictions (JPEG, PNG, WEBP under 10 MB), and sample guidelines.*

### 4. Prediction Result & Confidence Analysis
![Prediction Result & Confidence Analysis](docs/images/screenshots/04_prediction_result_workbench.png)  
*Figure 6: Real-time diagnostic card presenting detected crop, disease classification, confidence score badge (with triage alert for lower-certainty inputs), and Top-3 alternative candidates.*

### 5. Explainable AI: Grad-CAM Interactive Comparison (Slider Mode)
![Grad-CAM Saliency Viewer in Split Slider Mode](docs/images/screenshots/05_gradcam_slider_view.png)  
*Figure 7: Interactive Grad-CAM saliency inspection showing the original leaf photograph overlaid with an OpenCV JET colormap heatmap in split-slider mode with dynamic opacity control.*

### 6. Explainable AI: Grad-CAM Comparative View (Side-by-Side Mode)
![Grad-CAM Saliency Viewer in Side-by-Side Mode](docs/images/screenshots/06_gradcam_side_by_side.png)  
*Figure 8: Side-by-side comparative inspection mode presenting high-resolution original foliar input alongside the computed Class Activation Map.*

### 7. Agronomic Disease Information & Advisory
![Agronomic Disease Information & Advisory](docs/images/screenshots/07_disease_agronomic_guidance.png)  
*Figure 9: Curated agronomic guidance retrieving pathogen etiology, characteristic foliar symptoms, chemical fungicides/bactericides, and cultural preventive practices from the relational catalog.*

### 8. Telemetry & Analytics Dashboard
![Telemetry & Analytics Dashboard](docs/images/screenshots/08_analytics_dashboard.png)  
*Figure 10: Aggregate diagnostic metrics dashboard rendering telemetry and distribution metrics from an active demonstration session (illustrating healthy-to-diseased ratio, confidence distributions, and recent activity, not static database totals).*

### 9. Historical Predictions Explorer & Archive
![Historical Predictions Explorer & Archive](docs/images/screenshots/09_prediction_history_archive.png)  
*Figure 11: Paginated diagnostic history table showing timestamp, image thumbnail, predicted disease, confidence badge, and link to individual record details from an active demonstration session.*

### 10. Individual Prediction Audit Record
![Individual Prediction Audit Record](docs/images/screenshots/10_prediction_detail_apple_rust.png)  
*Figure 12: Permanent audit record for Apple Cedar Rust diagnosis showing timestamp, confidence, Top-3 candidates, Grad-CAM visual explanation, and record management controls.*

---

## 22. Experimental Results and Visualizations

The following empirical visualization artifacts are generated and stored in `artifacts/`:

| Visualization Artifact | File Reference | Technical Description |
|---|---|---|
| **Test Accuracy Comparison** | [`artifacts/model_accuracy_comparison.png`](artifacts/model_accuracy_comparison.png) | Bar chart comparing Baseline CNN (87.07%) vs EfficientNet-B0 (95.69%). |
| **Macro F1 Comparison** | [`artifacts/model_f1_comparison.png`](artifacts/model_f1_comparison.png) | Bar chart comparing Macro F1 (82.61% vs 94.60%) and Weighted F1. |
| **Parameter Efficiency** | [`artifacts/model_parameter_comparison.png`](artifacts/model_parameter_comparison.png) | Chart visualizing 68.34% parameter reduction (12.94M vs 4.10M weights). |
| **Confusion Matrix** | [`artifacts/efficientnet_b0_confusion_matrix.png`](artifacts/efficientnet_b0_confusion_matrix.png) | 38 × 38 normalized confusion matrix across 8,147 test images. |
| **Per-Class F1 Breakdown** | [`artifacts/per_class_f1_comparison.png`](artifacts/per_class_f1_comparison.png) | Comparative per-class F1 performance across all 38 classes. |
| **Grad-CAM Saliency Overlay** | [`artifacts/gradcam/gradcam_result.png`](artifacts/gradcam/gradcam_result.png) | Tri-pane visualization showing Original Leaf, Heatmap, and Overlaid Result. |

---

## 23. Security Measures

PlantDx underwent security hardening and threat modeling across 21 distinct vectors (documented in [`docs/SECURITY_THREAT_MODEL.md`](docs/SECURITY_THREAT_MODEL.md)):

* **Upload Hardening**:
  * MIME type whitelist enforcement (`image/jpeg`, `image/png`, `image/webp`).
  * Deep magic-byte inspection via PIL `img.verify()` to reject disguised scripts or polyglot payloads.
  * Server-generated UUID filenames (`img_{uuid}.ext`) prevent directory traversal and file overwriting.
  * 10 MB strict file payload limit; Pillow decompression bomb protection enabled.
* **Path Containment (`is_safe_path`)**:
  * Validates that all file reads and streaming endpoints strictly resolve within authorized storage directories, blocking directory traversal (`../`).
* **HTTP Security Headers**:
  * Injects `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: strict-origin-when-cross-origin`, `Permissions-Policy`, and strict `Content-Security-Policy`.
* **Safe Model Serialization**:
  * Uses the native Keras `.keras` zip archive format rather than legacy Python pickle formats.
* **Secret & Database Isolation**:
  * All SQLite database files, credentials (`.env`), and runtime caches (`.keras_cache`, `.matplotlib_cache`) are strictly excluded by `.gitignore` and `.dockerignore`.
  * Parameterized SQLAlchemy queries eliminate SQL injection vulnerabilities.

---

## 24. Automated Testing

The repository incorporates automated tests spanning ML inference, REST endpoints, UI components, and container specifications:

```powershell
# 1. Run Machine Learning Pipeline Tests (58 tests)
python -m pytest ml/tests -v

# 2. Run Backend Unit, Config & Security Tests
python -m pytest backend/tests -v

# 3. Run React Frontend Unit & Component Tests (59 tests)
cd frontend
npm test -- --run

# 4. Verify Frontend Distribution Build (Zero errors)
npm run build
```

### Test Suites & Verification Reconciliation

| Verification Scope | Suite / Command | Tests Executed | Passed | Notes |
|---|---|:---:|:---:|---|
| **Active Machine Learning Suite** | `pytest ml/tests -q` | 58 | 58 | Preprocessing, architectures, metrics, Grad-CAM, PlantDoc |
| **Active Frontend Component Suite**| `npm.cmd test -- --run` | 59 | 59 | React 19 UI, Grad-CAM viewer, confidence display, security |
| **Active Configuration Suite** | `pytest backend/tests/test_config_stabilization.py` | 7 | 7 | Path anchoring, DEBUG parsing, DB preservation |
| **Active Frontend Distribution Build**| `npm.cmd run build` | 1 | 1 | Vite v8.3.2 client compilation (0 warnings/errors) |
| **Active Verified Subtotal** | — | **124** | **124** | **100% Passing in Active Isolated Environment** |

#### Complete Repository Test Inventory:
* **Directly Executed & Passing in Isolated Sandbox**: **124 tests** (58 ML + 59 Frontend + 7 Backend Configuration).
* **Total Unit Test Definitions in Codebase**: **189 unit tests** (58 in `ml/tests/`, 59 in `frontend/src/test/`, 72 in `backend/tests/`).
  * *Note on Remaining Backend Tests (65 tests)*: Tests using Starlette's `TestClient` (such as `test_live_inference.py`, `test_phase14_edge_cases.py`, and `test_disease_information.py`) rely on `anyio` blocking portals and local TCP loopback sockets. In isolated, zero-network sandboxes, loopback socket binding is restricted. These execute cleanly in standard host/CI environments.
* **Historical Phase 17 Milestone Baseline**: **193 total passing checks** documented in `docs/PHASE_17_FINAL_QA_REPORT.md` (which tallied 58 ML tests + 58 Phase 17 backend tests + 52 Phase 17 frontend tests + 14 standalone security scripts + 10 performance audit checks + 1 build verification).

---

## 25. Limitations

1. **In-The-Wild Domain Shift**: High laboratory test accuracy (95.69% on PlantVillage) drops significantly (21.49% Top-1 on PlantDoc) under uncontrolled field conditions due to complex background foliage, weed clutter, and harsh shadows.
2. **Coarse Spatial Resolution**: Grad-CAM operates on the penultimate convolutional layer `top_conv` with a spatial grid of 7 × 7 cells. This coarse resolution limits precise spatial boundary interpretation and does not provide pixel-level lesion segmentation.
3. **Single-Leaf Assumption**: Preprocessing assumes a single dominant leaf centered in the frame; multi-leaf clusters or full-canopy drone photographs require prior object detection bounding.
4. **SQLite Single-Writer Concurrency**: SQLite utilizes file-level locking for write operations. High-concurrency deployments should transition to PostgreSQL using the provided SQLAlchemy configuration.
5. **Non-Causal Explanation**: Grad-CAM highlights image regions correlated with the prediction score; it does not provide formal causal biological proof of disease etiology.

---

## 26. Future Enhancements

The following extensions are planned for future development phases:

* **Domain Adaptation & In-Field Fine-Tuning**: Implement Domain-Adversarial Neural Networks (DANN) and augment training with diverse field imagery to close the laboratory-to-field generalization gap.
* **Fine-Grained Attention Architectures**: Benchmark modern Vision Transformers (ViT) and Swin Transformers with multi-head self-attention for higher-resolution spatial interpretability.
* **Multi-Lesion Object Detection & Segmentation**: Integrate YOLOv8-Seg or Mask R-CNN to segment individual lesions and quantify disease severity percentage (e.g., Leaf Area Index infection ratio).
* **Edge & Mobile Optimization**: Quantize models to INT8 TensorFlow Lite (`.tflite`) and ONNX formats for offline on-device mobile diagnosis in remote farming areas without cellular connectivity.
* **Multilingual Agricultural Extension**: Translate botanical management profiles into regional agricultural dialects to improve smallholder accessibility.

---

## 27. Academic Attribution

### Primary Datasets
* **PlantVillage Dataset**:  
  Hughes, D. P., & Salathé, M. (2015). *An open access repository of images on plant health to enable the development of mobile disease diagnostics*. arXiv preprint [arXiv:1511.08060](https://arxiv.org/abs/1511.08060). Released under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).
* **PlantDoc Dataset**:  
  Singh, D., Jain, N., Jain, P., Kayal, P., Kumawat, S., & Batra, N. (2020). *PlantDoc: a dataset for collaborative computer vision in agriculture*. In *Proceedings of the 7th ACM IKDD CoDS and 25th COMAD* (pp. 249–256). [doi:10.1145/3371158.3371196](https://doi.org/10.1145/3371158.3371196).

### Foundational Methodologies
* **EfficientNet Architecture**:  
  Tan, M., & Le, Q. V. (2019). *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks*. In *International Conference on Machine Learning (ICML)*, PMLR 97:6105–6114. [arXiv:1905.11946](https://arxiv.org/abs/1905.11946).
* **Grad-CAM Explainable AI**:  
  Selvaraju, R. R., Cogswell, M., Das, A., Vedaldi, A., Parikh, D., & Batra, D. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization*. In *IEEE International Conference on Computer Vision (ICCV)*, pp. 618–626. [doi:10.1109/ICCV.2017.74](https://doi.org/10.1109/ICCV.2017.74).

### Academic Project Context
* **Program**: Bachelor of Technology (B.Tech) in Artificial Intelligence & Data Science, Capstone Project (2025–2026).
* **Project Team Authors**:
  * **Akshita S S**
  * **Anusha G**
  * **Muthmayil M**

---

## 28. License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for complete details.

*Note: Individual datasets and pretrained backbones remain subject to their respective licenses (PlantVillage: CC BY 4.0; ImageNet weights: Apache 2.0).*
