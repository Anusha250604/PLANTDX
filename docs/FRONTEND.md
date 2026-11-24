# PlantDx Frontend Documentation & Engineering Guide

## 1. Overview & Objective

**PlantDx** provides an academic, production-grade web application interface for automated plant disease diagnosis and explainability. The frontend acts strictly as a presentation and interaction layer that consumes the asynchronous FastAPI backend REST services.

### Core Architecture Pipeline
```text
React 19 Frontend (Vite)
       ↓
Centralized API Service (fetch / FormData)
       ↓
FastAPI Backend (http://localhost:8000/api/v1)
       ↓
EfficientNetB0 Model (224x224 RGB Normalization & Softmax)
       ↓
Grad-CAM Heatmap Generation (top_conv Feature Maps)
       ↓
SQLite Database (Botanical Knowledge Base & Prediction Logging)
```

The frontend **does not** execute any machine-learning inference or heatmap rendering internally. All classification computations and saliency overlays are generated deterministically by the backend.

---

## 2. Technology Stack

* **UI Framework**: React 19 (`react` 19.2.8, `react-dom` 19.2.8)
* **Build Tool & Dev Server**: Vite 8 (`vite` 8.3.0, `@vitejs/plugin-react` 6.1.1)
* **Routing**: React Router 7 (`react-router-dom` 7.18.4)
* **Icons**: Lucide React (`lucide-react` 1.49.0)
* **Styling**: Vanilla CSS Design System with light agricultural aesthetic (`src/index.css`)
* **Test Runner & Utilities**: Vitest 5 (`vitest` 5.0.3, `@testing-library/react` 16.3.3, `@testing-library/jest-dom` 7.0.1, `jsdom` 30.1.2)

---

## 3. Directory & Component Structure

```text
frontend/
├── dist/                     # Optimized production bundle
├── public/
│   └── favicon.svg           # Application brand icon
├── src/
│   ├── components/
│   │   ├── Navbar.jsx        # Sticky navigation bar with live status indicator (● Backend Online)
│   │   ├── Footer.jsx        # Compact professional footer with stack credits and disclaimer
│   │   ├── Hero.jsx          # Hero section with headline, badge, and CTA buttons
│   │   ├── ProjectStats.jsx  # Verified laboratory metrics (38 classes, 95.69% test accuracy)
│   │   ├── HowItWorks.jsx    # 4-step workflow breakdown (Upload, Analyze, Explain, Understand)
│   │   ├── Technology.jsx    # Compact technology stack matrix
│   │   ├── ImageUploader.jsx # Accessible drag-and-drop & file selection zone with MIME validation
│   │   ├── ImagePreview.jsx  # Pre-submission review, file metadata, and Analyze trigger
│   │   ├── PredictionResult.jsx # Structured AI Prediction card with plant, condition, and status
│   │   ├── ConfidenceBar.jsx # Visual progress indicator with accessible ARIA progressbar
│   │   ├── TopPredictions.jsx # Ranked candidate list with relative probability bars
│   │   ├── DiseaseInformation.jsx # Botanical profile (About, Symptoms, Management, Prevention)
│   │   ├── GradCAMViewer.jsx # AI Explanation viewer (Side-by-Side & interactive comparison)
│   │   ├── LoadingState.jsx  # Accessible status announcement with pulsing spinner
│   │   ├── ErrorMessage.jsx  # Structured error alert with retry button
│   │   └── Disclaimer.jsx    # Agricultural advisory notice
│   ├── pages/
│   │   ├── Home.jsx          # Hero section, project statistics, workflow, and technology
│   │   ├── Diagnose.jsx      # Diagnostic workspace coordinating upload, inference, and results
│   │   ├── NotFound.jsx      # Accessible 404 fallback page
│   │   └── Prediction.jsx    # Backward-compatible alias exporting Diagnose
│   ├── services/
│   │   └── api.js            # Centralized API service with timeout and error mapping
│   ├── test/
│   │   ├── setup.js          # jsdom mock environment setup
│   │   └── frontend.test.jsx # 15/15 automated unit and integration tests
│   ├── App.css               # App-level layout overrides
│   ├── App.jsx               # React Router provider, layout wrapper, and health polling
│   ├── index.css             # Design tokens, typography, and utility classes
│   └── main.jsx              # React application entry point
├── .env                      # Local environment configuration
├── .env.example              # Template for environment configuration
├── index.html                # Semantic HTML5 entry with metadata
├── package.json
└── vite.config.js
```

---

## 4. Environment Configuration

The frontend dynamically queries the backend using the `VITE_API_BASE_URL` environment variable.

### Configuration Files
* `.env.example`:
  ```bash
  # PlantDx Frontend Environment Configuration
  VITE_API_BASE_URL=http://localhost:8000
  ```
* `.env`:
  ```bash
  VITE_API_BASE_URL=http://localhost:8000
  ```

---

## 5. Available Application Routes

| Path | Component | Purpose |
| :--- | :--- | :--- |
| `/` | `Home` | Landing page explaining the project, stats (95.69% accuracy, 38 classes), workflow, and stack. |
| `/diagnose` | `Diagnose` | Diagnostic workspace for uploading leaf specimens, previewing, running inference, inspecting Grad-CAM, and reviewing botanical disease management. |
| `*` | `NotFound` | Friendly 404 fallback with buttons returning to Home or Diagnose. |

---

## 6. Backend REST API Integration

All backend interactions are consolidated into `src/services/api.js`:

### 1. Health Status (`GET /api/v1/health`)
* **Function**: `checkHealth()`
* **Behavior**: Polled every 15 seconds by `App.jsx` to update `● Backend Online` / `● Backend Offline` in `Navbar.jsx`.

### 2. Disease Classification & Inference (`POST /api/v1/predict`)
* **Function**: `predictLeaf(imageFile, topK = 3)`
* **Protocol**: `multipart/form-data` with `top_k=3`.
* **Response Handling**: Returns `prediction_id`, `plant`, `disease`, `status`, `confidence`, `top_predictions`, `gradcam_url`, and `disease_information`.

### 3. Grad-CAM Visualization Stream (`GET /api/v1/predictions/{id}/gradcam`)
* **Function**: `getGradcamUrl(predictionId)`
* **Protocol**: Direct image stream (`image/jpeg`) rendered in `GradCAMViewer`.

### 4. Uploaded Original Image Stream (`GET /api/v1/predictions/{id}/image`)
* **Function**: `getOriginalImageUrl(predictionId)`
* **Protocol**: Direct image stream (`image/jpeg`) rendered side-by-side with the Grad-CAM heatmap.

---

## 7. User Interaction Workflows

### Step 1: Specimen Acquisition & Upload
* Drag-and-drop or file picker via `ImageUploader`.
* Supported formats: `.jpg`, `.jpeg`, `.png`, `.webp`.
* Client-side validation prevents oversized (>10MB) or non-image files from submitting.

### Step 2: Pre-Submission Preview
* `ImagePreview` displays the uploaded leaf specimen, filename, and formatted file size.
* Action buttons: *"Choose Different"* and *"Analyze Leaf"*.

### Step 3: Inference & Loading State
* Analyze button is disabled to prevent duplicate submissions.
* `LoadingState` displays an active spinner (*"Analyzing leaf..."*).

### Step 4: Results Inspection
* **Prediction Result Card**: Displays `AI Prediction` header, condition, status badge (`Healthy Plant`, `Disease Detected`, `Low Confidence`), confidence %, plant, and latency metrics.
* **Confidence Bar**: Displays exact prediction percentage with an accessible `role="progressbar"` element.
* **Top-K Predictions**: Renders candidate breakdown with individual probability bars.
* **AI Explanation (Grad-CAM)**:
  * *Side-by-Side Mode*: Input leaf vs. Grad-CAM heatmap overlay.
  * *Interactive Slider Mode*: Draggable divider comparing original tissue features to Grad-CAM heatmap activations.
  * *Spectrum Legend*: Heatmap colorbar explaining saliency from low importance (blue) to high lesion attention (red).
  * *Disclaimer*: *"Grad-CAM highlights image regions associated with the model's prediction. It does not establish biological causation."*
* **Disease Information**: Displays `About`, `Symptoms`, `General Management`, and `Prevention`. For healthy plants, displays reassuring foliar care guidelines.
* **Agricultural Advisory Disclaimer**: Emphasizes preliminary educational decision support.

---

## 8. Development & Build Commands

```powershell
cd d:\codes\plant-disease-ai\frontend

# 1. Install dependencies
npm.cmd install

# 2. Launch Vite development server (Default: http://localhost:5173)
npm.cmd run dev

# 3. Execute automated unit & integration test suite (15/15 tests)
npm.cmd test

# 4. Create optimized production build
npm.cmd run build

# 5. Preview production build locally
npm.cmd run preview
```

---

## 9. Troubleshooting

| Issue | Cause | Resolution |
| :--- | :--- | :--- |
| **"● Backend Offline" badge shown** | FastAPI server is not running on port 8000 | In backend folder, run: `python -m uvicorn app.main:app --port 8000` |
| **CORS error in browser console** | Origin mismatch | Verify `ALLOWED_ORIGINS` in `backend/app/core/config.py` includes `http://localhost:5173` |
| **"Unsupported file format" alert** | Selected file is not a supported image | Upload a valid JPG, PNG, or WEBP leaf image |
| **"File exceeds 10MB limit" alert** | Leaf photograph size exceeds 10 MB | Compress or resize the photograph under 10 MB |
| **Detailed disease info unavailable** | Prediction has `information_available: false` | Normal fallback: prediction and Grad-CAM are displayed, accompanied by an informational note |
