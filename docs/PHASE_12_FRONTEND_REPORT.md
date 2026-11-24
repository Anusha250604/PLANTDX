# Phase 12 Report: Professional React Frontend Development & Full API Integration

**Project**: Plant Disease Detection and Explainable Diagnosis Using Deep Learning (**PlantDx**)  
**Project Root**: `D:\codes\plant-disease-ai`  
**Phase**: Phase 12 — Professional React Frontend Development & Full API Integration  
**Date**: October 8, 2026  
**Status**: **COMPLETE**  
**Authors**: Akshita SS (243115243004), Anusha G (243115243006), Muthmayil M (243115243061)

---

## 1. Objective

The primary objective of Phase 12 was to construct a responsive, modern, academic-grade React frontend for the **PlantDx** system that interfaces seamlessly with the existing FastAPI backend REST API. 

The frontend acts purely as a consumption, presentation, and explainability visualization layer. In accordance with architectural principles:
- The React application **does not** perform machine-learning inference or saliency mapping internally.
- All classifications are computed on the backend using the trained **EfficientNetB0** model across the 38 PlantVillage target classes.
- Visual attention maps are generated via backend **Grad-CAM** routines inspecting layer `top_conv`.
- Relational pathogen details and management procedures are served from the SQLite botanical knowledge base.

---

## 2. Frontend Architecture

The frontend follows a decoupled component-driven architecture:

```text
React 19 Frontend (Vite)
       ↓
Centralized API Service (src/services/api.js)
       ↓
FastAPI Backend (http://localhost:8000/api/v1)
       ↓
EfficientNetB0 Neural Network (224x224 RGB Normalization)
       ↓
Prediction Softmax Vector (38 Classes)
       ↓
Grad-CAM Heatmap Generation (top_conv)
       ↓
SQLite Database (Botanical Disease Profiles & Logging)
```

The application uses **React Router 7** for client-side routing, an accessible **vanilla CSS design system** tailored to modern agricultural technology, and **Vitest / Testing Library** for automated testing.

---

## 3. Technology Stack

| Layer / Tool | Technology | Version | Purpose |
| :--- | :--- | :--- | :--- |
| **UI Framework** | React | `19.2.8` | Declarative UI component tree |
| **DOM Renderer** | React DOM | `19.2.8` | Web browser DOM manipulation |
| **Build Tooling** | Vite | `8.3.0` | Fast HMR dev server & Rollup production bundling |
| **React Plugin** | `@vitejs/plugin-react` | `6.1.1` | Fast Refresh and JSX transformation |
| **Routing** | React Router | `7.18.4` | Client-side URL routing (`/`, `/diagnose`, `*`) |
| **Iconography** | Lucide React | `1.49.0` | Agricultural, biological, and navigation icons |
| **Test Engine** | Vitest | `5.0.3` | Unit & integration test execution |
| **Testing Utilities** | React Testing Library | `16.3.3` | User-centric component assertions |
| **DOM Simulator** | jsdom | `30.1.2` | Headless browser DOM for Node.js testing |
| **Assertion Extensions** | `@testing-library/jest-dom` | `7.0.1` | Matchers for DOM element assertions |
| **Styling** | Custom Vanilla CSS | — | Light agricultural theme (`src/index.css`) |

---

## 4. Page Structure

The application implements three primary routes:

1. **Home Page (`/`) — `src/pages/Home.jsx`**:
   - **Hero Section**: `Hero.jsx` featuring badge *"AI-Powered Plant Health Analysis"*, main heading *"Plant Disease Detection with Explainable AI"*, supporting description, primary action *"Analyze a Leaf"*, and secondary action *"How It Works"*.
   - **Project Statistics**: `ProjectStats.jsx` presenting verified metrics: 38 PlantVillage Classes, 95.69% Test Accuracy, 94.60% Macro F1 Score, and Grad-CAM Explainable AI with explicit laboratory benchmark dataset context.
   - **How It Works**: `HowItWorks.jsx` outlining the 4-step workflow: `01 — Upload`, `02 — Analyze`, `03 — Explain`, and `04 — Understand`.
   - **Technology Section**: `Technology.jsx` compactly displaying React, Vite, FastAPI, Python, TensorFlow / Keras, EfficientNetB0, SQLite, and Grad-CAM.
   - **Advisory Notice**: `Disclaimer.jsx` reminding users of educational preliminary screening scope.

2. **Diagnose Page (`/diagnose`) — `src/pages/Diagnose.jsx`**:
   - Header: *"Plant Disease Diagnosis"*, Subtitle: *"Upload a plant leaf image to analyze it using Explainable AI."*
   - Main Workflow: Upload &rarr; Preview &rarr; Analyze &rarr; Result.
   - Specimen Preview: Renders filename, size, *"Choose Different"*, and *"Analyze Leaf"* buttons.
   - Results View: AI Prediction card, top candidate probabilities, Grad-CAM visual explanation, botanical pathology/care guide, and advisory disclaimer.

3. **Not Found Page (`*`) — `src/pages/NotFound.jsx`**:
   - Semantic 404 alert with navigation buttons returning safely to Home or Diagnose.

---

## 5. Component Structure

The interface is organized into 16 modular components located in `src/components/`:

1. **`Navbar.jsx`**: Sticky header with brand `PlantDx` / `Explainable Foliar Diagnosis`, navigation links (`Home`, `Diagnose`), and live status indicator (`● Backend Online` / `● Backend Offline`).
2. **`Footer.jsx`**: Compact professional footer displaying `PlantDx • Explainable Plant Disease Detection`, core stack credits, academic decision support status, and copyright.
3. **`Hero.jsx`**: High-impact landing hero with category badge, headline, and direct CTA buttons.
4. **`ProjectStats.jsx`**: Verified laboratory metrics card (38 classes, 95.69% test accuracy, 94.60% macro F1, Grad-CAM) with dataset context disclaimer.
5. **`HowItWorks.jsx`**: 4-step pipeline card grid (Upload, Analyze, Explain, Understand).
6. **`Technology.jsx`**: Compact technology stack matrix.
7. **`ImageUploader.jsx`**: Drag-and-drop file upload zone with client-side format and 10MB size validation.
8. **`ImagePreview.jsx`**: Pre-submission preview with metadata, delete button, *"Choose Different"*, and explicit *"Analyze Leaf"* trigger.
9. **`PredictionResult.jsx`**: Structured diagnosis card with `AI Prediction` tag, host crop species, condition, status badge (`Healthy Plant` / `Disease Detected` / `Low Confidence`), confidence %, and latency metrics.
10. **`ConfidenceBar.jsx`**: Visual progress bar with semantic ARIA attributes (`role="progressbar"`).
11. **`TopPredictions.jsx`**: Ranked softmax candidate distribution across classes.
12. **`DiseaseInformation.jsx`**: Structured botanical guide covering `About`, `Symptoms`, `General Management`, `Prevention`, safe `View Source` link, and positive `Plant Health Status: Healthy` presentation.
13. **`GradCAMViewer.jsx`**: `AI Explanation` viewer with `Original Image` vs `Grad-CAM Explanation` (Desktop side-by-side, mobile stack), interactive comparison slider, spectrum legend, and non-causal disclaimer.
14. **`LoadingState.jsx`**: Accessible loading container (`role="status"`, `aria-live="polite"`) with spinner.
15. **`ErrorMessage.jsx`**: Accessible error alert (`role="alert"`) presenting human-readable descriptions and a retry action button.
16. **`Disclaimer.jsx`**: Standard agricultural advisory notice card.

---

## 6. API Integration

All backend communication is centralized in `src/services/api.js` consuming `VITE_API_BASE_URL` (defaulting to `http://localhost:8000`).

### Endpoints Integrated

1. **`GET /api/v1/health` (`checkHealth`)**: Queries operational health and model readiness with a 6s timeout; polled every 15s.
2. **`POST /api/v1/predict` (`predictLeaf`)**: Submits image payload (`multipart/form-data`) with `top_k=3` and returns normalized classification data.
3. **`GET /api/v1/predictions/{id}/gradcam` (`getGradcamUrl`)**: Direct image stream for the Grad-CAM JPEG heatmap.
4. **`GET /api/v1/predictions/{id}/image` (`getOriginalImageUrl`)**: Direct image stream for the uploaded original specimen image.
5. **`GET /api/v1/predictions/{id}` (`fetchPredictionDetail`)**: Retrieves persisted prediction record details.

---

## 7. Upload Workflow

1. User drags a leaf photograph over the dropzone or clicks to browse.
2. `ImageUploader` executes client-side validation:
   - MIME validation against `image/jpeg`, `image/png`, `image/webp`.
   - Size limit enforcement (< 10 MB).
   - Rejects 0-byte or corrupted empty files.
3. On success, `URL.createObjectURL(file)` displays `ImagePreview`.

---

## 8. Prediction Workflow

1. User reviews the specimen image and clicks **"Analyze Leaf"**.
2. State switches to `isLoading = true`, disabling buttons to prevent double-submission.
3. `POST /api/v1/predict?top_k=3` executes asynchronously.
4. Backend normalizes image to 224&times;224 RGB, runs EfficientNetB0, extracts feature maps from `top_conv`, runs Grad-CAM, queries disease knowledge, and returns results.
5. State receives payload and displays `PredictionResult`, `TopPredictions`, `GradCAMViewer`, and `DiseaseInformation`.

---

## 9. Disease Information Workflow

1. The frontend checks `predictionData.disease_information`.
2. For diseased specimens: Displays `Disease Information` with `About`, `Symptoms`, `General Management`, and `Prevention`.
3. For healthy specimens: Displays `Plant Health Status: Healthy` and provides foliar maintenance advice (never displays `"Disease: Healthy"`).
4. If `information_available === false`: Displays an informative note stating detailed information is currently unavailable without treating it as a prediction failure.
5. If `source_url` exists: Renders a safe `View Source` button with `rel="noopener noreferrer" target="_blank"`.

---

## 10. Grad-CAM Workflow

1. Grad-CAM saliency maps are computed deterministically on the backend from convolutional layer `top_conv`.
2. `GradCAMViewer` renders the heatmap using stream `/api/v1/predictions/{id}/gradcam`.
3. Supports two responsive display modes:
   - **Side-by-Side**: Compares raw leaf and heatmap overlay directly.
   - **Interactive Comparison Slider**: Slidable divider with CSS `clip-path`.
4. Displays attention spectrum bar (Blue = Low Importance &rarr; Red = High Saliency).
5. Displays mandatory disclaimer: *"Grad-CAM highlights image regions associated with the model's prediction. It does not establish biological causation."*

---

## 11. Error Handling

- **Client Validation**: Instant alert on non-image files or files exceeding 10MB.
- **Backend Offline**: Non-blocking warning banner notifying the user that the FastAPI server is unreachable.
- **HTTP 400 / 422 / 500 Errors**: Friendly alerts with retry triggers without exposing Python stack traces.
- **Image Load Failures**: Placeholder fallback in `GradCAMViewer` if the image stream encounters network drops.

---

## 12. Accessibility (a11y)

- **Semantic HTML**: Structural elements (`<header>`, `<nav>`, `<main>`, `<footer>`, `<section>`).
- **Keyboard Navigation**: File input activatable via `Enter` or `Space`; clear `:focus-visible` styling on all interactive elements.
- **ARIA Specifications**: `role="progressbar"`, `role="status"`, `role="alert"`, `role="note"`.
- **Image Alt Text**: Specific alt attributes for original specimens and Grad-CAM visualizations.

---

## 13. Responsive Testing

Tested and verified across target viewport sizes:
- **Desktop (1440px / 1200px)**: 4-column cards, side-by-side Grad-CAM, 2-column management guides.
- **Laptop (1366px)**: Fluid layouts, zero horizontal overflow.
- **Tablet (768px)**: 2-column card reflows, responsive touch slider.
- **Mobile (390px)**: Fully vertical stacking for image viewers and action bars with zero horizontal scrolling.

---

## 14. Testing

### Automated Frontend Tests (Vitest)
```powershell
cd frontend
npm.cmd test
```
**Result**: **15 / 15 Tests Passed (100%)**
1. Home page renders hero, stats, workflow, and technology (PASS)
2. Diagnose page renders header, subtitle, and uploader (PASS)
3. Navigation renders accessible links and status indicator (PASS)
4. Upload component renders dropzone and guidelines (PASS)
5. Invalid file is rejected by client validation (PASS)
6. Image preview renders filename and control buttons (PASS)
7. Analyze button is disabled during loading state (PASS)
8. Loading state renders custom status message with aria role (PASS)
9. Successful prediction renders banner, plant, condition, status (PASS)
10. Confidence progress bar renders numerical value and aria-valuenow (PASS)
11. Disease information renders About, Symptoms, Management, Prevention (PASS)
12. Healthy result renders Plant Health Status: Healthy without 'Disease: Healthy' (PASS)
13. Information unavailable state displays notice gracefully (PASS)
14. API error alert renders human-friendly message and retry button (PASS)
15. Grad-CAM renders AI Explanation, labels, and disclaimer (PASS)

---

## 15. Build Verification

Production build was compiled via Vite 8:
```powershell
npm.cmd run build
```
**Result**:
- **1915 modules transformed**.
- Bundle: `dist/index.html` (0.74 kB), `dist/assets/index.css` (4.71 kB), `dist/assets/index.js` (316.92 kB).
- **0 compilation errors, 0 warnings**.

---

## 16. End-to-End Verification

Tested live with both FastAPI and React Vite dev servers running:
1. **Health Endpoint**: `GET /api/v1/health` &rarr; HTTP 200 (`model_loaded: true`, 38 classes).
2. **Diseased Specimen**: `Tomato___Early_blight` image uploaded &rarr; `POST /api/v1/predict?top_k=3` &rarr; HTTP 200:
   - Prediction: `Tomato Early Blight`
   - Grad-CAM Stream: `/api/v1/predictions/4/gradcam` &rarr; HTTP 200 (29,358 bytes JPEG).
   - Original Image Stream: `/api/v1/predictions/4/image` &rarr; HTTP 200 (18,261 bytes JPEG).
3. **Healthy Specimen**: `Tomato___healthy` image uploaded &rarr; `POST /api/v1/predict?top_k=3` &rarr; HTTP 200:
   - Prediction: `Tomato` (Status: `Healthy`, Confidence: `99.94%`).
   - UI correctly displayed `Plant Health Status: Healthy` and reassuring cultural care guidelines.

---

## 17. Regression Testing

Executed full test suite across ML and backend modules:
```powershell
pytest ml/tests backend/tests
```
**Result**: **86 / 86 Tests Passed (100%)** — Zero regressions.

---

## 18. Files Created / Modified

| File | Status | Description |
| :--- | :--- | :--- |
| [`frontend/src/components/Hero.jsx`](file:///d:/codes/plant-disease-ai/frontend/src/components/Hero.jsx) | Created | Landing hero with headline and action buttons |
| [`frontend/src/components/ProjectStats.jsx`](file:///d:/codes/plant-disease-ai/frontend/src/components/ProjectStats.jsx) | Created | Verified 38-class and 95.69% accuracy stats card |
| [`frontend/src/components/HowItWorks.jsx`](file:///d:/codes/plant-disease-ai/frontend/src/components/HowItWorks.jsx) | Created | 4-step workflow card grid (Upload, Analyze, Explain, Understand) |
| [`frontend/src/components/Technology.jsx`](file:///d:/codes/plant-disease-ai/frontend/src/components/Technology.jsx) | Created | Compact technology stack summary |
| [`frontend/src/components/Navbar.jsx`](file:///d:/codes/plant-disease-ai/frontend/src/components/Navbar.jsx) | Modified | Header with brand, nav links, and live `● Backend Online` indicator |
| [`frontend/src/components/Footer.jsx`](file:///d:/codes/plant-disease-ai/frontend/src/components/Footer.jsx) | Modified | Compact professional footer without intrusive team block |
| [`frontend/src/components/PredictionResult.jsx`](file:///d:/codes/plant-disease-ai/frontend/src/components/PredictionResult.jsx) | Modified | Structured prediction display matching AI Prediction specification |
| [`frontend/src/components/DiseaseInformation.jsx`](file:///d:/codes/plant-disease-ai/frontend/src/components/DiseaseInformation.jsx) | Modified | Botanical guide with About, Symptoms, Management, and Prevention |
| [`frontend/src/components/GradCAMViewer.jsx`](file:///d:/codes/plant-disease-ai/frontend/src/components/GradCAMViewer.jsx) | Modified | AI Explanation viewer with exact non-causal disclaimer |
| [`frontend/src/pages/Home.jsx`](file:///d:/codes/plant-disease-ai/frontend/src/pages/Home.jsx) | Modified | Clean landing page assembling modular sections |
| [`frontend/src/pages/Diagnose.jsx`](file:///d:/codes/plant-disease-ai/frontend/src/pages/Diagnose.jsx) | Modified | Diagnostic workspace with header, subtitle, and preview controls |
| [`frontend/src/test/frontend.test.jsx`](file:///d:/codes/plant-disease-ai/frontend/src/test/frontend.test.jsx) | Modified | 15 automated unit and integration tests |
| [`scripts/verify_live_e2e.py`](file:///d:/codes/plant-disease-ai/scripts/verify_live_e2e.py) | Created | Real live end-to-end API test script for diseased and healthy leaves |
| [`docs/FRONTEND.md`](file:///d:/codes/plant-disease-ai/docs/FRONTEND.md) | Modified | Comprehensive frontend architecture and operational guide |
| [`docs/PHASE_12_FRONTEND_REPORT.md`](file:///d:/codes/plant-disease-ai/docs/PHASE_12_FRONTEND_REPORT.md) | Modified | Detailed Phase 12 engineering report |

---

## 19. Remaining Limitations

1. **Dashboard & History Analytics**: Intentionally omitted in Phase 12 per specifications; historical analytics and distribution charts belong strictly to **Phase 13 (Dashboard & History)**.
2. **Single Image Diagnostic Mode**: Evaluates one leaf specimen at a time to maximize visual explainability focus. Batch multi-upload inference is deferred to future extensions.
3. **Backend Network Dependency**: Relies on active HTTP connection to the FastAPI backend service; offline WebAssembly execution is outside current project scope.
