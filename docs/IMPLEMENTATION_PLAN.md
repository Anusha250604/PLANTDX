# Project Implementation Plan (18 Phases)

This roadmap outlines the systematic development lifecycle for the **Plant Disease Detection and Explainable Diagnosis Using Deep Learning** project.

---

### Phase 1 – Project Setup [COMPLETED]
* **Goal**: Establish a clean, modular, and runnable foundation for the entire platform without premature training or fabricated results.
* **Main Tasks**:
  * Create repository directory hierarchy (`backend/`, `frontend/`, `ml/`, `artifacts/`, `data/`, `docs/`, `experiments/`, `scripts/`, `tests/`).
  * Configure environment templates, `.gitignore`, and MIT license.
  * Scaffold FastAPI backend with root, health, and placeholder routes.
  * Scaffold React + Vite frontend with navigation shell and health indicator.
  * Set up SQLite database connection and SQLAlchemy models.
* **Expected Output**: Runnable backend server (`GET /`, `GET /api/v1/health`), runnable React frontend, and passed health check tests.
* **Completion Criteria**: Backend and frontend start without errors; health check responds with 200 OK; no fake models or fake predictions exist.

---

### Phase 2 – Dataset Preparation [COMPLETED]
* **Goal**: Acquire and partition the primary PlantVillage dataset and secondary PlantDoc evaluation set.
* **Main Tasks**:
  * Download verified PlantVillage image archives into `data/plantvillage/`.
  * Validate image file integrity (filter corrupted files and unsupported formats).
  * Implement dynamic class discovery from subdirectories in `ml/src/dataset.py`.
  * Split data into 70% Train, 15% Validation, and 15% Test partitions using a fixed seed (`seed=42`).
* **Expected Output**: Structured dataset splits and auto-generated `class_names.json`.
* **Completion Criteria**: Verified image count; no data leakage between train and test splits; reproducible split files.

---

### Phase 3 – Preprocessing and Augmentation [COMPLETED]
* **Goal**: Implement botanical image resizing, RGB tensor normalization, and realistic data augmentation.
* **Main Tasks**:
  * Build standardized image resizing to $224 \times 224$ pixels.
  * Implement Keras preprocessing layers: RandomFlip, RandomRotation ($\le 5\%$), RandomZoom ($\le 10\%$), and subtle contrast shifts.
  * Avoid unrealistic distortions that obliterate chlorotic halos or necrotic spots.
* **Expected Output**: Modular preprocessing pipeline in `ml/src/preprocessing.py` and `ml/src/augmentation.py`.
* **Completion Criteria**: Batch image tensors verify shape `(batch, 224, 224, 3)` and display authentic lesion features under augmentation.

---

### Phase 4 – Exploratory Data Analysis (EDA) [COMPLETED]
* **Goal**: Understand dataset class balance, spatial resolutions, and pathology patterns.
* **Main Tasks**:
  * Execute analysis in `ml/src/eda.py` and `ml/src/visualize_samples.py`.
  * Plot class frequency distributions and identify majority/minority classes.
  * Inspect image dimensions, formats, and quality flags without fabrication.
* **Expected Output**: Dataset distribution charts, summary tables, and comprehensive `EDA_REPORT.md`.
* **Completion Criteria**: Documented distribution statistics without synthetic numbers; 38 unit tests passing.

---

### Phase 5 – Baseline CNN
* **Goal**: Build and train a custom simple Convolutional Neural Network to serve as an empirical benchmark.
* **Main Tasks**:
  * Implement a 3-block Conv2D + BatchNorm + MaxPooling2D architecture in `ml/src/model.py`.
  * Train baseline model on the training split using categorical crossentropy.
  * Record accuracy, loss, and training duration.
* **Expected Output**: Trained baseline model weights in `ml/models/` and performance logs in `experiments/experiments_log.csv`.
* **Completion Criteria**: Convergence on training set; established numerical baseline to benchmark transfer learning.

---

### Phase 6 – EfficientNetB0 Transfer Learning
* **Goal**: Implement two-stage transfer learning with pre-trained ImageNet weights.
* **Main Tasks**:
  * Construct EfficientNetB0 backbone with GlobalAveragePooling2D, Dropout (0.3), and Softmax head.
  * Execute Stage 1: Train classification head with frozen backbone ($\eta = 10^{-3}$).
  * Execute Stage 2: Unfreeze top 20 convolutional layers ($\eta = 10^{-5}$) while preserving BatchNorm running statistics.
  * Apply callbacks: `ModelCheckpoint`, `EarlyStopping`, and `ReduceLROnPlateau`.
* **Expected Output**: Trained production model artifact `plant_disease_model.keras` and training log CSV.
* **Completion Criteria**: Validation accuracy demonstrates significant improvement over the Phase 5 baseline CNN.

---

### Phase 7 – Model Evaluation
* **Goal**: Quantify classification performance on the unseen test split.
* **Main Tasks**:
  * Compute Accuracy, Macro Precision, Macro Recall, Macro F1, and Weighted F1 using scikit-learn.
  * Generate high-resolution Confusion Matrix heatmap.
  * Generate per-class classification report CSV.
  * Plot training/validation accuracy and loss curves across epochs.
* **Expected Output**: `metrics.json`, `confusion_matrix.png`, `accuracy_plot.png`, `loss_plot.png`, `classification_report.csv` in `ml/reports/` and `artifacts/`.
* **Completion Criteria**: All evaluation artifacts generated from true model predictions on held-out test data.

---

### Phase 8 – Grad-CAM Explainability
* **Goal**: Produce visual heatmaps explaining the leaf regions influencing network decisions.
* **Main Tasks**:
  * Dynamically identify the last convolutional feature map (`top_conv`) using `tf.GradientTape`.
  * Compute class-specific gradients, globally pool weights, and apply ReLU filtering.
  * Overlay normalized heatmap with OpenCV `COLORMAP_JET` onto original leaf specimens ($\alpha = 0.45$).
* **Expected Output**: Grad-CAM module in `ml/src/gradcam.py` and service in `backend/app/services/gradcam_service.py`.
* **Completion Criteria**: Hotspot activations accurately localize lesion areas rather than background artifacts.

---

### Phase 9 – PlantDoc Real-World Evaluation
* **Goal**: Assess the laboratory-to-field generalization gap.
* **Main Tasks**:
  * Ingest external PlantDoc test imagery in `data/plantdoc/`.
  * Run trained EfficientNetB0 inference without fine-tuning on field images.
  * Measure performance drop caused by background clutter, lighting variations, and occlusion.
* **Expected Output**: Comparative generalization report in `docs/DATASET.md` and `docs/EXPERIMENTS.md`.
* **Completion Criteria**: Empirical quantification of real-world domain shift documented with research gap analysis.

---

### Phase 10 – FastAPI Backend Integration [COMPLETED]
* **Goal**: Transition from Phase 1 placeholders to active model inference and artifact streaming.

* **Main Tasks**:
  * Integrate `ModelService` with `plant_disease_model.keras` and `class_names.json`.
  * Wire `POST /api/v1/predict` to run image validation, preprocessing, inference, and Grad-CAM generation.
  * Expose image and Grad-CAM streaming endpoints.
* **Expected Output**: Fully functional REST prediction endpoints.
* **Completion Criteria**: Successful inference responses returning predicted class, confidence, top-k list, and Grad-CAM URL.

---

### Phase 11 – Database & Disease Information Completion [COMPLETED]
* **Goal**: Persist complete diagnostic history, map all 38 EfficientNetB0 model classes into relational database catalog with zero hallucinations, traceable extension sources, explicit healthy class handling, and automated coverage tracking.
* **Main Tasks**:
  * Extend `disease_information` table schema safely with non-destructive migration (`_upgrade_sqlite_schema`).
  * Map 100% of the 38 model classes (26 verified disease profiles + 12 healthy plant categories).
  * Enforce Data Integrity Rule: Zero fabricated symptoms, chemical dosages, or biological mechanisms.
  * Implement deterministic, idempotent seeding (`seed_disease_information`) and multi-parameter disease search.
  * Integrate prediction pipeline directly with disease lookup, populating `display_name`, `information_available`, `disease_information`, and safe educational messages.
  * Develop Phase 11 test suite (`backend/tests/test_disease_information.py`) and verification script (`scripts/verify_phase11_database.py`).
* **Expected Output**: Fully populated database entries accessible via `GET /api/v1/diseases`, coverage report in `data/plantdisease_database_coverage.json` and `docs/PHASE_11_DATABASE_REPORT.md`.
* **Completion Criteria**: 10/10 automated verification checks pass; 86/86 total tests pass; zero duplicate mappings; traceable agricultural sources.

---

### Phase 12 – React Frontend Feature Expansion [COMPLETED]
* **Goal**: Build out complete interactive user workflows in the client application.
* **Main Tasks**:
  * Implement active image upload and preview in `ImageUploader.jsx`.
  * Implement `PredictionCard.jsx` displaying confidence, status, and agricultural disclaimer.
  * Implement `ConfidenceChart.jsx` showing top candidate probability distribution.
  * Implement `GradCAMViewer.jsx` with side-by-side and interactive overlay slider.
* **Expected Output**: Dynamic, responsive frontend connected to backend APIs.
* **Completion Criteria**: User can upload a leaf, observe progress indicator, and inspect predictions with Grad-CAM overlays.

---

### Phase 13 – Dashboard & Analytics [COMPLETED]
* **Goal**: Provide aggregated metrics and disease frequency distributions.
* **Main Tasks**:
  * Build `GET /api/v1/dashboard/stats` aggregating real prediction records.
  * Display total predictions, healthy vs. diseased counts, and average confidence in `DashboardStats.jsx` and `Dashboard.jsx`.
  * Render pathogen frequency charts from real database records.
  * Implement complete searchable, filterable history archive and prediction detail views.
* **Expected Output**: Live analytics dashboard and historical retrospective.
* **Completion Criteria**: Accurately reflects database state; gracefully handles zero predictions without fake data; passes 10/10 automated verifications.

---

### Phase 14 – Comprehensive Testing [COMPLETED]
* **Goal**: Verify robustness, edge cases, input validation, and end-to-end integration across all system components without modifying frozen ML models or fabricating data.
* **Main Tasks**:
  * Execute comprehensive image validation (corrupted files, empty files, oversized payloads, non-image MIME types, unsupported extensions).
  * Validate API routing and boundary conditions (404/422 handling, negative IDs, out-of-bounds pagination, empty searches).
  * Perform prediction probability validity, top-k monotonic ordering, and consecutive multi-crop inference checks.
  * Verify distinct healthy foliage semantics ("Plant Health Status: Healthy") and safe non-misleading advice.
  * Validate Grad-CAM saliency overlays, native aspect ratio preservation, and non-causal academic disclaimers.
  * Verify database referential integrity, foreign key cascading deletions, and filesystem unlinking synchronization.
  * Test dashboard zero-record empty-state behavior and real-time metric recalculations.
  * Validate history filtering, multi-parameter search, and pagination slicing.
  * Test responsive breakpoints (1440px, 1366px, 768px, 390px) and accessibility semantics.
  * Develop Phase 14 test suites (`backend/tests/test_phase14_edge_cases.py`, `frontend/src/test/phase14_edge_cases.test.jsx`) and verification script (`scripts/verify_phase14.py`).
* **Expected Output**: Exhaustive test suites, strategy plan in `docs/PHASE_14_TEST_PLAN.md`, and complete execution report in `docs/PHASE_14_TEST_REPORT.md`.
* **Completion Criteria**: 100% test pass rate across ML (58/58), Backend (41/41), Frontend (47/47), automated verification (13/13), and production build; zero regressions.

---

### Phase 15 – Security Hardening & Secure Configuration [COMPLETED]
* **Goal**: Perform an exhaustive, application-wide security review and hardening across all platform components without modifying frozen ML models or altering the architecture.
* **Main Tasks**:
  * Execute comprehensive security audit across uploads, APIs, databases, static files, and client-side rendering.
  * Formulate 21-vector security threat model in `docs/SECURITY_THREAT_MODEL.md`.
  * Harden foliar upload pipeline against MIME spoofing, extension renaming, and image decompression bombs (`Image.MAX_IMAGE_PIXELS = 25_000_000`).
  * Enforce strict directory containment (`is_safe_path`) and path traversal protection across all streaming and deletion endpoints.
  * Sanitize original filenames (`sanitize_client_filename`) before database recording.
  * Harden API endpoints with Pydantic bounds (`top_k: 1-38`, `page_size: 1-100`, string length constraints).
  * Inject modern HTTP security headers (`X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`, `Permissions-Policy`, `CSP`) and restrict CORS HTTP methods.
  * Implement universal unhandled exception handler suppressing Python tracebacks and internal server details.
  * Prevent client-side XSS by sanitizing external links (`source_url`) and avoiding raw HTML injection.
  * Audit Node.js (`npm audit`: 0 vulnerabilities) and Python dependencies.
  * Develop Phase 15 test suites (`backend/tests/test_phase15_security.py`, `frontend/src/test/phase15_security.test.jsx`) and verification script (`scripts/verify_phase15_security.py`).
* **Expected Output**: Hardened platform, comprehensive threat model in `docs/SECURITY_THREAT_MODEL.md`, architectural security guide in `docs/SECURITY.md`, and audit report in `docs/PHASE_15_SECURITY_REPORT.md`.
* **Completion Criteria**: 100% test pass rate across ML (58/58), Backend (58/58), Frontend (52/52), automated verification (14/14), and live security smoke tests; zero regressions.

---

### Phase 16 – Performance Optimization, Profiling & Benchmarking [COMPLETED]
* **Goal**: Systematically profile, benchmark, and optimize inference latency, database query throughput, and frontend bundle delivery without modifying frozen model weights or fabricating synthetic metrics.
* **Main Tasks**:
  * Measure empirical baseline across all 10 endpoints and internal pipeline stages with monotonic timers (`time.perf_counter()`), statistical percentiles ($p_{50}, p_{95}, p_{99}$), and process memory tracking (`psutil`).
  * Optimize Grad-CAM generation by constructing and caching the multi-output gradient model (`_grad_model_cache`), eliminating dynamic graph reconstruction.
  * Optimize inference invocation via direct callable execution avoiding Keras batch iterator dispatch overhead.
  * Eliminate redundant image decoding by returning verified PIL instances from `validate_and_save_upload` directly into `preprocess_image`.
  * Eliminate database N+1 queries in history listing by applying `joinedload(Prediction.details)` on pagination fetch.
  * Consolidate 7 individual dashboard metric queries into a single SQL aggregate query with `CASE` expressions.
  * Implement 300 ms debounce for frontend prediction history search filter in `History.jsx`.
  * Optimize frontend bundle size via manual vendor chunking (`vendor`, `charts`, `icons`) and route-level lazy loading (`React.lazy` + `Suspense`), reducing initial JavaScript entry bundle from 358.85 kB to 50.18 kB (-86%).
  * Develop comprehensive benchmark suite (`scripts/benchmark_phase16.py`) and verification audit (`scripts/verify_phase16.py`).
* **Expected Output**: Empirical comparison artifacts (`artifacts/phase16/comparison.json`, `comparison.csv`), benchmark report in `docs/PHASE_16_PERFORMANCE_OPTIMIZATION_REPORT.md`.
* **Completion Criteria**: 10/10 automated verification checks pass; 100% test pass rate across ML (58/58), Backend (58/58), Frontend (52/52); Grad-CAM latency reduced by 56.55%; DB queries reduced by up to 95.05%; total prediction latency reduced by 43.65%.

---

### Phase 17 – Final Quality Assurance, Integration Validation & Documentation [COMPLETED]
* **Goal**: Perform comprehensive final quality assurance of the existing PlantDx platform, verifying end-to-end correctness, model integrity, security controls, test coverage, and documentation readiness without modifying frozen model weights or deleting historical data.
* **Main Tasks**:
  * Verify strict repository identity (`D:\codes\plant-disease-ai`) and isolate from external projects.
  * Audit EfficientNetB0 production model artifact (`artifacts/efficientnet_b0.keras`, SHA-256 verified) and 38-class metadata (`artifacts/class_names.json`).
  * Reconcile dataset split manifests (54,305 images) and historical evaluation metrics (Baseline CNN 87.07% vs. EfficientNetB0 95.69% vs. PlantDoc 21.49%).
  * Verify SQLite database integrity (38 disease profiles, 91 predictions, 100% referenced image/Grad-CAM files accounted for on disk).
  * Recheck Phase 15 security controls (14/14 automated checks passing, path containment, MIME validation, security headers).
  * Recheck Phase 16 performance optimizations (10/10 automated checks passing, Grad-CAM caching, bundle chunking).
  * Execute all test suites: ML (58/58), Backend (58/58), Frontend (52/52), and production build.
  * Execute controlled 16-step end-to-end acceptance test using a genuine PlantVillage specimen with clean lifecycle teardown.
  * Create release artifacts: `docs/PHASE_17_RELEASE_READINESS_CHECKLIST.md` (55/55 PASS) and `docs/PHASE_17_FINAL_QA_REPORT.md`.
* **Expected Output**: Verified test suites (193/193 total passing checks), release readiness checklist, and final QA report.
* **Completion Criteria**: 100% test pass rate across all suites; zero data loss; zero model regressions; release readiness status verified as PASS.

---

### Phase 18 – Deployment + GitHub Preparation/Upload [PENDING]
* **Goal**: Prepare production deployment configurations, containerization, and publish the final repository to GitHub.
* **Main Tasks**:
  * Prepare production Docker multi-stage builds for backend and frontend.
  * Validate Docker Compose orchestrator.
  * Prepare clean Git repository initialization, branch protection, and `.gitignore` auditing.
  * Prepare release tags, release notes, and public deployment guides.
* **Prerequisites**: Phase 17 COMPLETE; explicit user confirmation to proceed.

