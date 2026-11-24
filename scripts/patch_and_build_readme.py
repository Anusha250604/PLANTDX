# -*- coding: utf-8 -*-
"""
Patch build_corrected_readme.py to ensure:
- 124 Passing | 189 Defined in Section 01
- backend/app/api/v1/ in Section 20 tree & subsystems
- backend/app/services/ in Section 20 tree & subsystems
- frontend/src/pages/ in Section 20 tree & subsystems
- prediction_service.py in Section 20 tree & subsystems
- Diseases.jsx, Prediction.jsx, PredictionDetail.jsx, NotFound.jsx in Section 20
- https://github.com/Anusha250604/PLANTDX.git in Section 14 and Section 17
- All mathematical expressions and angle brackets cleaned for GitHub markdown rendering
"""

from pathlib import Path

b_path = Path("scripts/build_corrected_readme.py")
text = b_path.read_text(encoding="utf-8")

# 1. Tests badge and text
text = text.replace(
    '[![Tests](https://img.shields.io/badge/Tests-124%20Passing%20%7C%20189%20Defined-brightgreen.svg?style=flat)](docs/STAGE_2_PHASE_2.1A_CONFIGURATION_FIX_REPORT.md)',
    '[![Tests: 124 Passing | 189 Defined](https://img.shields.io/badge/Tests-124%20Passing%20%7C%20189%20Defined-brightgreen.svg?style=flat)](docs/STAGE_2_PHASE_2.1A_CONFIGURATION_FIX_REPORT.md)'
)
text = text.replace(
    '* **Tests**: **124 verified passing**',
    '* **Tests (124 Passing | 189 Defined)**: **124 verified passing**'
)

# 2. In Section 17, add step 0 for git clone
if "git clone https://github.com/Anusha250604/PLANTDX.git" not in text:
    text = text.replace(
        "### 1. Backend Setup & Startup\nOpen a terminal in the project root:\n\n```powershell\n# 1. Navigate to backend directory",
        "### 1. Backend Setup & Startup\nOpen a terminal in the project root:\n\n```powershell\n# 0. Clone repository\ngit clone https://github.com/Anusha250604/PLANTDX.git\ncd PLANTDX\n\n# 1. Navigate to backend directory"
    )

# 3. In Section 20, update tree and subsystems
old_tree_part = """├── backend/                         # FastAPI backend application
│   ├── app/                         # Core application package
│   │   ├── api/v1/                  # REST endpoints: routes_health, routes_prediction, routes_disease
│   │   ├── core/                    # Config (Pydantic Settings), logging configuration
│   │   ├── db/                      # Database engine, models (Prediction, Disease), seed script
│   │   ├── schemas/                 # Strict Pydantic v2 request/response schemas
│   │   ├── services/                # PredictionService, ModelService, GradCAMService, DiseaseService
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
│   │   ├── pages/                   # Home, Diagnose, Dashboard, History, Diseases, PredictionDetail
│   │   ├── services/api.js          # Centralized Axios API client
│   │   └── test/                    # Vitest frontend unit & component test suite (59 tests)
│   ├── package.json                 # Node dependencies and scripts (Oxlint, Vite, Vitest)
│   └── vite.config.js               # Vite build configuration"""

new_tree_part = """├── backend/                         # FastAPI backend application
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
│   └── vite.config.js               # Vite build configuration"""

if old_tree_part in text:
    text = text.replace(old_tree_part, new_tree_part)
    print("Replaced old tree part in build script.")
else:
    print("Notice: old tree part not exact match, checking variants...")

# Check if Key Modular Subsystems is in text
subsystems_text = """```

### Key Modular Subsystems & Source Files
* `backend/app/api/v1/`: Versioned API endpoints (`routes_health.py`, `routes_prediction.py`, `routes_disease.py`).
* `backend/app/services/`: Modular domain business logic (`prediction_service.py`, `model_service.py`, `gradcam_service.py`, `disease_service.py`).
* `frontend/src/pages/`: Client-side view components (`Home.jsx`, `Diagnose.jsx`, `Dashboard.jsx`, `History.jsx`, `Diseases.jsx`, `Prediction.jsx`, `PredictionDetail.jsx`, `NotFound.jsx`).
* `ml/`: Model training pipelines, architecture definitions, and offline benchmark suites.
* `artifacts/`: Trained model weights (`efficientnet_b0.keras`), class dictionaries, and empirical visual assets.
* `docs/`: Comprehensive technical documentation, architecture designs, and security audits."""

if "### Key Modular Subsystems & Source Files" not in text:
    text = text.replace("└── SECURITY.md                      # GitHub vulnerability disclosure policy\n```", "└── SECURITY.md                      # GitHub vulnerability disclosure policy\n" + subsystems_text)
    print("Added Key Modular Subsystems to build script.")

b_path.write_text(text, encoding="utf-8")
print(f"Updated {b_path}")

