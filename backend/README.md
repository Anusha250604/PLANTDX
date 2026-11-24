# Plant Disease Detection Backend (FastAPI)

This is the backend service for the **Plant Disease Detection and Explainable Diagnosis** project.

## Technologies
- **Python**: 3.11+
- **FastAPI**: Asynchronous web API framework
- **Pydantic v2 & Pydantic Settings**: Data validation & environment parsing
- **SQLAlchemy 2.0**: Relational Object Relational Mapper
- **SQLite**: Default relational database (`plant_disease.db`)
- **Uvicorn**: ASGI web server

## Directory Structure
```text
backend/
├── app/
│   ├── api/v1/         # Health, Prediction, Disease routes
│   ├── core/           # Configuration and structured logging
│   ├── db/             # SQLAlchemy models, database session, seed data
│   ├── schemas/        # Pydantic request/response schemas
│   ├── services/       # Model, Prediction, Grad-CAM, and Disease services
│   └── utils/          # File and image handling helpers
├── tests/              # Automated pytest suite
├── uploads/            # Temporary upload storage
├── outputs/            # Explainability outputs
├── requirements.txt    # Production dependencies
├── .env.example        # Environment variable template
└── README.md
```

## Running Locally (Windows & Linux)

### Model Artifact Prerequisite
The production model artifact (`artifacts/efficientnet_b0.keras`) is excluded from Git to keep the repository clone size under 20 MB. Before running inference, download the weights from GitHub Releases into the `artifacts/` directory:

```powershell
# From project root (replace <release-tag> with actual published tag, e.g. v1.0.0):
python scripts/download_model.py --tag <release-tag>
```

> [!NOTE]
> The release tag is illustrative; the release has not yet been created. If the model file is absent, the backend server will still start successfully in **degraded development mode**—the disease knowledge catalog (`/api/v1/diseases`), dashboard telemetry (`/api/v1/dashboard/stats`), and prediction history (`/api/v1/predictions`) remain fully operational. However, foliar prediction requests (`POST /api/v1/predict`) will return HTTP 503 until the model artifact is present.

### Startup Steps
```powershell
# Create & activate virtual environment
python -m venv .venv
# On Windows:
.venv\Scripts\activate
# On Linux/macOS:
# source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
copy .env.example .env    # On Linux/macOS: cp .env.example .env

# Seed the 38-class agronomic disease database
python -m app.db.seed

# Run ASGI server
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Interactive API documentation will be available at:
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`
