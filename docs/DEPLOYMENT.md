# Deployment Guide

This guide details running the Plant Disease Detection and Explainable Diagnosis system locally (Windows & Linux) and in containerized production environments.

---

## 1. Local Development Setup (Windows & Linux)

### Prerequisites
* Python 3.11+
* Node.js v18+ & npm
* Git

### Step 1: Clone Repository
```bash
git clone https://github.com/Anusha250604/PLANTDX.git
cd PLANTDX
```

### Step 2: Obtain Production Model Weights
Because the trained EfficientNet-B0 weights (~27.05 MB) are excluded from Git to keep the repository clone size under 20 MB, download the model from GitHub Releases before starting the backend or building containers:

```powershell
# Using the automated download utility (replace <release-tag> with actual published release, e.g. v1.0.0):
python scripts/download_model.py --tag <release-tag>

# For private repository access, supply your token:
# Windows PowerShell: $env:GH_TOKEN="your_token"; python scripts/download_model.py --tag <release-tag>
# Linux/macOS:        export GH_TOKEN="your_token"; python scripts/download_model.py --tag <release-tag>
```

> [!NOTE]
> The release tag is illustrative; the release has not yet been created. If the model file is absent, the backend will start in degraded mode, and `/api/v1/health` will report `model_loaded: false`.

### Step 3: Backend Setup
```powershell
# Create Python virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
# source .venv/bin/activate

# Install backend dependencies
cd backend
pip install -r requirements.txt
cp .env.example .env

# Seed the 38-class agronomic disease database
python -m app.db.seed

# Start FastAPI server
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```
API Documentation will be available at `http://localhost:8000/docs`.

### Step 4: Frontend Setup
In a new terminal window:
```powershell
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173` in your browser.

---

## 2. Docker Deployment

### Architecture
Docker Compose manages the multi-tier application stack:
* **Backend**: FastAPI + Uvicorn server (Port 8000)
* **Frontend**: React + Vite production build served via Nginx (Port 80)
* **Persistent Volumes**: Uploads, Grad-CAM outputs, and model artifacts directory.

> [!IMPORTANT]
> **Prerequisite**: Ensure `artifacts/efficientnet_b0.keras` exists locally before building. `Dockerfile.backend` copies this file into the image layer during build; attempting `docker compose up --build` without the model file will result in a Docker build failure (`file not found in build context`).

### Commands
```bash
# Build and start services
docker compose up --build -d

# View service logs
docker compose logs -f

# Inspect healthchecks
docker compose ps

# Stop services
docker compose down
```

Access the web interface at `http://localhost:80`.
