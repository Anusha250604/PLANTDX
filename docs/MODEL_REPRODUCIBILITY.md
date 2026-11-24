# PlantDx — Model Reproducibility and Execution Guide

This document provides complete, deterministic instructions for setting up the development environment, acquiring raw datasets, generating verified train/val/test splits, retraining or fine-tuning models, executing evaluations, running model comparison workflows, and serving real-time inferences without retraining.

---

## 1. System Requirements and Environment Setup

### 1.1 Hardware Specifications

| Component | Minimum Specification | Recommended Specification | Verified Test Environment |
|---|---|---|---|
| **Operating System** | Windows 10+, Ubuntu 20.04+, macOS 12+ | Windows 11 / Ubuntu 22.04 LTS | Windows 11 Pro (x64) |
| **CPU** | 4 cores, x86_64 or ARM64 | 8+ cores (Intel Core i7/AMD Ryzen 7) | Multi-core x86_64 |
| **RAM** | 8 GB | 16 GB - 32 GB | 16 GB DDR4 |
| **Disk Space** | 10 GB free space | 25 GB free space (with datasets) | NVMe SSD |
| **GPU (Optional)** | None (runs on CPU) | NVIDIA GPU (>= 6 GB VRAM, CUDA 12+) | CPU (oneDNN enabled) |

> [!NOTE]
> PlantDx is fully functional on standard CPU hardware. Training benchmarks in this repository were verified on CPU with oneDNN optimizations enabled. Using an NVIDIA GPU with CUDA will significantly accelerate training epochs (from ~25 min/epoch to ~2-3 min/epoch).

### 1.2 Software Prerequisites

- **Python**: Version `3.12` (verified on `Python 3.12.5`).
- **Node.js**: Version `>= 18.0.0` (verified on `Node.js v24.19.0` with `npm 11.17.0` and `Vite v8.3.2`).
- **Git**: For version tracking and repository management.

---

## 2. Environment Installation

### 2.1 Repository Layout Verification

Clone or open the repository workspace:
```bash
cd D:\codes\plant-disease-ai
```

Ensure the following top-level directory layout is present:
```
plant-disease-ai/
├── artifacts/              # Pretrained models, metadata, and evaluation summaries
├── backend/                # FastAPI application and SQLite database
├── data/                   # Dataset root (plantvillage, plantdoc)
├── docs/                   # Engineering documentation and technical reports
├── frontend/               # React 18 + Vite SPA interface
├── ml/                     # ML training, evaluation, Grad-CAM, and comparison modules
└── scripts/                # Development, automation, and verification scripts
```

### 2.2 Python Virtual Environment Setup

Create and activate an isolated Python virtual environment:

#### Windows (PowerShell):
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

#### Linux / macOS (Bash):
```bash
python3 -m venv venv
source venv/bin/activate
```

### 2.3 Installing Dependencies

Install both the machine learning dependencies and backend dependencies into the active virtual environment:

```bash
# 1. Upgrade pip, setuptools, and wheel
python -m pip install --upgrade pip setuptools wheel

# 2. Install ML pipeline requirements
pip install -r ml/requirements.txt

# 3. Install Backend API requirements
pip install -r backend/requirements.txt
```

#### Core Dependency Versions (Verified):
- `tensorflow`: `2.19.0` (minimum `>= 2.15.0`)
- `keras`: `3.0.0+`
- `numpy`: `1.26.4` (minimum `>= 1.26.0`)
- `pandas`: `2.2.2` (minimum `>= 2.2.0`)
- `scikit-learn`: `1.5.1` (minimum `>= 1.4.0`)
- `fastapi`: `0.110.0+`
- `uvicorn`: `0.28.0+`
- `pillow`: `10.4.0` (minimum `>= 10.2.0`)
- `opencv-python-headless`: `4.10.0.84`

### 2.4 Frontend Dependencies Setup

Navigate to `frontend/` and install JavaScript packages:

```bash
cd frontend
npm install
cd ..
```

---

## 3. Dataset Acquisition and Directory Structure

### 3.1 PlantVillage Dataset Acquisition

The controlled PlantVillage dataset consists of 54,305 leaf images across 38 crop-disease categories.

- **Authors**: David P. Hughes and Marcel Salathé (2015/2016).
- **License**: Creative Commons Attribution 4.0 International (CC BY 4.0).
- **Public Repositories**:
  - Mendeley Data: `doi:10.17632/tywbtsjrjv.1`
  - Kaggle: `emmarex/plantdisease` or `abdallahalidev/plantvillage-dataset`
  - Official GitHub: `spMohanty/PlantVillage-Dataset` (use `raw/color` folder excluding non-leaf categories)

Place the extracted class folders into `data/plantvillage/raw/` so that each category forms an immediate subdirectory:

```
data/plantvillage/raw/
├── Apple___Apple_scab/
│   ├── image (1).JPG
│   └── ...
├── Apple___Black_rot/
├── ...
└── Tomato___healthy/
```

> [!WARNING]
> Do NOT include the unsegmented 39th folder often named `color` or background classes. The pipeline strictly validates exactly 38 categories via `ml/src/dataset.py` and `ml/src/compare_models.py`.

### 3.2 PlantDoc Dataset Acquisition (Optional for Benchmark)

The PlantDoc external benchmarking dataset evaluates out-of-distribution real-world generalization.

- **Authors**: Pratik Kayal et al. (IIT Kharagpur, 2019).
- **Repository**: `github.com/pratikkayal/PlantDoc-Dataset`
- **Structure**: Place the raw dataset into `data/plantdoc/raw/` with `train/` and `test/` subfolders:

```
data/plantdoc/raw/
├── train/
│   ├── Apple Scab Leaf/
│   └── ...
└── test/
    ├── Apple Scab Leaf/
    └── ...
```

---

## 4. Deterministic Dataset Splitting

To reproduce the exact experimental splits (38,012 train, 8,146 validation, 8,147 test) and prevent duplicate image leakage:

```bash
python ml/src/create_splits.py --data_dir data/plantvillage/raw --splits_dir data/plantvillage/splits --train_ratio 0.70 --val_ratio 0.15 --test_ratio 0.15 --seed 42
```

### CLI Parameters:
- `--data_dir`: Path to the raw PlantVillage dataset folder (defaults to `data/plantvillage/raw`).
- `--splits_dir`: Target directory for output split subfolders (defaults to `data/plantvillage/splits`).
- `--train_ratio`: Training partition proportion (default `0.70`).
- `--val_ratio`: Validation partition proportion (default `0.15`).
- `--test_ratio`: Test partition proportion (default `0.15`).
- `--seed`: Deterministic pseudo-random seed (default `42`).
- `--no_copy`: (Optional) Dry-run flag that computes and logs statistics without copying image files.

### Leakage Prevention Mechanism:
`ml/src/duplicate_detection.py` computes 128-bit MD5 hashes of all images before partitioning. Images with identical perceptual content (21 duplicate groups / 42 files across 6 classes) are grouped together and assigned atomically to the same partition, preventing cross-split contamination.

---

## 5. Model Training and Fine-Tuning

### 5.1 Training the Baseline CNN

The baseline 3-layer Convolutional Neural Network trains from scratch to establish an architectural floor:

```bash
python ml/src/train.py --model_type baseline --epochs 3 --batch_size 32 --learning_rate 0.001 --patience 2
```

#### Execution Details:
- **Optimizer**: Adam ($\eta = 10^{-3}$, $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-7}$).
- **Loss**: Sparse Categorical Crossentropy.
- **Callbacks**:
  - `ModelCheckpoint`: Saves best weights based on minimum validation loss (`val_loss`) to `artifacts/baseline_cnn.keras`.
  - `EarlyStopping`: Monitors `val_loss` with `patience=2`, restoring best weights.
  - `CSVLogger`: Logs per-epoch metrics to `reports/baseline_cnn_history.csv`.
- **Outputs**:
  - `artifacts/baseline_cnn.keras` (155.37 MB)
  - `artifacts/baseline_cnn_metadata.json`
  - `artifacts/baseline_cnn_metrics.json`
  - `artifacts/baseline_cnn_accuracy.png` and `artifacts/baseline_cnn_loss.png`

### 5.2 Training EfficientNet-B0 (Two-Stage Transfer Learning)

The production model uses a two-stage transfer learning protocol from ImageNet-pretrained weights:

```bash
python ml/src/train.py --model_type efficientnet --stage1_epochs 2 --stage2_epochs 1 --batch_size 32 --learning_rate 0.001 --stage2_lr 1e-5 --patience 2
```

#### Stage 1: Feature Extraction
- **Backbone**: Frozen ImageNet weights (`trainable = False`, 2,706,803 frozen parameters).
- **Head**: GlobalAveragePooling2D $\rightarrow$ Dropout(0.3) $\rightarrow$ Dense(38, activation='softmax') (1,391,446 trainable parameters).
- **Epochs**: 2 epochs with Adam ($\eta = 10^{-3}$).
- **Intermediate Checkpoint**: `artifacts/efficientnet_b0_stage1.keras`.

#### Stage 2: Fine-Tuning
- **Unfreezing**: Unfreezes the top 20 convolutional layers (`top_conv`, block 7, and block 6 sublayers).
- **Head**: Continues training jointly with top backbone features.
- **Epochs**: 1 epoch with Adam ($\eta = 10^{-5}$) to prevent catastrophic forgetting.
- **Outputs**:
  - `artifacts/efficientnet_b0.keras` (28.36 MB, production deployment artifact)
  - `artifacts/efficientnet_b0_metadata.json`
  - `artifacts/efficientnet_b0_metrics.json`
  - `artifacts/efficientnet_b0_accuracy.png` and `artifacts/efficientnet_b0_loss.png`

---

## 6. Model Evaluation and Benchmarking

### 6.1 Evaluating on the Untouched Test Set

Evaluate any saved `.keras` model artifact directly on the 8,147-image test split:

```bash
# Evaluate Production EfficientNet-B0
python ml/src/evaluate.py --model_path artifacts/efficientnet_b0.keras --splits_dir data/plantvillage/splits

# Evaluate Baseline CNN
python ml/src/evaluate.py --model_path artifacts/baseline_cnn.keras --splits_dir data/plantvillage/splits
```

The script produces:
- Top-1 Test Accuracy and Test Loss.
- Per-class precision, recall, and F1-score breakdown.
- Macro and weighted average metrics.
- High-resolution confusion matrices (`artifacts/*_confusion_matrix.png`).
- Classification report JSON and CSV files.

### 6.2 Running Comparative Analysis

Run the automated comparison pipeline to generate side-by-side metric tables and publication-grade comparison plots:

```bash
python ml/src/compare_models.py
```

This updates:
- `artifacts/model_comparison.csv`
- `artifacts/model_comparison_summary.json`
- `artifacts/per_class_model_comparison.csv`
- `artifacts/per_class_performance_summary.json`
- Comparison charts: `model_accuracy_comparison.png`, `model_f1_comparison.png`, `model_parameter_comparison.png`, and `per_class_f1_comparison.png`.

### 6.3 PlantDoc Out-of-Distribution Benchmark

To reproduce the real-world domain generalization evaluation:

```bash
# 1. Analyze raw PlantDoc dataset and generate manifest
python ml/src/analyze_plantdoc.py

# 2. Evaluate EfficientNet-B0 on PlantDoc images
python ml/src/evaluate_plantdoc.py
```

Outputs are saved in `reports/plantdoc/`:
- `plantdoc_metrics.json`: Top-1 (21.49%) and Top-3 (40.92%) accuracy.
- `plantdoc_manifest.csv`: Per-image ground truth and mapped PlantVillage classes.
- `plantdoc_error_analysis.json`: Quantitative error mode distribution.
- `plantdoc_evaluation_report.md`: Complete domain-shift analysis report.

---

## 7. Serving Inference Without Retraining

Retraining is **not** required to run the full application. Pretrained model artifacts are included directly in the repository under `artifacts/`.

### 7.1 Required Inference Artifacts

Ensure the following 3 files exist in `artifacts/`:
1. `artifacts/efficientnet_b0.keras` (28.36 MB) — Serialized model architecture and weights.
2. `artifacts/class_names.json` (1.6 KB) — JSON list mapping 38 class indices to crop-disease strings.
3. `artifacts/efficientnet_b0_metadata.json` (2.5 KB) — Metadata containing input dimensions and layer names.

### 7.2 Launching the FastAPI Backend

Run the backend server from either the project root or the `backend/` directory:

```bash
# From project root
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload

# Or from backend/ directory
cd backend
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

- API Base URL: `http://127.0.0.1:8000`
- Interactive OpenAPI Docs: `http://127.0.0.1:8000/docs`
- Health Endpoint: `http://127.0.0.1:8000/api/v1/health`
- Database Path: Canonical SQLite database resolves to `backend/plant_disease.db`.

### 7.3 Launching the React Frontend

In a separate terminal, start the frontend development server:

```bash
cd frontend
npm run dev
```

- Interface URL: `http://localhost:5173`
- The frontend connects automatically to `http://localhost:8000/api/v1` (configured via `VITE_API_BASE_URL` in `frontend/.env`).

### 7.4 Testing Predictions via cURL / PowerShell

Send an image directly to the prediction endpoint:

```bash
# cURL
curl -X POST "http://127.0.0.1:8000/api/v1/predict" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@data/plantvillage/splits/test/Tomato___Early_blight/sample.JPG"
```

Sample JSON response:
```json
{
  "prediction_id": "pred_20261107_abcdef",
  "predicted_class": "Tomato___Early_blight",
  "crop": "Tomato",
  "disease": "Early blight",
  "confidence": 0.9842,
  "is_healthy": false,
  "top_k": [
    {"class_name": "Tomato___Early_blight", "confidence": 0.9842},
    {"class_name": "Tomato___Target_Spot", "confidence": 0.0115},
    {"class_name": "Potato___Early_blight", "confidence": 0.0031}
  ],
  "gradcam_url": "/outputs/gradcam/pred_20261107_abcdef.png",
  "execution_time_ms": 112.4
}
```

---

## 8. Reproducibility Constraints and Numerical Determinism

### 8.1 Random Seeds and Framework Determinism

PlantDx enforces seed `42` across random generators:
- Python standard library: `random.seed(42)`
- NumPy: `np.random.seed(42)`
- TensorFlow: `tf.random.set_seed(42)`

To enforce maximum CUDA operation determinism on GPU hardware:
```bash
export TF_DETERMINISTIC_OPS=1
export PYTHONHASHSEED=42
```

### 8.2 Floating-Point Hardware Discrepancies

- **CPU vs GPU**: Differences in floating-point summation order across multi-threaded CPU architectures (e.g., AVX2/oneDNN) and GPU warp reductions may result in slight decimal variance ($\pm 0.05\%$) in final loss and metric scores across distinct hardware platforms.
- **Operating System Path Handling**: All dataset paths, artifact locations, and upload directories utilize `pathlib.Path` objects to ensure identical cross-platform behavior on Windows, Linux, and macOS.

### 8.3 Keras Cache Directory Configuration

When running inside sandboxed environments or non-standard user profiles where `~/.keras` has restricted permissions:
```powershell
# Windows PowerShell
$env:KERAS_HOME = "$pwd\.keras_cache"
$env:MPLCONFIGDIR = "$pwd\.matplotlib_cache"
```
```bash
# Linux / macOS Bash
export KERAS_HOME="$(pwd)/.keras_cache"
export MPLCONFIGDIR="$(pwd)/.matplotlib_cache"
```

