# Experiment Tracking & Comparative Benchmarks

## 1. Experiment Tracking Protocol
All training iterations are systematically recorded in `experiments/experiments_log.csv` using the unified tracking utility `experiments/tracker.py`.

### Monitored Attributes
* `experiment_id`: Unique trial identifier (e.g., `EXP_20261002_001`).
* `model_name`: Architecture evaluated (`Baseline_Simple_CNN` vs `EfficientNetB0`).
* `dataset`: Training corpus and class subset.
* `image_size`: Input spatial resolution (default: $224 \times 224$).
* `batch_size`: Mini-batch size (default: 32).
* `learning_rate`: Stage 1 initial learning rate.
* `epochs`: Total completed training epochs.
* `augmentation`: Transformations enabled.
* `accuracy`, `precision`, `recall`, `f1_score`: Unseen test split metrics.
* `training_time_sec`: Wall-clock execution time.
* `notes`: Qualitative observations and hardware configuration.

---

## 2. Benchmark Protocol: Baseline CNN vs. EfficientNetB0
To evaluate model performance rigorously during project reviews, follow this execution protocol:

### Step 1: Train Baseline Simple CNN
```bash
python ml/src/train.py --model_type baseline --stage1_epochs 15 --batch_size 32
```

### Step 2: Train Transfer Learning EfficientNetB0
```bash
python ml/src/train.py --model_type efficientnet --stage1_epochs 15 --stage2_epochs 10 --batch_size 32
```

### Step 3: Run Evaluation & Plot Comparative Curves
```bash
python ml/src/evaluate.py --model_path ml/models/plant_disease_model.keras
```

Comparative results will be recorded in `ml/reports/` with confusion matrices and classification reports.
*(Note: Per engineering guidelines, numerical accuracy values are documented only after actual training runs).*
