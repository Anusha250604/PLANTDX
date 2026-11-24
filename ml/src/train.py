import os
import sys
import time
import json
import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
    CSVLogger,
)
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

# Ensure project root is in sys.path
project_root = Path(__file__).resolve().parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from ml.src.config import default_config, DatasetConfig, MLConfig
from ml.src.dataset import (
    create_train_dataset,
    create_validation_dataset,
    create_test_dataset,
    load_class_names,
    discover_and_export_classes,
    DatasetDiscoveryError,
)
from ml.src.model import build_baseline_cnn, build_efficientnet_b0, build_efficientnet_model, prepare_for_finetuning
from experiments.tracker import log_experiment


def plot_and_save_curves(
    history: Dict[str, List[float]],
    artifacts_dir: Path,
    reports_dir: Path,
    title: str = "Baseline CNN",
    prefix: str = "baseline_cnn_",
    stage_transition_epoch: Optional[int] = None,
) -> Tuple[Path, Path]:
    """Generates and saves publication-quality training & validation accuracy and loss plots."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    epochs_range = range(1, len(history.get("accuracy", [])) + 1)

    # 1. Accuracy Plot
    plt.figure(figsize=(9, 5.5), dpi=300)
    plt.plot(epochs_range, history.get("accuracy", []), "o-", label="Training Accuracy", color="#2e7d32", lw=2.2, markersize=5)
    if "val_accuracy" in history and history["val_accuracy"]:
        plt.plot(epochs_range, history.get("val_accuracy", []), "s--", label="Validation Accuracy", color="#0288d1", lw=2.2, markersize=5)
    if stage_transition_epoch and stage_transition_epoch < len(epochs_range):
        plt.axvline(x=stage_transition_epoch + 0.5, color="#757575", linestyle="--", lw=1.8, label="Fine-Tuning Start")
    plt.title(f"{title} - Training vs Validation Accuracy", fontsize=14, fontweight="bold", pad=12)
    plt.xlabel("Epoch", fontsize=12, fontweight="semibold")
    plt.ylabel("Accuracy", fontsize=12, fontweight="semibold")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend(frameon=True, fontsize=10, loc="lower right")
    plt.tight_layout()

    acc_art_path = artifacts_dir / f"{prefix}accuracy.png"
    acc_rep_path = reports_dir / f"{prefix}accuracy.png"
    plt.savefig(acc_art_path, dpi=300)
    plt.savefig(acc_rep_path, dpi=300)
    plt.close()

    # 2. Loss Plot
    plt.figure(figsize=(9, 5.5), dpi=300)
    plt.plot(epochs_range, history.get("loss", []), "o-", label="Training Loss", color="#c62828", lw=2.2, markersize=5)
    if "val_loss" in history and history["val_loss"]:
        plt.plot(epochs_range, history.get("val_loss", []), "s--", label="Validation Loss", color="#ef6c00", lw=2.2, markersize=5)
    if stage_transition_epoch and stage_transition_epoch < len(epochs_range):
        plt.axvline(x=stage_transition_epoch + 0.5, color="#757575", linestyle="--", lw=1.8, label="Fine-Tuning Start")
    plt.title(f"{title} - Training vs Validation Loss", fontsize=14, fontweight="bold", pad=12)
    plt.xlabel("Epoch", fontsize=12, fontweight="semibold")
    plt.ylabel("Loss (Sparse Categorical Crossentropy)", fontsize=12, fontweight="semibold")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend(frameon=True, fontsize=10, loc="upper right")
    plt.tight_layout()

    loss_art_path = artifacts_dir / f"{prefix}loss.png"
    loss_rep_path = reports_dir / f"{prefix}loss.png"
    plt.savefig(loss_art_path, dpi=300)
    plt.savefig(loss_rep_path, dpi=300)
    plt.close()

    return acc_art_path, loss_art_path


def plot_and_save_confusion_matrix(
    cm: np.ndarray,
    classes: List[str],
    artifacts_dir: Path,
    reports_dir: Path,
    title: str = "Baseline CNN - Confusion Matrix (Untouched Test Set)",
    prefix: str = "baseline_cnn_",
) -> Path:
    """Renders and saves a clean, legible confusion matrix heatmap."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(18, 15), dpi=300)
    sns.heatmap(
        cm,
        annot=False,  # Dense annotation for 38 classes omitted for visual clarity
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes,
        cbar_kws={"label": "Sample Count"},
    )
    plt.title(title, fontsize=16, fontweight="bold", pad=15)
    plt.xlabel("Predicted Disease Class", fontsize=13, fontweight="semibold", labelpad=10)
    plt.ylabel("Ground Truth Class", fontsize=13, fontweight="semibold", labelpad=10)
    plt.xticks(rotation=90, fontsize=8, ha="center")
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()

    cm_art_path = artifacts_dir / f"{prefix}confusion_matrix.png"
    cm_rep_path = reports_dir / f"{prefix}confusion_matrix.png"
    plt.savefig(cm_art_path, dpi=300)
    plt.savefig(cm_rep_path, dpi=300)
    plt.close()

    return cm_art_path


def train_baseline_cnn(
    config: Optional[DatasetConfig] = None,
    epochs: int = 5,
    batch_size: Optional[int] = None,
    learning_rate: Optional[float] = None,
    patience: int = 3,
    reduce_lr_patience: int = 2,
) -> Tuple[tf.keras.Model, Dict[str, Any]]:
    """
    Executes Phase 5: Baseline CNN Training and Test Set Evaluation.

    Guarantees:
    - Uses existing dataset splits without recreation or modification
    - Dynamically loads actual class names from dataset/artifacts
    - Compiles with Adam and Sparse Categorical Crossentropy
    - Applies augmentation only to training data
    - Employs EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
    - Evaluates on untouched test set and exports all required metrics & plots
    """
    cfg = config or default_config
    cfg.ensure_directories()

    b_size = batch_size if batch_size is not None else cfg.BATCH_SIZE
    lr = learning_rate if learning_rate is not None else cfg.LEARNING_RATE
    splits_dir = cfg.PLANTVILLAGE_SPLITS

    print("=" * 70)
    print("PHASE 5: BASELINE CNN TRAINING & EVALUATION PIPELINE")
    print("=" * 70)

    # 1. Verify split directories exist
    train_dir = splits_dir / "train"
    val_dir = splits_dir / "validation"
    test_dir = splits_dir / "test"

    for s_name, s_dir in [("Train", train_dir), ("Validation", val_dir), ("Test", test_dir)]:
        if not s_dir.exists() or not s_dir.is_dir():
            raise DatasetDiscoveryError(f"Required split directory missing: {s_dir}. Stopping execution.")

    # 2. Dynamic class discovery & artifact verification
    classes = load_class_names(config=cfg)
    if not classes:
        classes = discover_and_export_classes(data_dir=train_dir, output_path=cfg.ARTIFACTS_DIR / cfg.CLASS_NAMES_FILENAME)
    num_classes = len(classes)

    print(f"Classes Discovered : {num_classes} actual classes")
    print(f"First 3 classes    : {classes[:3]}")
    print(f"Last 3 classes     : {classes[-3:]}")
    print(f"Splits Directory   : {splits_dir}")
    print(f"Batch Size         : {b_size}")
    print(f"Initial LR         : {lr}")
    print(f"Max Epochs         : {epochs}")

    # Explicit verification of 38 classes before model creation
    if num_classes != 38:
        raise ValueError(
            f"Pre-training verification failed: expected num_classes == 38, found {num_classes}. "
            "Please verify artifacts/class_names.json before retraining."
        )
    if "color" in classes:
        raise ValueError("Pre-training verification failed: invalid 'color' class found in classes list.")

    # 3. Build tf.data datasets using existing pipelines
    print("\n--- Constructing High-Performance tf.data Datasets ---")
    train_ds = create_train_dataset(
        splits_dir=splits_dir,
        config=cfg,
        model_type="baseline",
        apply_augmentation=True,
    )
    val_ds = create_validation_dataset(
        splits_dir=splits_dir,
        config=cfg,
        model_type="baseline",
    )
    test_ds = create_test_dataset(
        splits_dir=splits_dir,
        config=cfg,
        model_type="baseline",
    )

    # 4. Build Phase 5 Baseline CNN
    print("\n--- Constructing Baseline CNN Architecture ---")
    model = build_baseline_cnn(
        num_classes=num_classes,
        input_shape=cfg.image_shape,
        dropout_rate=cfg.DROPOUT_RATE,
        include_rescaling=False,  # Handled by existing preprocessing pipeline
    )
    model.summary()

    final_layer = model.layers[-1]
    if getattr(final_layer, "units", None) != 38:
        raise ValueError(
            f"Architecture verification failed: final layer units must be 38, got {getattr(final_layer, 'units', None)}"
        )
    print(f"Verified Final Layer Size: Dense({final_layer.units}, activation='softmax')")

    num_parameters = int(model.count_params())
    print(f"Total Model Parameters: {num_parameters:,}")

    # 5. Compile with Adam, Sparse Categorical Crossentropy, Accuracy
    optimizer = tf.keras.optimizers.Adam(learning_rate=lr)
    loss_fn = tf.keras.losses.SparseCategoricalCrossentropy()
    model.compile(
        optimizer=optimizer,
        loss=loss_fn,
        metrics=["accuracy"],
    )

    # 6. Configure Callbacks
    checkpoint_art_path = cfg.ARTIFACTS_DIR / cfg.BASELINE_MODEL_FILENAME
    checkpoint_mod_path = cfg.MODELS_DIR / cfg.BASELINE_MODEL_FILENAME
    csv_log_path = cfg.REPORTS_DIR / "training_log_baseline.csv"

    callbacks = [
        ModelCheckpoint(
            filepath=str(checkpoint_art_path),
            monitor="val_loss",
            save_best_only=True,
            mode="min",
            verbose=1,
        ),
        EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.2,
            patience=reduce_lr_patience,
            min_lr=1e-6,
            verbose=1,
        ),
        CSVLogger(str(csv_log_path)),
    ]

    # 7. Execute Model Training
    print("\n" + "=" * 70)
    print("STARTING BASELINE CNN TRAINING")
    print("=" * 70)
    t_start = time.time()

    fit_history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1,
    )

    training_time_sec = round(time.time() - t_start, 2)
    epochs_completed = len(fit_history.epoch)

    print("\n" + "=" * 70)
    print(f"TRAINING COMPLETED: {epochs_completed} Epochs in {training_time_sec:.2f} seconds ({training_time_sec/60:.2f} min)")
    print("=" * 70)

    # Save model explicitly to both artifacts and models directories
    model.save(str(checkpoint_art_path))
    model.save(str(checkpoint_mod_path))
    print(f"Exported model to: {checkpoint_art_path}")

    # Save training history JSON
    history_dict = {k: [float(val) for val in v] for k, v in fit_history.history.items()}
    history_json_path = cfg.ARTIFACTS_DIR / cfg.BASELINE_HISTORY_FILENAME
    with open(history_json_path, "w", encoding="utf-8") as f:
        json.dump(history_dict, f, indent=4)
    print(f"Exported history to: {history_json_path}")

    # Generate training curves
    acc_plot_path, loss_plot_path = plot_and_save_curves(
        history=history_dict,
        artifacts_dir=cfg.ARTIFACTS_DIR,
        reports_dir=cfg.REPORTS_DIR,
    )
    print(f"Exported accuracy plot to: {acc_plot_path}")
    print(f"Exported loss plot to    : {loss_plot_path}")

    # 8. Evaluate on Untouched Test Set
    print("\n" + "=" * 70)
    print("EVALUATING ON UNTOUCHED TEST SET")
    print("=" * 70)
    test_eval_start = time.time()
    test_loss, test_accuracy = model.evaluate(test_ds, verbose=1)
    test_eval_time = round(time.time() - test_eval_start, 2)

    print(f"Test Loss        : {test_loss:.4f}")
    print(f"Test Accuracy    : {test_accuracy:.4f}")

    # Generate Test Predictions
    print("\nComputing detailed test set predictions...")
    y_pred_probs = model.predict(test_ds, verbose=1)
    y_pred = np.argmax(y_pred_probs, axis=1)

    # Extract true labels deterministically from test_ds
    y_true_list = []
    for _, y_batch in test_ds:
        y_true_list.extend(y_batch.numpy().tolist())
    y_true = np.array(y_true_list)

    if len(y_true) != len(y_pred):
        raise ValueError(f"Length mismatch: {len(y_true)} true labels vs {len(y_pred)} predictions.")

    # Classification Report
    labels_list = list(range(num_classes))
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=labels_list,
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )

    # Save classification report as CSV
    report_df = pd.DataFrame(report_dict).transpose()
    report_csv_art = cfg.ARTIFACTS_DIR / "baseline_cnn_classification_report.csv"
    report_csv_rep = cfg.REPORTS_DIR / "baseline_cnn_classification_report.csv"
    report_df.to_csv(report_csv_art)
    report_df.to_csv(report_csv_rep)

    report_json_art = cfg.ARTIFACTS_DIR / "baseline_cnn_classification_report.json"
    with open(report_json_art, "w", encoding="utf-8") as f:
        json.dump(report_dict, f, indent=4)
    print(f"Exported classification report to: {report_csv_art}")

    # Precision, Recall, F1 macro and weighted
    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels_list, average="macro", zero_division=0
    )
    prec_weighted, rec_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels_list, average="weighted", zero_division=0
    )

    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred, labels=labels_list)
    cm_path = plot_and_save_confusion_matrix(
        cm=cm,
        classes=classes,
        artifacts_dir=cfg.ARTIFACTS_DIR,
        reports_dir=cfg.REPORTS_DIR,
    )
    print(f"Exported confusion matrix to: {cm_path}")

    # Per-class summary dictionary
    per_class_metrics = {}
    for c_name in classes:
        if c_name in report_dict:
            per_class_metrics[c_name] = {
                "precision": round(float(report_dict[c_name]["precision"]), 4),
                "recall": round(float(report_dict[c_name]["recall"]), 4),
                "f1_score": round(float(report_dict[c_name]["f1-score"]), 4),
                "support": int(report_dict[c_name]["support"]),
            }

    # Consolidated Metrics
    metrics_summary = {
        "model_type": "baseline_cnn",
        "num_classes": num_classes,
        "test_loss": round(float(test_loss), 4),
        "test_accuracy": round(float(test_accuracy), 4),
        "macro_precision": round(float(prec_macro), 4),
        "macro_recall": round(float(rec_macro), 4),
        "macro_f1": round(float(f1_macro), 4),
        "weighted_precision": round(float(prec_weighted), 4),
        "weighted_recall": round(float(rec_weighted), 4),
        "weighted_f1": round(float(f1_weighted), 4),
        "total_test_samples": len(y_true),
        "num_parameters": num_parameters,
        "training_time_seconds": training_time_sec,
        "epochs_actually_completed": epochs_completed,
        "per_class_metrics": per_class_metrics,
    }

    metrics_art_path = cfg.ARTIFACTS_DIR / cfg.BASELINE_METRICS_FILENAME
    metrics_rep_path = cfg.REPORTS_DIR / cfg.BASELINE_METRICS_FILENAME
    with open(metrics_art_path, "w", encoding="utf-8") as f:
        json.dump(metrics_summary, f, indent=4)
    with open(metrics_rep_path, "w", encoding="utf-8") as f:
        json.dump(metrics_summary, f, indent=4)
    print(f"Exported metrics summary to: {metrics_art_path}")

    # Metadata
    metadata = {
        "model_name": model.name,
        "model_type": "baseline",
        "architecture": "Simple_CNN_Conv32_Conv64_Conv128_Dense128_Dropout0.3",
        "image_size": cfg.image_dimensions,
        "num_classes": num_classes,
        "classes": classes,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "total_parameters": num_parameters,
        "epochs_completed": epochs_completed,
        "training_time_seconds": training_time_sec,
        "hyperparameters": {
            "batch_size": b_size,
            "learning_rate": lr,
            "loss": "sparse_categorical_crossentropy",
            "optimizer": "Adam",
            "dropout_rate": cfg.DROPOUT_RATE,
            "patience": patience,
        },
        "final_epoch_metrics": {
            "train_loss": round(float(history_dict["loss"][-1]), 4) if history_dict.get("loss") else None,
            "train_accuracy": round(float(history_dict["accuracy"][-1]), 4) if history_dict.get("accuracy") else None,
            "val_loss": round(float(history_dict["val_loss"][-1]), 4) if history_dict.get("val_loss") else None,
            "val_accuracy": round(float(history_dict["val_accuracy"][-1]), 4) if history_dict.get("val_accuracy") else None,
        },
        "test_results": {
            "loss": round(float(test_loss), 4),
            "accuracy": round(float(test_accuracy), 4),
            "macro_f1": round(float(f1_macro), 4),
            "weighted_f1": round(float(f1_weighted), 4),
        },
    }

    meta_art_path = cfg.ARTIFACTS_DIR / cfg.BASELINE_METADATA_FILENAME
    with open(meta_art_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)
    print(f"Exported metadata to: {meta_art_path}")

    # Log to experiments tracker
    log_experiment({
        "experiment_id": f"EXP_BASELINE_CNN_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        "model_name": "Baseline_Simple_CNN",
        "dataset": "PlantVillage_Splits",
        "image_size": cfg.IMAGE_SIZE,
        "batch_size": b_size,
        "learning_rate": lr,
        "epochs": epochs_completed,
        "augmentation": "flip,rotation,zoom,translation,contrast",
        "accuracy": round(float(test_accuracy), 4),
        "precision": round(float(prec_macro), 4),
        "recall": round(float(rec_macro), 4),
        "f1_score": round(float(f1_macro), 4),
        "training_time_sec": training_time_sec,
        "notes": f"Phase 5 Baseline CNN on 39 classes ({epochs_completed} epochs completed)",
    })

    print("\nPhase 5 Baseline CNN Training and Evaluation finished successfully!")
    return model, metrics_summary


def train_efficientnet_b0(
    config: Optional[DatasetConfig] = None,
    stage1_epochs: int = 2,
    stage2_epochs: int = 1,
    batch_size: Optional[int] = None,
    stage1_lr: float = 0.001,
    stage2_lr: float = 1e-5,
    patience: int = 2,
    unfreeze_top_n: int = 20,
) -> Tuple[tf.keras.Model, Dict[str, Any]]:
    """
    Executes Phase 6: EfficientNet-B0 Transfer Learning & Test Set Evaluation.
    
    Stages:
    - Stage 1: Feature extraction with frozen EfficientNetB0 backbone (lr=1e-3)
    - Stage 2: Fine-tuning top N backbone layers with BatchNorm frozen (lr=1e-5)
    - Evaluation: Evaluated on untouched test split (8,147 samples)
    """
    cfg = config or default_config
    cfg.ensure_directories()

    b_size = batch_size if batch_size is not None else cfg.BATCH_SIZE
    splits_dir = cfg.PLANTVILLAGE_SPLITS

    print("=" * 70)
    print("PHASE 6: EFFICIENTNET-B0 TRANSFER LEARNING PIPELINE")
    print("=" * 70)

    # 1. Class & Split Verification
    print("\n--- 1. Class & Dataset Verification ---")
    train_dir = splits_dir / "train"
    val_dir = splits_dir / "validation"
    test_dir = splits_dir / "test"

    for s_name, s_dir in [("Train", train_dir), ("Validation", val_dir), ("Test", test_dir)]:
        if not s_dir.exists() or not s_dir.is_dir():
            raise DatasetDiscoveryError(f"Required split directory missing: {s_dir}. Aborting.")

    classes = load_class_names(config=cfg)
    num_classes = len(classes)

    train_count = sum(len(list(p.glob("*.*"))) for p in train_dir.iterdir() if p.is_dir())
    val_count = sum(len(list(p.glob("*.*"))) for p in val_dir.iterdir() if p.is_dir())
    test_count = sum(len(list(p.glob("*.*"))) for p in test_dir.iterdir() if p.is_dir())

    print(f"Verified Classes Count : {num_classes}")
    print(f"Verified 'color' absent: {'color' not in classes}")
    print(f"Verified Train Count   : {train_count:,} (Expected: 38,012)")
    print(f"Verified Val Count     : {val_count:,} (Expected: 8,146)")
    print(f"Verified Test Count    : {test_count:,} (Expected: 8,147)")

    if num_classes != 38:
        raise ValueError(f"Verification aborted: expected num_classes == 38, got {num_classes}.")
    if "color" in classes:
        raise ValueError("Verification aborted: 'color' is present in class list.")
    if train_count != 38012:
        raise ValueError(f"Verification aborted: expected 38,012 train samples, got {train_count}.")
    if val_count != 8146:
        raise ValueError(f"Verification aborted: expected 8,146 validation samples, got {val_count}.")
    if test_count != 8147:
        raise ValueError(f"Verification aborted: expected 8,147 test samples, got {test_count}.")
    print("All class and split counts verified successfully!")

    # 2. Build Datasets
    print("\n--- 2. Constructing tf.data Datasets (model_type='efficientnet') ---")
    train_ds = create_train_dataset(
        splits_dir=splits_dir,
        config=cfg,
        model_type="efficientnet",
        apply_augmentation=True,
    )
    val_ds = create_validation_dataset(
        splits_dir=splits_dir,
        config=cfg,
        model_type="efficientnet",
    )
    test_ds = create_test_dataset(
        splits_dir=splits_dir,
        config=cfg,
        model_type="efficientnet",
    )

    # 3. Model Architecture Construction & Verification
    print("\n--- 3. Constructing EfficientNetB0 Architecture ---")
    model = build_efficientnet_b0(
        num_classes=num_classes,
        input_shape=cfg.image_shape,
        dropout_rate=cfg.DROPOUT_RATE,
        weights="imagenet",
    )
    model.summary()

    # Verify model specifics
    final_layer = model.layers[-1]
    if getattr(final_layer, "units", None) != 38:
        raise ValueError(f"Model verification failed: final units must be 38, got {getattr(final_layer, 'units', None)}")
    if model.input_shape != (None, 224, 224, 3):
        raise ValueError(f"Model verification failed: input shape must be (None, 224, 224, 3), got {model.input_shape}")
    
    backbone = None
    for l in model.layers:
        if "efficientnet" in l.name.lower():
            backbone = l
            break
    if backbone is None:
        backbone_layers = [l for l in model.layers if "head" not in l.name and "predictions" not in l.name and "avg_pool" not in l.name and "input" not in l.name]
        if not backbone_layers or not any("block" in l.name.lower() or "stem" in l.name.lower() for l in backbone_layers):
            raise ValueError("Model verification failed: EfficientNetB0 backbone not found.")
        backbone_name = "EfficientNetB0 (ImageNet pretrained backbone)"
    else:
        backbone_name = f"{backbone.name} with ImageNet pretrained weights"

    print(f"Verified Final Layer : Dense({final_layer.units}, activation='softmax')")
    print(f"Verified Input Shape : {model.input_shape}")
    print(f"Verified Backbone    : {backbone_name}")
    print(f"Total Parameters     : {int(model.count_params()):,}")

    t_start = time.time()

    # 4. Stage 1 — Feature Extraction (Frozen Backbone)
    print("\n" + "=" * 70)
    print("STAGE 1: FEATURE EXTRACTION (FROZEN BACKBONE, LR=0.001)")
    print("=" * 70)

    if backbone is not None:
        backbone.trainable = False
    else:
        for l in model.layers:
            if "head" not in l.name and "predictions" not in l.name and "avg_pool" not in l.name:
                l.trainable = False
            else:
                l.trainable = True
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=stage1_lr),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )

    stage1_checkpoint_path = cfg.ARTIFACTS_DIR / "efficientnet_b0_stage1.keras"
    csv_log_s1 = cfg.REPORTS_DIR / "training_log_efficientnet_stage1.csv"

    callbacks_s1 = [
        ModelCheckpoint(
            filepath=str(stage1_checkpoint_path),
            monitor="val_loss",
            save_best_only=True,
            mode="min",
            verbose=1,
        ),
        EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.2,
            patience=1,
            min_lr=1e-6,
            verbose=1,
        ),
        CSVLogger(str(csv_log_s1)),
    ]

    history_s1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=stage1_epochs,
        callbacks=callbacks_s1,
        verbose=1,
    )

    # 5. Stage 2 — Fine-Tuning (Unfreeze Top Layers, Freeze BatchNorm)
    print("\n" + "=" * 70)
    print(f"STAGE 2: FINE-TUNING (TOP {unfreeze_top_n} LAYERS, LR={stage2_lr})")
    print("=" * 70)

    # Restore best Stage 1 weights
    if stage1_checkpoint_path.exists():
        try:
            model = tf.keras.models.load_model(str(stage1_checkpoint_path))
            print(f"Loaded best Stage 1 checkpoint from: {stage1_checkpoint_path}")
        except Exception as e:
            print(f"Using in-memory restored weights from Stage 1: {e}")

    model = prepare_for_finetuning(
        model=model,
        unfreeze_top_n=unfreeze_top_n,
        learning_rate=stage2_lr,
    )

    # Verify BatchNorm layers are frozen
    bn_frozen_count = 0
    for l in model.layers:
        if isinstance(l, tf.keras.layers.BatchNormalization):
            assert not l.trainable, f"BatchNorm layer {l.name} must remain frozen during fine-tuning!"
            bn_frozen_count += 1
        elif hasattr(l, "layers"):
            for subl in l.layers:
                if isinstance(subl, tf.keras.layers.BatchNormalization):
                    assert not subl.trainable, f"BatchNorm layer {subl.name} must remain frozen during fine-tuning!"
                    bn_frozen_count += 1
    print(f"Verified {bn_frozen_count} BatchNormalization layers strictly frozen for Stage 2.")

    final_checkpoint_art = cfg.ARTIFACTS_DIR / cfg.EFFICIENTNET_MODEL_FILENAME
    final_checkpoint_mod = cfg.MODELS_DIR / cfg.EFFICIENTNET_MODEL_FILENAME
    csv_log_s2 = cfg.REPORTS_DIR / "training_log_efficientnet_stage2.csv"

    callbacks_s2 = [
        ModelCheckpoint(
            filepath=str(final_checkpoint_art),
            monitor="val_loss",
            save_best_only=True,
            mode="min",
            verbose=1,
        ),
        EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.2,
            patience=1,
            min_lr=1e-7,
            verbose=1,
        ),
        CSVLogger(str(csv_log_s2)),
    ]

    history_s2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=stage2_epochs,
        callbacks=callbacks_s2,
        verbose=1,
    )

    total_training_time = round(time.time() - t_start, 2)
    print("\n" + "=" * 70)
    print(f"TRAINING COMPLETED in {total_training_time:.2f} seconds ({total_training_time/60:.2f} min)")
    print("=" * 70)

    # Explicitly save final best model
    model.save(str(final_checkpoint_art))
    model.save(str(final_checkpoint_mod))
    print(f"Exported model to: {final_checkpoint_art}")

    # Combine History
    s1_acc = [float(x) for x in history_s1.history.get("accuracy", [])]
    s2_acc = [float(x) for x in history_s2.history.get("accuracy", [])]
    s1_loss = [float(x) for x in history_s1.history.get("loss", [])]
    s2_loss = [float(x) for x in history_s2.history.get("loss", [])]
    s1_val_acc = [float(x) for x in history_s1.history.get("val_accuracy", [])]
    s2_val_acc = [float(x) for x in history_s2.history.get("val_accuracy", [])]
    s1_val_loss = [float(x) for x in history_s1.history.get("val_loss", [])]
    s2_val_loss = [float(x) for x in history_s2.history.get("val_loss", [])]
    s1_lr = [float(x) for x in history_s1.history.get("learning_rate", [stage1_lr] * len(s1_acc))]
    s2_lr = [float(x) for x in history_s2.history.get("learning_rate", [stage2_lr] * len(s2_acc))]

    combined_history = {
        "accuracy": s1_acc + s2_acc,
        "loss": s1_loss + s2_loss,
        "val_accuracy": s1_val_acc + s2_val_acc,
        "val_loss": s1_val_loss + s2_val_loss,
        "learning_rate": s1_lr + s2_lr,
    }

    history_json_path = cfg.ARTIFACTS_DIR / cfg.EFFICIENTNET_HISTORY_FILENAME
    history_rep_path = cfg.REPORTS_DIR / cfg.EFFICIENTNET_HISTORY_FILENAME
    with open(history_json_path, "w", encoding="utf-8") as f:
        json.dump(combined_history, f, indent=4)
    with open(history_rep_path, "w", encoding="utf-8") as f:
        json.dump(combined_history, f, indent=4)
    print(f"Exported history to: {history_json_path}")

    # Generate Training Curves
    acc_plot_path, loss_plot_path = plot_and_save_curves(
        history=combined_history,
        artifacts_dir=cfg.ARTIFACTS_DIR,
        reports_dir=cfg.REPORTS_DIR,
        title="EfficientNet-B0",
        prefix="efficientnet_b0_",
        stage_transition_epoch=len(s1_acc),
    )
    print(f"Exported accuracy plot to: {acc_plot_path}")
    print(f"Exported loss plot to    : {loss_plot_path}")

    # 6. Evaluate on Untouched Test Set (8,147 samples)
    print("\n" + "=" * 70)
    print("EVALUATING EFFICIENTNET-B0 ON UNTOUCHED TEST SET")
    print("=" * 70)
    test_eval_start = time.time()
    test_loss, test_accuracy = model.evaluate(test_ds, verbose=1)
    test_eval_time = round(time.time() - test_eval_start, 2)

    print(f"Test Loss        : {test_loss:.4f}")
    print(f"Test Accuracy    : {test_accuracy:.4f}")

    print("\nComputing detailed test set predictions...")
    y_pred_probs = model.predict(test_ds, verbose=1)
    y_pred = np.argmax(y_pred_probs, axis=1)

    y_true_list = []
    for _, y_batch in test_ds:
        y_true_list.extend(y_batch.numpy().tolist())
    y_true = np.array(y_true_list)

    if len(y_true) != 8147:
        raise ValueError(f"Test samples count mismatch: expected 8147, got {len(y_true)}")

    labels_list = list(range(num_classes))
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=labels_list,
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )

    report_df = pd.DataFrame(report_dict).transpose()
    report_csv_art = cfg.ARTIFACTS_DIR / "efficientnet_b0_classification_report.csv"
    report_csv_rep = cfg.REPORTS_DIR / "efficientnet_b0_classification_report.csv"
    report_df.to_csv(report_csv_art)
    report_df.to_csv(report_csv_rep)

    report_json_art = cfg.ARTIFACTS_DIR / "efficientnet_b0_classification_report.json"
    report_json_rep = cfg.REPORTS_DIR / "efficientnet_b0_classification_report.json"
    with open(report_json_art, "w", encoding="utf-8") as f:
        json.dump(report_dict, f, indent=4)
    with open(report_json_rep, "w", encoding="utf-8") as f:
        json.dump(report_dict, f, indent=4)
    print(f"Exported classification report to: {report_csv_art}")

    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels_list, average="macro", zero_division=0
    )
    prec_weighted, rec_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels_list, average="weighted", zero_division=0
    )

    cm = confusion_matrix(y_true, y_pred, labels=labels_list)
    cm_path = plot_and_save_confusion_matrix(
        cm=cm,
        classes=classes,
        artifacts_dir=cfg.ARTIFACTS_DIR,
        reports_dir=cfg.REPORTS_DIR,
        title="EfficientNet-B0 - Confusion Matrix (Untouched Test Set)",
        prefix="efficientnet_b0_",
    )
    print(f"Exported confusion matrix to: {cm_path}")

    per_class_metrics = {}
    for c_name in classes:
        if c_name in report_dict:
            per_class_metrics[c_name] = {
                "precision": round(float(report_dict[c_name]["precision"]), 4),
                "recall": round(float(report_dict[c_name]["recall"]), 4),
                "f1_score": round(float(report_dict[c_name]["f1-score"]), 4),
                "support": int(report_dict[c_name]["support"]),
            }

    metrics_summary = {
        "model_type": "efficientnet_b0",
        "num_classes": num_classes,
        "test_loss": round(float(test_loss), 4),
        "test_accuracy": round(float(test_accuracy), 4),
        "macro_precision": round(float(prec_macro), 4),
        "macro_recall": round(float(rec_macro), 4),
        "macro_f1": round(float(f1_macro), 4),
        "weighted_precision": round(float(prec_weighted), 4),
        "weighted_recall": round(float(rec_weighted), 4),
        "weighted_f1": round(float(f1_weighted), 4),
        "total_test_samples": len(y_true),
        "num_parameters": int(model.count_params()),
        "training_time_seconds": total_training_time,
        "evaluation_time_seconds": test_eval_time,
        "stage1_epochs_completed": len(s1_acc),
        "stage2_epochs_completed": len(s2_acc),
        "epochs_actually_completed": len(combined_history["accuracy"]),
        "per_class_metrics": per_class_metrics,
    }

    metrics_art_path = cfg.ARTIFACTS_DIR / cfg.EFFICIENTNET_METRICS_FILENAME
    metrics_rep_path = cfg.REPORTS_DIR / cfg.EFFICIENTNET_METRICS_FILENAME
    with open(metrics_art_path, "w", encoding="utf-8") as f:
        json.dump(metrics_summary, f, indent=4)
    with open(metrics_rep_path, "w", encoding="utf-8") as f:
        json.dump(metrics_summary, f, indent=4)
    print(f"Exported metrics summary to: {metrics_art_path}")

    metadata = {
        "model_name": model.name,
        "model_type": "efficientnet_b0",
        "architecture": "EfficientNetB0_GAP_Dropout0.3_Dense38",
        "image_size": cfg.image_dimensions,
        "num_classes": num_classes,
        "classes": classes,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "total_parameters": int(model.count_params()),
        "stage1_epochs_completed": len(s1_acc),
        "stage2_epochs_completed": len(s2_acc),
        "total_epochs_completed": len(combined_history["accuracy"]),
        "training_time_seconds": total_training_time,
        "evaluation_time_seconds": test_eval_time,
        "hyperparameters": {
            "batch_size": b_size,
            "stage1_lr": stage1_lr,
            "stage2_lr": stage2_lr,
            "loss": "sparse_categorical_crossentropy",
            "optimizer": "Adam",
            "dropout_rate": cfg.DROPOUT_RATE,
            "unfreeze_top_n": unfreeze_top_n,
            "patience": patience,
        },
        "final_epoch_metrics": {
            "train_loss": round(float(combined_history["loss"][-1]), 4) if combined_history.get("loss") else None,
            "train_accuracy": round(float(combined_history["accuracy"][-1]), 4) if combined_history.get("accuracy") else None,
            "val_loss": round(float(combined_history["val_loss"][-1]), 4) if combined_history.get("val_loss") else None,
            "val_accuracy": round(float(combined_history["val_accuracy"][-1]), 4) if combined_history.get("val_accuracy") else None,
        },
        "test_results": {
            "loss": round(float(test_loss), 4),
            "accuracy": round(float(test_accuracy), 4),
            "macro_f1": round(float(f1_macro), 4),
            "weighted_f1": round(float(f1_weighted), 4),
        },
    }

    meta_art_path = cfg.ARTIFACTS_DIR / cfg.EFFICIENTNET_METADATA_FILENAME
    meta_rep_path = cfg.REPORTS_DIR / cfg.EFFICIENTNET_METADATA_FILENAME
    with open(meta_art_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)
    with open(meta_rep_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)
    print(f"Exported metadata to: {meta_art_path}")

    log_experiment({
        "experiment_id": f"EXP_EFFICIENTNET_B0_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        "model_name": "EfficientNetB0_TransferLearning",
        "dataset": "PlantVillage_Splits",
        "image_size": cfg.IMAGE_SIZE,
        "batch_size": b_size,
        "learning_rate": stage1_lr,
        "epochs": len(combined_history["accuracy"]),
        "augmentation": "flip,rotation,zoom,translation,contrast",
        "accuracy": round(float(test_accuracy), 4),
        "precision": round(float(prec_macro), 4),
        "recall": round(float(rec_macro), 4),
        "f1_score": round(float(f1_macro), 4),
        "training_time_sec": total_training_time,
        "notes": f"Phase 6 EfficientNet-B0 on {num_classes} classes (Stage 1 + Stage 2)",
    })

    print("\nPhase 6 EfficientNet-B0 Training and Evaluation finished successfully!")
    return model, metrics_summary


def run_training(
    data_dir: Optional[Path] = None,
    model_type: str = "baseline",
    config: Optional[DatasetConfig] = None,
    epochs: int = 5,
    stage1_epochs: int = 2,
    stage2_epochs: int = 1,
    batch_size: Optional[int] = None,
    learning_rate: Optional[float] = None,
    stage2_lr: float = 1e-5,
    patience: int = 2,
):
    """Dispatcher function for running training."""
    cfg = config or default_config
    if model_type.lower() == "baseline":
        return train_baseline_cnn(
            config=cfg,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            patience=patience,
        )
    elif model_type.lower() in ("efficientnet", "efficientnet_b0"):
        return train_efficientnet_b0(
            config=cfg,
            stage1_epochs=stage1_epochs,
            stage2_epochs=stage2_epochs,
            batch_size=batch_size,
            stage1_lr=learning_rate or 0.001,
            stage2_lr=stage2_lr,
            patience=patience,
        )
    else:
        raise ValueError(f"Unknown model_type: '{model_type}'. Expected 'baseline' or 'efficientnet'.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plant Disease AI - Training Pipeline")
    parser.add_argument("--model_type", type=str, default="baseline", choices=["baseline", "efficientnet", "efficientnet_b0"])
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs (baseline)")
    parser.add_argument("--stage1_epochs", type=int, default=2, help="Stage 1 epochs (EfficientNet)")
    parser.add_argument("--stage2_epochs", type=int, default=1, help="Stage 2 epochs (EfficientNet)")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--learning_rate", type=float, default=0.001, help="Initial Adam learning rate")
    parser.add_argument("--stage2_lr", type=float, default=1e-5, help="Fine-tuning learning rate (Stage 2)")
    parser.add_argument("--patience", type=int, default=2, help="EarlyStopping patience")

    args = parser.parse_args()

    cfg = default_config
    cfg.BATCH_SIZE = args.batch_size
    cfg.LEARNING_RATE = args.learning_rate

    run_training(
        model_type=args.model_type,
        config=cfg,
        epochs=args.epochs,
        stage1_epochs=args.stage1_epochs,
        stage2_epochs=args.stage2_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        stage2_lr=args.stage2_lr,
        patience=args.patience,
    )
