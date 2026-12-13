"""
Unit Tests for Phase 9: PlantDoc External Evaluation
Plant Disease Detection and Explainable Diagnosis Using Deep Learning

Validates:
1. Filename & folder sanitization logic for Windows filesystem compatibility.
2. Collision handling and disambiguation.
3. Dataset recovery report existence and metrics.
4. Dataset statistics and image integrity verification.
5. Class mapping completeness (28 PlantDoc -> 38 PlantVillage).
6. Manifest generation and column schema.
7. Preprocessing tensor shapes and normalization.
8. Prediction outputs and schema.
9. Metric calculation integrity and PlantVillage comparison.
10. Generated visualization plots and Grad-CAM explainability outputs.
11. Phase 9 final comprehensive evaluation report.
"""

import json
import pytest
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image

from ml.src.config import default_config
from ml.src.recover_plantdoc import (
    sanitize_filename,
    sanitize_folder_name,
)
from ml.src.preprocessing import (
    validate_single_image,
    preprocess_for_inference,
    validate_preprocessed_tensor,
)
from ml.src.analyze_plantdoc import PLANTDOC_TO_PLANTVILLAGE_MAPPING


def test_filename_sanitization_rules():
    """Verifies that invalid Windows filesystem characters and trailing spaces/dots are safely sanitized."""
    # Special Windows-invalid characters: < > : " / \ | ? *
    raw_name = "test:image?query=1*2<3>4|5\"end.jpg"
    sanitized = sanitize_filename(raw_name)
    for forbidden in '<>:"/\\|?*':
        assert forbidden not in sanitized
    assert sanitized.endswith(".jpg")

    # Trailing dots and spaces
    trailing_name = "sample_image. . .jpg"
    clean_trailing = sanitize_filename(trailing_name)
    assert not clean_trailing.startswith(" ")
    assert ".." not in clean_trailing

    # Empty string fallback
    assert sanitize_filename("") == "image.jpg"

    # Folder sanitization
    folder_raw = "Apple Scab Leaf: Version 1.0?"
    clean_folder = sanitize_folder_name(folder_raw)
    assert ":" not in clean_folder
    assert "?" not in clean_folder


def test_collision_disambiguation_logic():
    """Verifies that case collisions or identical names receive deterministic hash suffixes."""
    name1 = "CAR1.jpg"
    name2 = "car1.jpg"
    sha1 = "92c5c3c2ccf1cb35a4500fb678fb4f73b6d82ef8"
    sha2 = "4bdd3c6b1980d02250db5cfb5bd742218ba101ad"

    clean1 = sanitize_filename(name1)
    clean2 = sanitize_filename(name2)

    assigned = {f"train/Apple rust leaf/{clean1.lower()}": "orig1"}
    target2_key = f"train/Apple rust leaf/{clean2.lower()}"

    if target2_key in assigned:
        p_obj = Path(clean2)
        disambiguated = f"{p_obj.stem}_{sha2[:8]}{p_obj.suffix}"
    else:
        disambiguated = clean2

    assert disambiguated == f"car1_{sha2[:8]}.jpg"
    assert disambiguated != clean1


_PLANTDOC_EVAL_SKIP = pytest.mark.skipif(
    not (default_config.PLANTDOC_EVALUATION / "plantdoc_metrics.json").exists(),
    reason="Local PlantDoc evaluation artifacts (data/plantdoc/evaluation) are excluded from Git in CI",
)


@_PLANTDOC_EVAL_SKIP
def test_plantdoc_recovery_report_exists():
    """Verifies that the recovery report exists and reflects the recovered git objects."""
    report_json_path = default_config.PLANTDOC_EVALUATION / "plantdoc_recovery_report.json"
    report_md_path = default_config.PLANTDOC_EVALUATION / "PLANTDOC_RECOVERY_REPORT.md"

    assert report_json_path.exists(), f"Missing recovery report: {report_json_path}"
    assert report_md_path.exists(), f"Missing recovery report markdown: {report_md_path}"

    with open(report_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert data["total_tracked_files"] == 2581
    assert data["recovered_files"] == 2578
    assert data["recovered_image_files"] == 2578
    assert data["skipped_files"] == 3
    assert data["failed_files"] == 0
    assert len(data["errors"]) == 0
    assert data["source_commit"] == "5467f6012d78d1c446145d5f582da6096f852ae8"


@_PLANTDOC_EVAL_SKIP
def test_plantdoc_dataset_statistics_and_report():
    """Verifies calculated PlantDoc dataset statistics."""
    stats_json_path = default_config.PLANTDOC_EVALUATION / "plantdoc_dataset_statistics.json"
    stats_md_path = default_config.PLANTDOC_EVALUATION / "PLANTDOC_DATASET_REPORT.md"

    assert stats_json_path.exists()
    assert stats_md_path.exists()

    with open(stats_json_path, "r", encoding="utf-8") as f:
        stats = json.load(f)

    assert stats["total_image_count"] == 2578
    assert stats["valid_image_count"] == 2578
    assert stats["corrupted_image_count"] == 0
    assert stats["number_of_class_folders"] == 28
    assert stats["train_image_count"] == 2342
    assert stats["test_image_count"] == 236
    assert stats["mapped_sample_count"] == 2578
    assert stats["unmapped_sample_count"] == 0


def test_image_validation_function(tmp_path):
    """Tests single image validation across valid, unsupported, and corrupted cases."""
    # 1. Valid RGB JPEG
    valid_img = Image.new("RGB", (100, 100), color=(50, 150, 50))
    valid_path = tmp_path / "valid_leaf.jpg"
    valid_img.save(valid_path)
    is_val, err, dim = validate_single_image(valid_path)
    assert is_val is True
    assert err is None
    assert dim == (100, 100)

    # 2. Unsupported extension
    txt_path = tmp_path / "notes.txt"
    txt_path.write_text("not an image")
    is_val, err, dim = validate_single_image(txt_path)
    assert is_val is False
    assert "Unsupported" in err

    # 3. Corrupted image file
    corrupt_path = tmp_path / "corrupt.jpg"
    corrupt_path.write_bytes(b"\xFF\xD8\xFF\xE0\x00\x10JFIF\x00\x01broken_bytes_data")
    is_val, err, dim = validate_single_image(corrupt_path)
    assert is_val is False


def test_plantdoc_static_class_mapping_rules():
    """Verifies static 28-class PlantDoc -> 38-class PlantVillage mapping targets cleanly."""
    class_names_path = default_config.ARTIFACTS_DIR / default_config.CLASS_NAMES_FILENAME
    assert class_names_path.exists()

    with open(class_names_path, "r", encoding="utf-8") as f:
        pv_meta = json.load(f)
    pv_classes = pv_meta.get("classes", [])

    assert len(pv_classes) == 38
    assert len(PLANTDOC_TO_PLANTVILLAGE_MAPPING) == 28
    for pd_cls, map_info in PLANTDOC_TO_PLANTVILLAGE_MAPPING.items():
        mapped_pv = map_info["plantvillage_class"]
        assert mapped_pv in pv_classes, f"Static mapping target '{mapped_pv}' for '{pd_cls}' not in 38 classes"
        assert map_info["mapping_status"] in ("manual_verified", "exact", "normalized")
        assert len(map_info["mapping_reason"]) > 0


@_PLANTDOC_EVAL_SKIP
def test_class_mapping_integrity():
    """Verifies that all 28 PlantDoc classes map to valid PlantVillage classes."""
    class_names_path = default_config.ARTIFACTS_DIR / default_config.CLASS_NAMES_FILENAME
    assert class_names_path.exists()

    with open(class_names_path, "r", encoding="utf-8") as f:
        pv_meta = json.load(f)
    pv_classes = pv_meta.get("classes", [])

    assert len(pv_classes) == 38
    assert len(PLANTDOC_TO_PLANTVILLAGE_MAPPING) == 28

    mapping_json_path = default_config.PLANTDOC_EVALUATION / "class_mapping.json"
    assert mapping_json_path.exists()

    with open(mapping_json_path, "r", encoding="utf-8") as f:
        saved_map = json.load(f)

    for pd_cls, map_info in saved_map["mappings"].items():
        mapped_pv = map_info["plantvillage_class"]
        assert mapped_pv in pv_classes, f"Mapped class '{mapped_pv}' not in PlantVillage 38 classes"
        assert map_info["mapping_status"] in ("manual_verified", "exact", "normalized")
        assert len(map_info["mapping_reason"]) > 0


@_PLANTDOC_EVAL_SKIP
def test_plantdoc_manifest_schema():
    """Verifies that plantdoc_manifest.csv contains valid entries and correct columns."""
    manifest_path = default_config.PLANTDOC_EVALUATION / "plantdoc_manifest.csv"
    assert manifest_path.exists()

    df = pd.read_csv(manifest_path)
    assert len(df) == 2578

    expected_cols = {
        "image_path",
        "split",
        "plantdoc_class",
        "normalized_class",
        "is_mapped",
        "plantvillage_class",
        "mapping_status",
        "is_valid_image",
        "file_size_bytes",
        "image_width",
        "image_height",
        "sha256",
    }
    assert expected_cols.issubset(set(df.columns))
    assert (df["is_mapped"] == True).all()
    assert (df["is_valid_image"] == True).all()


def test_preprocessing_tensor_properties(tmp_path):
    """Verifies preprocessing generates (1, 224, 224, 3) float32 tensors with finite values."""
    test_img = Image.new("RGB", (400, 300), color=(100, 200, 50))
    img_path = tmp_path / "sample.jpg"
    test_img.save(img_path)

    tensor = preprocess_for_inference(img_path, model_type="efficientnet")
    assert tensor.shape == (1, 224, 224, 3)
    assert tensor.dtype == np.float32

    is_valid, err = validate_preprocessed_tensor(tensor, expected_shape=(1, 224, 224, 3))
    assert is_valid is True
    assert err is None


@_PLANTDOC_EVAL_SKIP
def test_plantdoc_predictions_file():
    """Verifies structure and values of plantdoc_predictions.csv."""
    pred_path = default_config.PLANTDOC_EVALUATION / "plantdoc_predictions.csv"
    assert pred_path.exists()

    df = pd.read_csv(pred_path)
    assert len(df) == 2578

    required_cols = [
        "image_path",
        "split",
        "true_plantdoc_class",
        "true_plantvillage_class",
        "predicted_plantvillage_class",
        "confidence",
        "is_correct",
        "top_1_class",
        "top_3_correct",
        "top_3_predictions",
        "inference_time_ms",
    ]
    for col in required_cols:
        assert col in df.columns, f"Missing column {col} in predictions CSV"

    assert ((df["confidence"] >= 0.0) & (df["confidence"] <= 1.0)).all()
    assert df["is_correct"].dtype == bool or set(df["is_correct"].unique()).issubset({True, False, 0, 1})


@_PLANTDOC_EVAL_SKIP
def test_plantdoc_metrics_and_classification_report():
    """Verifies calculated PlantDoc metrics and classification report."""
    metrics_path = default_config.PLANTDOC_EVALUATION / "plantdoc_metrics.json"
    report_csv_path = default_config.PLANTDOC_EVALUATION / "plantdoc_classification_report.csv"

    assert metrics_path.exists()
    assert report_csv_path.exists()

    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    assert metrics["evaluated_samples"] == 2578
    assert metrics["mapped_samples"] == 2578
    assert metrics["unmapped_samples"] == 0
    assert 0.0 <= metrics["top_1_accuracy"] <= 1.0
    assert 0.0 <= metrics["top_3_accuracy"] <= 1.0
    assert 0.0 <= metrics["macro_f1"] <= 1.0
    assert 0.0 <= metrics["weighted_f1"] <= 1.0

    # Verify per-class entries (38 classes)
    assert len(metrics["per_class_metrics"]) == 38

    report_df = pd.read_csv(report_csv_path)
    assert len(report_df) == 38
    assert {"class_name", "precision", "recall", "f1_score", "support"}.issubset(set(report_df.columns))


@_PLANTDOC_EVAL_SKIP
def test_plantdoc_visualizations_and_gradcam():
    """Verifies that evaluation plots and Grad-CAM artifacts exist and are non-empty."""
    plots_dir = default_config.PLANTDOC_EVALUATION / "plots"
    gradcam_dir = default_config.PLANTDOC_EVALUATION / "gradcam"

    expected_plots = [
        "plantdoc_confusion_matrix.png",
        "plantdoc_per_class_f1.png",
        "plantvillage_vs_plantdoc_accuracy.png",
        "plantvillage_vs_plantdoc_macro_f1.png",
        "plantdoc_confidence_distribution.png",
    ]
    for plot_name in expected_plots:
        plot_file = plots_dir / plot_name
        assert plot_file.exists(), f"Missing plot: {plot_file}"
        assert plot_file.stat().st_size > 5000, f"Plot {plot_file} is empty or too small"

    gradcam_summary_path = gradcam_dir / "plantdoc_gradcam_summary.json"
    assert gradcam_summary_path.exists()

    with open(gradcam_summary_path, "r", encoding="utf-8") as f:
        gc_data = json.load(f)
    assert len(gc_data) >= 8


@_PLANTDOC_EVAL_SKIP
def test_final_evaluation_report_content():
    """Verifies that PHASE_9_PLANTDOC_EVALUATION_REPORT.md contains all required sections."""
    report_md_path = default_config.PLANTDOC_EVALUATION / "PHASE_9_PLANTDOC_EVALUATION_REPORT.md"
    assert report_md_path.exists()

    content = report_md_path.read_text(encoding="utf-8")

    required_keywords = [
        "Objective",
        "Dataset Role",
        "Dataset Source",
        "Dataset Statistics",
        "Class Mapping Methodology",
        "Preprocessing Pipeline",
        "PlantDoc External Evaluation Results",
        "PlantVillage vs PlantDoc Comparison",
        "Domain Shift",
        "Error Analysis",
        "Grad-CAM",
        "Limitations",
        "Reproducibility",
    ]
    for kw in required_keywords:
        assert kw.lower() in content.lower(), f"Missing required section '{kw}' in final report"
