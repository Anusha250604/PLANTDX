"""
Unit Tests for Phase 7: Model Evaluation & Comparison
Plant Disease Detection and Explainable Diagnosis Using Deep Learning

Validates:
1. Dataset & class metadata verification.
2. Official saved model metrics integrity.
3. Structure, columns, and values of model_comparison.csv.
4. Mathematical accuracy of model_comparison_summary.json.
5. Completeness of per_class_model_comparison.csv (38 classes).
6. Content and structure of per_class_performance_summary.json.
7. High-resolution visualizations existence and integrity.
8. Structure, required sections, and objective tone of PHASE_7_MODEL_EVALUATION_REPORT.md.
"""

import json
import re
import pytest
import pandas as pd
from pathlib import Path
from PIL import Image

from ml.src.config import default_config
from ml.src.compare_models import (
    verify_dataset_and_metadata,
    load_official_metrics,
    generate_model_comparison_csv,
    generate_model_comparison_summary,
    generate_per_class_comparison,
)


def test_dataset_and_class_metadata_verification():
    """Verifies that the dataset has exactly 38 classes, no 'color', and correct split counts."""
    info = verify_dataset_and_metadata(config=default_config)
    assert info["num_classes"] == 38
    assert len(info["classes"]) == 38
    assert not any(c.strip().lower() == "color" for c in info["classes"])
    assert info["training_count"] == 38012
    assert info["validation_count"] == 8146
    assert info["test_count"] == 8147


def test_official_model_metrics():
    """Verifies that saved metrics match the official empirical values."""
    baseline_metrics, effnet_metrics = load_official_metrics(config=default_config)

    # Baseline CNN
    assert baseline_metrics["test_accuracy"] == 0.8707
    assert baseline_metrics["macro_precision"] == 0.8569
    assert baseline_metrics["macro_recall"] == 0.8205
    assert baseline_metrics["macro_f1"] == 0.8261
    assert baseline_metrics["weighted_precision"] == 0.8793
    assert baseline_metrics["weighted_recall"] == 0.8707
    assert baseline_metrics["weighted_f1"] == 0.8687
    assert baseline_metrics["total_test_samples"] == 8147
    assert baseline_metrics["num_parameters"] == 12943334
    assert baseline_metrics["training_time_seconds"] == 5024.84

    # EfficientNet-B0
    assert effnet_metrics["test_accuracy"] == 0.9569
    assert effnet_metrics["macro_precision"] == 0.9555
    assert effnet_metrics["macro_recall"] == 0.941
    assert effnet_metrics["macro_f1"] == 0.946
    assert effnet_metrics["weighted_precision"] == 0.9594
    assert effnet_metrics["weighted_recall"] == 0.9569
    assert effnet_metrics["weighted_f1"] == 0.9565
    assert effnet_metrics["total_test_samples"] == 8147
    assert effnet_metrics["num_parameters"] == 4098249
    assert effnet_metrics["training_time_seconds"] == 5946.29


def test_model_comparison_csv():
    """Verifies that artifacts/model_comparison.csv contains all required rows and exact values."""
    csv_path = default_config.ARTIFACTS_DIR / "model_comparison.csv"
    assert csv_path.exists(), "artifacts/model_comparison.csv must exist"

    df = pd.read_csv(csv_path)
    assert list(df.columns) == ["Metric", "Baseline_CNN", "EfficientNet_B0"]

    metric_map = dict(zip(df["Metric"], zip(df["Baseline_CNN"], df["EfficientNet_B0"])))

    required_metrics = [
        "Architecture",
        "Parameters",
        "Training_Time_Seconds",
        "Training_Time_Minutes",
        "Test_Samples",
        "Test_Loss",
        "Test_Accuracy",
        "Macro_Precision",
        "Macro_Recall",
        "Macro_F1",
        "Weighted_Precision",
        "Weighted_Recall",
        "Weighted_F1",
    ]

    for m in required_metrics:
        assert m in metric_map, f"Missing metric: {m}"

    assert metric_map["Parameters"] == ("12943334", "4098249")
    assert metric_map["Test_Samples"] == ("8147", "8147")
    assert float(metric_map["Test_Accuracy"][0]) == 0.8707
    assert float(metric_map["Test_Accuracy"][1]) == 0.9569
    assert float(metric_map["Macro_F1"][0]) == 0.8261
    assert float(metric_map["Macro_F1"][1]) == 0.9460


def test_model_comparison_summary_json():
    """Verifies calculation of factual differences in artifacts/model_comparison_summary.json."""
    json_path = default_config.ARTIFACTS_DIR / "model_comparison_summary.json"
    assert json_path.exists(), "artifacts/model_comparison_summary.json must exist"

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert data["accuracy_difference_percentage_points"] == 8.62
    assert data["macro_f1_difference_percentage_points"] == 11.99
    assert data["weighted_f1_difference_percentage_points"] == 8.78
    assert data["parameter_difference"] == -8845085
    assert data["parameter_reduction_percentage"] == 68.34
    assert data["training_time_difference_seconds"] == 921.45
    assert data["training_time_difference_minutes"] == 15.36

    # Verify no subjective language
    text = json.dumps(data).lower()
    for forbidden in ["best", "winner", "superior", "perfect", "guaranteed", "production-ready"]:
        assert not re.search(r"\b" + forbidden + r"\b", text), f"Found forbidden word: {forbidden}"


def test_per_class_model_comparison_csv():
    """Verifies artifacts/per_class_model_comparison.csv contains all 38 classes and correct headers."""
    csv_path = default_config.ARTIFACTS_DIR / "per_class_model_comparison.csv"
    assert csv_path.exists(), "artifacts/per_class_model_comparison.csv must exist"

    df = pd.read_csv(csv_path)
    expected_cols = [
        "class",
        "baseline_precision",
        "efficientnet_precision",
        "precision_difference",
        "baseline_recall",
        "efficientnet_recall",
        "recall_difference",
        "baseline_f1",
        "efficientnet_f1",
        "f1_difference",
        "support",
    ]
    assert list(df.columns) == expected_cols
    assert len(df) == 38, f"Expected 38 class rows, got {len(df)}"
    assert not df.isnull().any().any(), "CSV contains NaN or null values"


def test_per_class_performance_summary_json():
    """Verifies structure and factual statistical breakdown in per_class_performance_summary.json."""
    json_path = default_config.ARTIFACTS_DIR / "per_class_performance_summary.json"
    assert json_path.exists(), "artifacts/per_class_performance_summary.json must exist"

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert "classes_with_largest_positive_efficientnet_f1_difference" in data
    assert "classes_with_smallest_or_negative_efficientnet_f1_difference" in data
    assert "macro_averages" in data
    assert "weighted_averages" in data
    assert data["statistical_summary"]["total_classes_evaluated"] == 38
    assert data["statistical_summary"]["classes_with_positive_f1_difference"] == 36
    assert data["statistical_summary"]["classes_with_negative_f1_difference"] == 2

    # Top positive class should be Apple___Cedar_apple_rust
    top_class = data["classes_with_largest_positive_efficientnet_f1_difference"][0]
    assert top_class["class"] == "Apple___Cedar_apple_rust"
    assert top_class["f1_difference"] == 0.4016


def test_visualizations_exist_and_valid():
    """Verifies that all 4 comparison PNG visualizations exist and are valid readable images."""
    required_plots = [
        "model_accuracy_comparison.png",
        "model_f1_comparison.png",
        "model_parameter_comparison.png",
        "per_class_f1_comparison.png",
    ]

    for p_name in required_plots:
        p_path = default_config.ARTIFACTS_DIR / p_name
        assert p_path.exists(), f"Plot {p_name} does not exist"
        assert p_path.stat().st_size > 1000, f"Plot {p_name} is too small / corrupt"

        with Image.open(p_path) as img:
            assert img.size[0] > 0
            assert img.size[1] > 0


def test_phase_7_markdown_report():
    """Verifies that PHASE_7_MODEL_EVALUATION_REPORT.md adheres to required structure, wording, and neutrality."""
    report_path = default_config.ARTIFACTS_DIR / "PHASE_7_MODEL_EVALUATION_REPORT.md"
    assert report_path.exists(), "artifacts/PHASE_7_MODEL_EVALUATION_REPORT.md must exist"

    with open(report_path, "r", encoding="utf-8") as f:
        content = f.read()

    # Verify all 15 required sections
    required_sections = [
        "1. Objective",
        "2. Dataset Verification",
        "3. Models Evaluated",
        "4. Evaluation Methodology",
        "5. Overall Comparison Table",
        "6. Accuracy Comparison",
        "7. Precision Comparison",
        "8. Recall Comparison",
        "9. F1-Score Comparison",
        "10. Parameter Comparison",
        "11. Training-Time Comparison",
        "12. Per-Class Analysis",
        "13. Key Factual Observations",
        "14. Limitations",
        "15. Conclusion",
    ]

    for sec in required_sections:
        assert sec.lower() in content.lower(), f"Missing required section: {sec}"

    # Verify mandatory conclusion statement
    mandatory_statement = (
        "The EfficientNet-B0 model achieved 95.69% test accuracy compared with "
        "87.07% for the Baseline CNN on the same 8,147-image test set."
    )
    assert mandatory_statement in content, "Mandatory conclusion wording not found"

    # Verify mention of PlantVillage controlled nature and field evaluation
    assert "PlantVillage is a controlled" in content or "controlled test conditions" in content
    assert "field-image evaluation" in content

    # Verify prediction-level agreement statement in report
    assert "Prediction-level agreement analysis was not performed because prediction outputs were not previously stored." in content

    # Verify no subjective terms
    text = content.lower()
    for forbidden in ["best", "winner", "superior", "perfect", "guaranteed", "production-ready"]:
        assert not re.search(r"\b" + forbidden + r"\b", text), f"Found forbidden word in report: {forbidden}"
