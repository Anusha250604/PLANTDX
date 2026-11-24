import json
import pytest
from pathlib import Path
from PIL import Image
import numpy as np

from ml.src.config import DatasetConfig
from ml.src.eda import (
    analyze_image_dimensions_and_formats,
    analyze_class_imbalance,
    analyze_healthy_vs_diseased,
    compute_pixel_statistics,
    run_complete_eda,
)
from ml.src.visualize_samples import generate_sample_images_grid


@pytest.fixture
def mock_eda_dataset(tmp_path):
    """
    Creates a temporary mock dataset with splits:
    - Tomato___healthy: 10 images (6 train, 2 val, 2 test)
    - Tomato___Early_blight: 20 images (14 train, 3 val, 3 test)
    All images are valid RGB with distinct dimensions.
    """
    data_root = tmp_path / "data" / "plantvillage"
    splits_root = data_root / "splits"
    reports_dir = tmp_path / "reports"
    artifacts_dir = tmp_path / "artifacts"
    artifacts_dir.mkdir(parents=True)

    classes = ["Tomato___Early_blight", "Tomato___healthy"]
    with open(artifacts_dir / "class_names.json", "w", encoding="utf-8") as f:
        json.dump({"classes": classes}, f)

    split_counts = {
        "train": {"Tomato___Early_blight": 14, "Tomato___healthy": 6},
        "validation": {"Tomato___Early_blight": 3, "Tomato___healthy": 2},
        "test": {"Tomato___Early_blight": 3, "Tomato___healthy": 2},
    }

    all_paths = []
    for split_name, c_counts in split_counts.items():
        s_dir = splits_root / split_name
        for c_name, count in c_counts.items():
            c_dir = s_dir / c_name
            c_dir.mkdir(parents=True)
            for i in range(count):
                w = 100 + (i * 2)
                h = 120 + (i * 2)
                img = Image.new("RGB", (w, h), color=(50, 150, 50 + (i * 5)))
                ext = ".png" if i % 2 == 0 else ".jpg"
                p = c_dir / f"leaf_{i}{ext}"
                img.save(p)
                all_paths.append(p)

    cfg = DatasetConfig(
        DATASET_ROOT=tmp_path / "data",
        PLANTVILLAGE_PATH=data_root,
        PLANTVILLAGE_RAW=data_root / "raw",
        PLANTVILLAGE_SPLITS=splits_root,
        ARTIFACTS_DIR=artifacts_dir,
        REPORTS_DIR=reports_dir,
    )

    return {
        "cfg": cfg,
        "splits_root": splits_root,
        "reports_dir": reports_dir,
        "all_paths": all_paths,
        "total_images": 30,
    }


def test_missing_dataset_handling(tmp_path):
    """Verifies that missing dataset produces no fabricated files and exits cleanly."""
    non_existent = tmp_path / "missing_data"
    reports_dir = tmp_path / "reports"
    cfg = DatasetConfig(
        PLANTVILLAGE_RAW=non_existent,
        PLANTVILLAGE_SPLITS=non_existent / "splits",
        REPORTS_DIR=reports_dir,
    )

    result = run_complete_eda(data_dir=non_existent, config=cfg)
    assert result is None
    # No summary file should be written
    assert not (reports_dir / "eda_summary.json").exists()


def test_dataset_summary_calculation(mock_eda_dataset):
    """Verifies basic dataset summary counts."""
    cfg = mock_eda_dataset["cfg"]
    result = run_complete_eda(config=cfg)

    assert result is not None
    summary = result["eda_summary"]
    assert summary["total_images"] == 30
    assert summary["num_classes"] == 2
    assert summary["train_images"] == 20
    assert summary["validation_images"] == 5
    assert summary["test_images"] == 5
    assert summary["min_images_per_class"] == 10
    assert summary["max_images_per_class"] == 20
    assert summary["avg_images_per_class"] == 15.0


def test_class_and_split_distribution_calculation(mock_eda_dataset):
    """Verifies class counts and split partitions match mock data."""
    cfg = mock_eda_dataset["cfg"]
    result = run_complete_eda(config=cfg)
    assert result is not None

    summary = result["eda_summary"]
    assert summary["classes"]["Tomato___Early_blight"] == 20
    assert summary["classes"]["Tomato___healthy"] == 10

    # Verify generated plots
    reports_dir = mock_eda_dataset["reports_dir"]
    assert (reports_dir / "class_distribution.png").exists()
    assert (reports_dir / "split_distribution.png").exists()
    assert (reports_dir / "per_class_split_distribution.png").exists()


def test_image_dimension_analysis(mock_eda_dataset):
    """Verifies image dimension analysis and format detection."""
    paths = mock_eda_dataset["all_paths"]
    dim_stats, formats, quality = analyze_image_dimensions_and_formats(paths)

    assert dim_stats["total_images_inspected"] == len(paths)
    assert dim_stats["min_width"] >= 100
    assert dim_stats["max_width"] <= 150
    assert dim_stats["min_height"] >= 120
    assert dim_stats["max_height"] <= 170
    assert len(dim_stats["most_common_dimensions"]) > 0

    assert ".png" in formats
    assert ".jpg" in formats
    assert formats[".png"] + formats[".jpg"] == len(paths)

    assert quality["corrupted_images_count"] == 0
    assert quality["small_images_count"] == 0


def test_class_imbalance_calculation():
    """Verifies imbalance ratio and Gini calculation for unbalanced vs balanced distributions."""
    unbalanced = {"class_A": 100, "class_B": 10}
    stats = analyze_class_imbalance(unbalanced)

    assert stats["largest_class"]["name"] == "class_A"
    assert stats["largest_class"]["count"] == 100
    assert stats["smallest_class"]["name"] == "class_B"
    assert stats["smallest_class"]["count"] == 10
    assert stats["imbalance_ratio_max_to_min"] == 10.0
    assert stats["gini_coefficient"] > 0
    assert len(stats["recommendations"]) > 0

    balanced = {"class_A": 50, "class_B": 50}
    stats_bal = analyze_class_imbalance(balanced)
    assert stats_bal["imbalance_ratio_max_to_min"] == 1.0


def test_healthy_vs_diseased_analysis():
    """Verifies reliable categorization of healthy vs diseased classes."""
    classes = {
        "Tomato___healthy": 50,
        "Apple___healthy": 50,
        "Tomato___Early_blight": 100,
        "Apple___Black_rot": 100,
    }
    stats, is_reliable = analyze_healthy_vs_diseased(classes)

    assert is_reliable
    assert stats["healthy_classes_count"] == 2
    assert stats["diseased_classes_count"] == 2
    assert stats["healthy_images_total"] == 100
    assert stats["diseased_images_total"] == 200
    assert np.isclose(stats["healthy_percentage"], 33.33, atol=0.1)
    assert np.isclose(stats["diseased_percentage"], 66.67, atol=0.1)


def test_pixel_statistics_calculation(mock_eda_dataset):
    """Verifies pixel statistics sampling."""
    paths = mock_eda_dataset["all_paths"]
    stats = compute_pixel_statistics(paths, sample_size=10, seed=42)

    assert stats["sample_size_evaluated"] == 10
    assert len(stats["rgb_means_0_to_255"]) == 3
    assert len(stats["rgb_stds_0_to_255"]) == 3
    assert stats["min_pixel_value"] >= 0.0
    assert stats["max_pixel_value"] <= 255.0


def test_visualize_samples_on_mock(mock_eda_dataset, tmp_path):
    """Verifies visualize_samples generates sample_images.png from mock data."""
    cfg = mock_eda_dataset["cfg"]
    out_file = tmp_path / "sample_images.png"
    result = generate_sample_images_grid(
        data_dir=mock_eda_dataset["splits_root"] / "train",
        output_path=out_file,
        config=cfg,
    )
    assert result == out_file
    assert out_file.exists()
