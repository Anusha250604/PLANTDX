import json
import pytest
from pathlib import Path
from PIL import Image

from ml.src.config import DatasetConfig
from ml.src.create_splits import (
    validate_split_ratios,
    partition_class_images_with_leakage_prevention,
    create_stratified_splits,
)


@pytest.fixture
def mock_dataset_for_splits(tmp_path):
    """
    Creates a temporary dataset with 2 classes:
    - Class A: 20 images, including 1 duplicate pair (2 identical images)
    - Class B: 20 images
    """
    raw_dir = tmp_path / "raw"
    class_a = raw_dir / "Tomato___Early_blight"
    class_b = raw_dir / "Tomato___healthy"
    class_a.mkdir(parents=True)
    class_b.mkdir(parents=True)

    # Class A images
    for i in range(19):
        img = Image.new("RGB", (64, 64), color=(i * 10, i * 5, 50))
        img.save(class_a / f"img_a_{i}.jpg")

    # Identical copy of img_a_0.jpg (duplicate)
    img_dup = Image.new("RGB", (64, 64), color=(0, 0, 50))
    img_dup.save(class_a / "img_a_dup.jpg")

    # Class B images
    for i in range(20):
        img = Image.new("RGB", (64, 64), color=(30, i * 10, i * 5))
        img.save(class_b / f"img_b_{i}.jpg")

    return {
        "raw_dir": raw_dir,
        "class_a": class_a,
        "class_b": class_b,
        "tmp_path": tmp_path,
    }


def test_split_ratio_validation():
    """Tests that split ratios must be non-negative and sum to 1.0."""
    # Valid ratios
    validate_split_ratios(0.70, 0.15, 0.15)
    validate_split_ratios(0.80, 0.10, 0.10)

    # Negative ratios
    with pytest.raises(ValueError):
        validate_split_ratios(-0.1, 0.6, 0.5)

    # Sum != 1.0
    with pytest.raises(ValueError):
        validate_split_ratios(0.5, 0.2, 0.1)


def test_reproducible_splitting(mock_dataset_for_splits):
    """Verifies that splitting with the same seed generates identical partitions."""
    class_a_dir = mock_dataset_for_splits["class_a"]
    images = sorted(list(class_a_dir.glob("*.jpg")))

    # Run 1 with seed=42
    train1, val1, test1, _ = partition_class_images_with_leakage_prevention(
        images, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, seed=42
    )

    # Run 2 with seed=42
    train2, val2, test2, _ = partition_class_images_with_leakage_prevention(
        images, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, seed=42
    )

    assert [p.name for p in train1] == [p.name for p in train2]
    assert [p.name for p in val1] == [p.name for p in val2]
    assert [p.name for p in test1] == [p.name for p in test2]


def test_different_seed_changes_partitions(mock_dataset_for_splits):
    """Verifies that different seeds yield different allocations."""
    class_a_dir = mock_dataset_for_splits["class_a"]
    images = sorted(list(class_a_dir.glob("*.jpg")))

    train1, _, _, _ = partition_class_images_with_leakage_prevention(images, seed=42)
    train2, _, _, _ = partition_class_images_with_leakage_prevention(images, seed=999)

    assert [p.name for p in train1] != [p.name for p in train2]


def test_data_leakage_prevention(mock_dataset_for_splits):
    """
    Verifies that identical duplicate images (img_a_0.jpg and img_a_dup.jpg)
    are strictly placed in the exact same split.
    """
    class_a_dir = mock_dataset_for_splits["class_a"]
    images = sorted(list(class_a_dir.glob("*.jpg")))

    train, val, test, dup_count = partition_class_images_with_leakage_prevention(
        images, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, seed=42
    )

    assert dup_count == 1

    train_names = {p.name for p in train}
    val_names = {p.name for p in val}
    test_names = {p.name for p in test}

    has_orig_in_train = "img_a_0.jpg" in train_names
    has_dup_in_train = "img_a_dup.jpg" in train_names

    has_orig_in_val = "img_a_0.jpg" in val_names
    has_dup_in_val = "img_a_dup.jpg" in val_names

    has_orig_in_test = "img_a_0.jpg" in test_names
    has_dup_in_test = "img_a_dup.jpg" in test_names

    # Both must be in train, both in val, or both in test
    assert (
        (has_orig_in_train and has_dup_in_train) or
        (has_orig_in_val and has_dup_in_val) or
        (has_orig_in_test and has_dup_in_test)
    )


def test_create_stratified_splits_full(mock_dataset_for_splits, tmp_path):
    """Tests the full end-to-end split creation and statistics generation."""
    raw_dir = mock_dataset_for_splits["raw_dir"]
    splits_dir = tmp_path / "splits"
    reports_dir = tmp_path / "reports"
    artifacts_dir = tmp_path / "artifacts"

    cfg = DatasetConfig(
        PLANTVILLAGE_RAW=raw_dir,
        PLANTVILLAGE_SPLITS=splits_dir,
        REPORTS_DIR=reports_dir,
        ARTIFACTS_DIR=artifacts_dir,
        TRAIN_RATIO=0.70,
        VALIDATION_RATIO=0.15,
        TEST_RATIO=0.15,
        RANDOM_SEED=42,
    )

    result = create_stratified_splits(
        data_dir=raw_dir,
        splits_dir=splits_dir,
        config=cfg,
        copy_files=True,
    )

    assert result is not None
    assert result["total_images"] == 40
    assert result["training_count"] + result["validation_count"] + result["test_count"] == 40
    assert result["random_seed"] == 42
    assert "Tomato___Early_blight" in result["per_class_counts"]
    assert "Tomato___healthy" in result["per_class_counts"]

    # Verify split directory hierarchy
    assert (splits_dir / "train" / "Tomato___Early_blight").exists()
    assert (splits_dir / "train" / "Tomato___healthy").exists()
    assert (splits_dir / "validation" / "Tomato___Early_blight").exists()
    assert (splits_dir / "validation" / "Tomato___healthy").exists()
    assert (splits_dir / "test" / "Tomato___Early_blight").exists()
    assert (splits_dir / "test" / "Tomato___healthy").exists()

    # Verify statistics JSON file was created
    stats_file = reports_dir / cfg.SPLIT_STATISTICS_FILENAME
    assert stats_file.exists()
    with open(stats_file, "r", encoding="utf-8") as f:
        saved_stats = json.load(f)
    assert saved_stats["total_images"] == 40

    # Verify class_names.json was created
    class_names_file = artifacts_dir / cfg.CLASS_NAMES_FILENAME
    assert class_names_file.exists()
    with open(class_names_file, "r", encoding="utf-8") as f:
        class_meta = json.load(f)
    assert class_meta["num_classes"] == 2
    assert class_meta["classes"] == ["Tomato___Early_blight", "Tomato___healthy"]
    assert "dataset_name" in class_meta
    assert "generated_from" in class_meta


def test_missing_dataset_returns_none(tmp_path):
    """Verifies that missing dataset produces no fabricated files and returns None."""
    non_existent = tmp_path / "non_existent_folder"
    splits_dir = tmp_path / "splits"

    cfg = DatasetConfig(
        PLANTVILLAGE_RAW=non_existent,
        PLANTVILLAGE_SPLITS=splits_dir,
        REPORTS_DIR=tmp_path / "reports",
    )

    result = create_stratified_splits(data_dir=non_existent, config=cfg)
    assert result is None
    # No splits should have been created
    assert not splits_dir.exists()
