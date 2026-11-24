import json
import pytest
from pathlib import Path
from PIL import Image

from ml.src.config import DatasetConfig
from ml.src.dataset import DatasetDiscovery, DatasetDiscoveryError
from ml.src.preprocessing import validate_single_image, validate_image_collection
from ml.src.duplicate_detection import detect_duplicates, compute_image_hash


@pytest.fixture
def mock_dataset_environment(tmp_path):
    """
    Creates a temporary mock dataset containing:
    - 2 valid classes with valid images
    - 1 non-image file (.txt)
    - 1 corrupted image file
    - 1 duplicate image pair
    """
    raw_dir = tmp_path / "raw"
    class_a = raw_dir / "Tomato___Early_blight"
    class_b = raw_dir / "Tomato___healthy"
    class_a.mkdir(parents=True)
    class_b.mkdir(parents=True)

    # Valid images in class A
    img1 = Image.new("RGB", (100, 100), color="red")
    img1_path = class_a / "leaf1.jpg"
    img1.save(img1_path)

    # Identical image to img1 (duplicate)
    img1_dup_path = class_a / "leaf1_copy.jpg"
    img1.save(img1_dup_path)

    # Another valid image with .png extension
    img2 = Image.new("RGB", (120, 120), color="green")
    img2.save(class_a / "leaf2.png")

    # Unsupported text file
    txt_file = class_a / "notes.txt"
    txt_file.write_text("not an image", encoding="utf-8")

    # Corrupted image (garbage bytes with .jpg extension)
    corrupt_file = class_a / "corrupted.jpg"
    corrupt_file.write_bytes(b"NOT_A_VALID_JPEG_HEADER_CORRUPT")

    # Valid image with .webp extension in class B
    img3 = Image.new("RGB", (80, 80), color="blue")
    img3.save(class_b / "leaf3.webp")

    # Valid image with .jpeg extension in class B
    img4 = Image.new("RGB", (90, 90), color="yellow")
    img4.save(class_b / "leaf4.jpeg")

    return {
        "root": raw_dir,
        "class_a": class_a,
        "class_b": class_b,
        "corrupt_file": corrupt_file,
        "unsupported_file": txt_file,
        "dup_file": img1_dup_path,
        "primary_file": img1_path,
    }


def test_dataset_path_validation_missing_directory(tmp_path):
    """Verifies that missing dataset path raises exact required error message."""
    non_existent = tmp_path / "does_not_exist"
    discovery = DatasetDiscovery()

    with pytest.raises(DatasetDiscoveryError) as exc_info:
        discovery.locate_dataset(non_existent)
    assert "PlantVillage dataset not found. Please place the dataset in the configured data directory." in str(exc_info.value)


def test_dataset_path_validation_valid_directory(mock_dataset_environment):
    """Verifies that valid dataset path returns correct directory."""
    discovery = DatasetDiscovery()
    resolved = discovery.locate_dataset(mock_dataset_environment["root"])
    assert resolved == mock_dataset_environment["root"]


def test_class_discovery(mock_dataset_environment):
    """Verifies dynamic class discovery and ignoring of hidden folders."""
    raw_dir = mock_dataset_environment["root"]
    # Add a hidden folder that should be ignored
    (raw_dir / ".hidden_class").mkdir()

    discovery = DatasetDiscovery()
    classes = discovery.discover_class_folders(raw_dir)

    assert len(classes) == 2
    assert classes == ["Tomato___Early_blight", "Tomato___healthy"]


def test_supported_image_extensions(mock_dataset_environment):
    """Verifies listing images filters supported formats and flags unsupported files."""
    raw_dir = mock_dataset_environment["root"]
    discovery = DatasetDiscovery()

    class_to_images, unsupported = discovery.list_images_by_class(raw_dir)

    # Class A has 4 files with supported extensions (.jpg, .jpg, .png, .jpg[corrupt])
    # Class B has 2 files with supported extensions (.webp, .jpeg)
    assert len(class_to_images["Tomato___Early_blight"]) == 4
    assert len(class_to_images["Tomato___healthy"]) == 2

    # Unsupported should detect notes.txt
    unsupported_names = [f.name for f in unsupported]
    assert "notes.txt" in unsupported_names


def test_save_class_names_json(mock_dataset_environment, tmp_path):
    """Verifies class_names.json schema: {'classes': [...]}."""
    discovery = DatasetDiscovery()
    classes = ["Tomato___Early_blight", "Tomato___healthy"]
    target_json = tmp_path / "class_names.json"

    saved_path = discovery.save_class_names(classes, output_path=target_json)
    assert saved_path.exists()

    with open(saved_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert "classes" in data
    assert data["classes"] == classes


def test_invalid_image_detection(mock_dataset_environment):
    """Verifies validation detects corrupted files and records valid dimensions."""
    corrupt_path = mock_dataset_environment["corrupt_file"]
    valid_path = mock_dataset_environment["primary_file"]

    # Validate corrupt file
    is_valid, reason, size = validate_single_image(corrupt_path)
    assert not is_valid
    assert reason is not None
    assert "Corrupted" in reason or "invalid" in reason.lower()
    assert size is None

    # Validate valid file
    is_valid, reason, size = validate_single_image(valid_path)
    assert is_valid
    assert reason is None
    assert size == (100, 100)


def test_collection_validation(mock_dataset_environment):
    """Verifies collection validation summarizes counts without deleting files."""
    raw_dir = mock_dataset_environment["root"]
    discovery = DatasetDiscovery()
    class_to_images, _ = discovery.list_images_by_class(raw_dir)

    all_images = []
    for paths in class_to_images.values():
        all_images.extend(paths)

    report = validate_image_collection(all_images)

    assert report["invalid_image_count"] == 1  # The corrupted jpg
    assert report["valid_image_count"] == 5
    assert len(report["corrupted_image_paths"]) == 1

    # Verify corrupt file was NOT deleted
    assert mock_dataset_environment["corrupt_file"].exists()


def test_duplicate_detection(mock_dataset_environment, tmp_path):
    """Verifies image hashes detect duplicates without modifying files."""
    raw_dir = mock_dataset_environment["root"]
    discovery = DatasetDiscovery()
    class_to_images, _ = discovery.list_images_by_class(raw_dir)

    all_images = []
    for paths in class_to_images.values():
        all_images.extend(paths)

    dup_report_file = tmp_path / "duplicate_report.json"
    dup_report = detect_duplicates(all_images, output_report_path=dup_report_file)

    assert dup_report["duplicate_groups_count"] == 1
    assert dup_report["total_duplicate_images"] == 1
    assert dup_report_file.exists()
