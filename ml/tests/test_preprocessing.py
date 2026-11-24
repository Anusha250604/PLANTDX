import json
import numpy as np
import pytest
from pathlib import Path
from PIL import Image
import tensorflow as tf

from ml.src.config import DatasetConfig
from ml.src.preprocessing import (
    load_image,
    convert_to_rgb,
    resize_image,
    image_to_array,
    normalize_image,
    preprocess_for_inference,
    validate_preprocessed_tensor,
)
from ml.src.augmentation import (
    get_data_augmentation_layers,
    build_training_pipeline_layers,
    build_evaluation_pipeline_layers,
    validate_augmentation_output,
)
from ml.src.dataset import (
    create_split_dataset,
    create_train_dataset,
    create_validation_dataset,
    create_test_dataset,
    compute_class_weights_from_split,
)


@pytest.fixture
def sample_pil_image():
    """Returns a test RGB image (100x150)."""
    return Image.new("RGB", (150, 100), color=(120, 80, 40))


@pytest.fixture
def mock_dataset_splits(tmp_path):
    """
    Creates a temporary splits hierarchy with 2 classes:
    train/, validation/, and test/
    """
    splits_root = tmp_path / "splits"
    classes = ["Tomato___Early_blight", "Tomato___healthy"]

    for split_name, img_count in [("train", 6), ("validation", 2), ("test", 2)]:
        split_dir = splits_root / split_name
        for c in classes:
            c_dir = split_dir / c
            c_dir.mkdir(parents=True)
            for i in range(img_count):
                img = Image.new("RGB", (64, 64), color=(i * 20, 100, 50))
                img.save(c_dir / f"leaf_{i}.jpg")

    # Also save class_names.json in artifacts
    artifacts_dir = tmp_path / "artifacts"
    artifacts_dir.mkdir(parents=True)
    with open(artifacts_dir / "class_names.json", "w", encoding="utf-8") as f:
        json.dump({"classes": classes}, f)

    return {
        "splits_root": splits_root,
        "classes": classes,
        "artifacts_dir": artifacts_dir,
    }


# 1. Image loading
def test_image_loading(tmp_path, sample_pil_image):
    file_path = tmp_path / "test_leaf.png"
    sample_pil_image.save(file_path)

    # Load from Path
    img_from_path = load_image(file_path)
    assert isinstance(img_from_path, Image.Image)

    # Load from string
    img_from_str = load_image(str(file_path))
    assert isinstance(img_from_str, Image.Image)

    # Load from raw bytes
    raw_bytes = file_path.read_bytes()
    img_from_bytes = load_image(raw_bytes)
    assert isinstance(img_from_bytes, Image.Image)

    # Pass-through existing PIL image
    assert load_image(sample_pil_image) is sample_pil_image


# 2. RGB conversion
def test_rgb_conversion():
    # Grayscale
    gray_img = Image.new("L", (50, 50), color=128)
    rgb_converted = convert_to_rgb(gray_img)
    assert rgb_converted.mode == "RGB"

    # RGBA
    rgba_img = Image.new("RGBA", (50, 50), color=(255, 0, 0, 128))
    rgb_converted_rgba = convert_to_rgb(rgba_img)
    assert rgb_converted_rgba.mode == "RGB"

    # Palette
    palette_img = Image.new("P", (50, 50))
    assert convert_to_rgb(palette_img).mode == "RGB"


# 3. Resize
def test_image_resize(sample_pil_image):
    target = (224, 224)
    resized = resize_image(sample_pil_image, target_size=target)
    # PIL image size is (width, height)
    assert resized.size == (224, 224)

    custom_target = (128, 256)
    resized_custom = resize_image(sample_pil_image, target_size=custom_target)
    assert resized_custom.size == (256, 128)


# 4. Normalization
def test_normalization():
    raw_array = np.array([[[0.0, 127.5, 255.0]]], dtype=np.float32)

    # Baseline: / 255.0 -> [0.0, 1.0]
    baseline_norm = normalize_image(raw_array, model_type="baseline")
    assert np.isclose(baseline_norm[0, 0, 0], 0.0)
    assert np.isclose(baseline_norm[0, 0, 1], 0.5)
    assert np.isclose(baseline_norm[0, 0, 2], 1.0)
    assert np.max(baseline_norm) <= 1.0

    # EfficientNet: tf preprocess_input
    eff_norm = normalize_image(raw_array, model_type="efficientnet")
    assert isinstance(eff_norm, np.ndarray)
    assert np.all(np.isfinite(eff_norm))

    # Invalid model type raises error
    with pytest.raises(ValueError):
        normalize_image(raw_array, model_type="unsupported_model")


# 5. Invalid image handling
def test_invalid_image_handling(tmp_path):
    # Non-existent file
    with pytest.raises(FileNotFoundError):
        load_image(tmp_path / "ghost.jpg")

    # Unsupported type
    with pytest.raises(TypeError):
        load_image(12345)

    # Corrupt byte payload
    with pytest.raises(Exception):
        load_image(b"CORRUPT_NOT_IMAGE")


# 6. Inference batch shape
def test_inference_preprocessing_batch_shape(tmp_path, sample_pil_image):
    file_path = tmp_path / "sample.jpg"
    sample_pil_image.save(file_path)

    # Default size (224, 224)
    tensor = preprocess_for_inference(file_path, target_size=(224, 224), model_type="baseline")
    assert tensor.shape == (1, 224, 224, 3)
    assert tensor.dtype == np.float32
    assert np.max(tensor) <= 1.0

    # Custom size (160, 160)
    custom_tensor = preprocess_for_inference(file_path, target_size=(160, 160), model_type="efficientnet")
    assert custom_tensor.shape == (1, 160, 160, 3)

    # Validate tensor utility
    is_valid, reason = validate_preprocessed_tensor(tensor, expected_shape=(1, 224, 224, 3))
    assert is_valid
    assert reason is None


# 7. Augmentation output shape and validity
def test_augmentation_output_shape():
    aug_layers = get_data_augmentation_layers()
    dummy_batch = tf.random.uniform(shape=(4, 224, 224, 3), minval=0.0, maxval=255.0, dtype=tf.float32)

    augmented = aug_layers(dummy_batch, training=True)
    assert augmented.shape == (4, 224, 224, 3)

    is_valid, err = validate_augmentation_output(
        dummy_batch,
        augmented,
        expected_batch_size=4,
        expected_dims=(224, 224),
    )
    assert is_valid
    assert err is None


# 8. Train dataset creation
def test_train_dataset_creation(mock_dataset_splits):
    splits_root = mock_dataset_splits["splits_root"]
    cfg = DatasetConfig(
        PLANTVILLAGE_SPLITS=splits_root,
        ARTIFACTS_DIR=mock_dataset_splits["artifacts_dir"],
        BATCH_SIZE=4,
        IMAGE_SIZE=224,
    )

    train_ds = create_train_dataset(
        splits_dir=splits_root,
        config=cfg,
        model_type="baseline",
        apply_augmentation=True,
    )

    for images, labels in train_ds.take(1):
        assert images.shape[1:] == (224, 224, 3)
        assert len(labels.shape) == 1
        assert images.dtype == tf.float32


# 9. Validation dataset creation
def test_validation_dataset_creation(mock_dataset_splits):
    splits_root = mock_dataset_splits["splits_root"]
    cfg = DatasetConfig(
        PLANTVILLAGE_SPLITS=splits_root,
        ARTIFACTS_DIR=mock_dataset_splits["artifacts_dir"],
        BATCH_SIZE=2,
        IMAGE_SIZE=224,
    )

    val_ds = create_validation_dataset(
        splits_dir=splits_root,
        config=cfg,
        model_type="efficientnet",
    )

    for images, labels in val_ds.take(1):
        assert images.shape[1:] == (224, 224, 3)
        assert len(labels.shape) == 1


# 10. Test dataset creation
def test_test_dataset_creation(mock_dataset_splits):
    splits_root = mock_dataset_splits["splits_root"]
    cfg = DatasetConfig(
        PLANTVILLAGE_SPLITS=splits_root,
        ARTIFACTS_DIR=mock_dataset_splits["artifacts_dir"],
        BATCH_SIZE=2,
        IMAGE_SIZE=224,
    )

    test_ds = create_test_dataset(
        splits_dir=splits_root,
        config=cfg,
        model_type="baseline",
    )

    for images, labels in test_ds.take(1):
        assert images.shape[1:] == (224, 224, 3)
        assert len(labels.shape) == 1


# 11. Class weights calculation
def test_class_weights_calculation(mock_dataset_splits):
    splits_root = mock_dataset_splits["splits_root"]
    train_dir = splits_root / "train"
    classes = mock_dataset_splits["classes"]

    weights = compute_class_weights_from_split(train_dir, class_names=classes)
    assert len(weights) == 2
    assert 0 in weights
    assert 1 in weights
    # Since classes are balanced in mock fixture, weights should be 1.0 each
    assert np.isclose(weights[0], 1.0)
    assert np.isclose(weights[1], 1.0)
