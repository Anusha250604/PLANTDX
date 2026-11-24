import pytest
import numpy as np
import tensorflow as tf
from pathlib import Path
from PIL import Image

from ml.src.config import MLConfig
from ml.src.dataset import DatasetLoader
from ml.src.model import build_baseline_cnn, build_efficientnet_model, prepare_for_finetuning
from ml.src.augmentation import get_data_augmentation_layers
from ml.src.preprocessing import load_and_preprocess_image, prepare_for_model
from ml.src.gradcam import find_target_conv_layer


@pytest.fixture
def mock_dataset_dir(tmp_path):
    """Creates a temporary dataset structure with 2 classes and 4 dummy images each."""
    classes = ["Tomato___Early_blight", "Tomato___healthy"]
    for c in classes:
        c_dir = tmp_path / c
        c_dir.mkdir(parents=True)
        for i in range(4):
            img = Image.new("RGB", (64, 64), color=(10 * i, 20 * i, 30 * i))
            img.save(c_dir / f"leaf_{i}.jpg")
    return tmp_path


def test_dataset_discovery_and_split(mock_dataset_dir):
    cfg = MLConfig()
    loader = DatasetLoader(data_dir=mock_dataset_dir, config=cfg)
    classes = loader.discover_classes()

    assert len(classes) == 2
    assert "Tomato___Early_blight" in classes
    assert "Tomato___healthy" in classes

    paths, labels = loader.collect_image_paths_and_labels()
    assert len(paths) == 8
    assert len(labels) == 8

    splits = loader.split_data(paths, labels)
    assert "train" in splits
    assert "val" in splits
    assert "test" in splits


def test_baseline_cnn_architecture():
    model = build_baseline_cnn(num_classes=5, input_shape=(224, 224, 3))
    assert model.name == "Baseline_Simple_CNN"
    assert model.input_shape == (None, 224, 224, 3)
    assert model.output_shape == (None, 5)

    # Test forward pass with dummy tensor
    dummy_input = np.random.randint(0, 255, size=(1, 224, 224, 3)).astype(np.float32)
    output = model(dummy_input)
    assert output.shape == (1, 5)


def test_efficientnet_architecture():
    # Build without weights to avoid network download during testing
    model = build_efficientnet_model(
        num_classes=3,
        input_shape=(224, 224, 3),
        use_augmentation=False,
        weights=None,
    )
    assert model.input_shape == (None, 224, 224, 3)
    assert model.output_shape == (None, 3)

    # Check conv layer discovery for Grad-CAM
    target_layer = find_target_conv_layer(model)
    assert target_layer is not None


def test_data_augmentation():
    aug = get_data_augmentation_layers()
    dummy = tf.random.uniform(shape=(2, 224, 224, 3), minval=0, maxval=255)
    augmented = aug(dummy)
    assert augmented.shape == (2, 224, 224, 3)


def test_image_preprocessing(tmp_path):
    img_path = tmp_path / "sample.jpg"
    img = Image.new("RGB", (300, 400), color=(100, 150, 200))
    img.save(img_path)

    arr = load_and_preprocess_image(img_path, target_size=(224, 224))
    assert arr.shape == (1, 224, 224, 3)
    assert arr.dtype == np.float32

    scaled = prepare_for_model(arr, model_type="baseline")
    assert np.max(scaled) <= 1.0
