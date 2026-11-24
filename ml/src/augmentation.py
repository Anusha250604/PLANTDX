from pathlib import Path
from typing import Optional, Tuple
import tensorflow as tf
from tensorflow.keras import layers

import sys
# Ensure project root is in sys.path
project_root = Path(__file__).resolve().parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from ml.src.config import default_config, DatasetConfig


def get_data_augmentation_layers(config: Optional[DatasetConfig] = None) -> tf.keras.Sequential:
    """
    Constructs a moderate, biologically realistic augmentation pipeline for plant pathology images.

    Transformations included:
    - Random horizontal flip: Leaves can be viewed from either lateral orientation.
    - Small random rotation: Simulates natural handheld camera angles while keeping leaf structure centered.
    - Random zoom: Simulates varying camera focal distances.
    - Small random translation: Simulates slight camera shifts without losing necrotic lesions.
    - Subtle random contrast: Accounts for natural ambient sunlight variation.

    Explicitly avoids:
    - Vertical flipping: Leaves naturally hang downwards or grow upwards; vertical inversion is unnatural.
    - Extreme rotations: Avoids rotating lesion patterns out of frame.
    - Extreme color/hue distortion: Color (chlorosis, rust, brown spots, yellow halos) is a primary
      diagnostic marker for pathology. Extreme color jitter would destroy diagnostic meaning.
    """
    cfg = config or default_config

    aug_layers = []

    if cfg.USE_HORIZONTAL_FLIP:
        aug_layers.append(layers.RandomFlip("horizontal", name="aug_horizontal_flip"))

    if cfg.ROTATION_FACTOR > 0:
        aug_layers.append(
            layers.RandomRotation(
                cfg.ROTATION_FACTOR,
                fill_mode="reflect",
                name="aug_rotation",
            )
        )

    if cfg.ZOOM_FACTOR > 0:
        aug_layers.append(
            layers.RandomZoom(
                height_factor=(-cfg.ZOOM_FACTOR, cfg.ZOOM_FACTOR),
                fill_mode="reflect",
                name="aug_zoom",
            )
        )

    if cfg.TRANSLATION_FACTOR > 0:
        aug_layers.append(
            layers.RandomTranslation(
                height_factor=(-cfg.TRANSLATION_FACTOR, cfg.TRANSLATION_FACTOR),
                width_factor=(-cfg.TRANSLATION_FACTOR, cfg.TRANSLATION_FACTOR),
                fill_mode="reflect",
                name="aug_translation",
            )
        )

    if cfg.CONTRAST_FACTOR > 0:
        aug_layers.append(
            layers.RandomContrast(
                cfg.CONTRAST_FACTOR,
                name="aug_contrast",
            )
        )

    return tf.keras.Sequential(aug_layers, name="plant_disease_augmentation")


def build_training_pipeline_layers(
    config: Optional[DatasetConfig] = None,
    model_type: str = "efficientnet",
) -> tf.keras.Sequential:
    """
    Reusable training preprocessing pipeline:
    Training Image -> Resize -> Moderate Augmentation -> Model-specific Preprocessing.
    """
    cfg = config or default_config
    pipeline_layers = [
        layers.Resizing(cfg.IMAGE_HEIGHT, cfg.IMAGE_WIDTH, name="train_resizing"),
        get_data_augmentation_layers(cfg),
    ]

    if model_type.lower() == "baseline":
        pipeline_layers.append(layers.Rescaling(1.0 / 255.0, name="baseline_rescaling"))
    # Note: For EfficientNet, inputs in range [0, 255] are passed to tf.keras.applications.efficientnet.preprocess_input
    # or the model's internal Rescaling layer.

    return tf.keras.Sequential(pipeline_layers, name=f"train_pipeline_{model_type}")


def build_evaluation_pipeline_layers(
    config: Optional[DatasetConfig] = None,
    model_type: str = "efficientnet",
) -> tf.keras.Sequential:
    """
    Reusable validation / test / evaluation preprocessing pipeline:
    Eval Image -> Resize -> Model-specific Preprocessing (STRICTLY NO AUGMENTATION).
    """
    cfg = config or default_config
    pipeline_layers = [
        layers.Resizing(cfg.IMAGE_HEIGHT, cfg.IMAGE_WIDTH, name="eval_resizing"),
    ]

    if model_type.lower() == "baseline":
        pipeline_layers.append(layers.Rescaling(1.0 / 255.0, name="baseline_rescaling"))

    return tf.keras.Sequential(pipeline_layers, name=f"eval_pipeline_{model_type}")


def validate_augmentation_output(
    original_tensor: tf.Tensor,
    augmented_tensor: tf.Tensor,
    expected_batch_size: Optional[int] = None,
    expected_dims: Optional[Tuple[int, int]] = None,
) -> Tuple[bool, Optional[str]]:
    """
    Verifies that augmented tensor meets all criteria:
    - Expected batch and channel dimensions (..., H, W, 3)
    - Output values are valid and finite (no NaN / Inf)
    - Non-empty output
    """
    if augmented_tensor is None:
        return False, "Augmented tensor is None"

    shape = augmented_tensor.shape
    if len(shape) not in (3, 4):
        return False, f"Expected 3D or 4D tensor, got shape {shape}"

    if shape[-1] != 3:
        return False, f"Expected 3 color channels, got {shape[-1]}"

    if expected_batch_size is not None and len(shape) == 4 and shape[0] != expected_batch_size:
        return False, f"Expected batch size {expected_batch_size}, got {shape[0]}"

    if expected_dims is not None:
        h, w = shape[-3], shape[-2]
        if (h, w) != expected_dims:
            return False, f"Expected dimensions {expected_dims}, got {(h, w)}"

    # Check finite values
    has_nan = tf.reduce_any(tf.math.is_nan(augmented_tensor))
    has_inf = tf.reduce_any(tf.math.is_inf(augmented_tensor))

    if bool(has_nan) or bool(has_inf):
        return False, "Augmented tensor contains NaN or Inf values"

    return True, None
