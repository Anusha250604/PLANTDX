from typing import Tuple, Optional
import tensorflow as tf
from tensorflow.keras import layers, models
from ml.src.augmentation import get_data_augmentation_layers


def build_baseline_cnn(
    num_classes: int,
    input_shape: Tuple[int, int, int] = (224, 224, 3),
    dropout_rate: float = 0.3,
    include_rescaling: bool = False,
) -> tf.keras.Model:
    """
    Constructs the Phase 5 baseline Convolutional Neural Network (Simple CNN):
    Input (224x224x3) -> Conv2D(32, ReLU) -> MaxPool2D -> Conv2D(64, ReLU) -> MaxPool2D
    -> Conv2D(128, ReLU) -> MaxPool2D -> Flatten -> Dense(128, ReLU) -> Dropout(0.3)
    -> Dense(num_classes, Softmax).
    """
    inputs = layers.Input(shape=input_shape, name="input_image")
    x = inputs

    if include_rescaling:
        x = layers.Rescaling(1.0 / 255.0, name="rescaling")(x)

    # Conv Block 1
    x = layers.Conv2D(32, (3, 3), padding="same", activation="relu", name="conv1")(x)
    x = layers.MaxPooling2D((2, 2), name="pool1")(x)

    # Conv Block 2
    x = layers.Conv2D(64, (3, 3), padding="same", activation="relu", name="conv2")(x)
    x = layers.MaxPooling2D((2, 2), name="pool2")(x)

    # Conv Block 3
    x = layers.Conv2D(128, (3, 3), padding="same", activation="relu", name="conv3")(x)
    x = layers.MaxPooling2D((2, 2), name="pool3")(x)

    # Dense Head
    x = layers.Flatten(name="flatten")(x)
    x = layers.Dense(128, activation="relu", name="dense1")(x)
    x = layers.Dropout(dropout_rate, name="dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="Baseline_Simple_CNN")
    return model


def build_efficientnet_b0(
    num_classes: int,
    input_shape: Tuple[int, int, int] = (224, 224, 3),
    dropout_rate: float = 0.3,
    weights: str = "imagenet",
    use_augmentation: bool = False,
) -> tf.keras.Model:
    """
    Builds EfficientNetB0 transfer learning architecture:
    Input: 224x224x3
        ↓
    EfficientNetB0(include_top=False, weights="imagenet")
        ↓
    GlobalAveragePooling2D
        ↓
    Dropout(0.3)
        ↓
    Dense(num_classes, activation="softmax")
    """
    inputs = layers.Input(shape=input_shape, name="input_image")
    x = inputs
    if use_augmentation:
        x = get_data_augmentation_layers()(x)

    # EfficientNetB0 backbone with pre-trained ImageNet weights (or fallback if offline)
    try:
        backbone = tf.keras.applications.EfficientNetB0(
            include_top=False,
            weights=weights,
            input_tensor=x,
        )
    except Exception:
        backbone = tf.keras.applications.EfficientNetB0(
            include_top=False,
            weights=None,
            input_tensor=x,
        )
    backbone.trainable = False  # Initially frozen for Stage 1

    x = layers.GlobalAveragePooling2D(name="avg_pool")(backbone.output)
    x = layers.Dropout(dropout_rate, name="head_dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="EfficientNetB0")
    return model


build_efficientnet_model = build_efficientnet_b0  # Alias for backward compatibility


def prepare_for_finetuning(
    model: tf.keras.Model,
    unfreeze_top_n: int = 20,
    learning_rate: float = 1e-5,
) -> tf.keras.Model:
    """
    Unfreezes the top N layers of the EfficientNet backbone for Stage 2 fine-tuning.
    Leaves BatchNorm layers frozen to preserve running statistics.
    """
    # Locate the backbone layer
    backbone = None
    for layer in model.layers:
        if "efficientnet" in layer.name.lower():
            backbone = layer
            break

    if backbone is None:
        backbone_layers = [l for l in model.layers if "head" not in l.name and "predictions" not in l.name and "avg_pool" not in l.name]
        for l in backbone_layers[:-unfreeze_top_n]:
            l.trainable = False
        for l in backbone_layers[-unfreeze_top_n:]:
            if isinstance(l, layers.BatchNormalization):
                l.trainable = False
            else:
                l.trainable = True
    else:
        backbone.trainable = True
        # Freeze all layers before the unfreeze point
        for layer in backbone.layers[:-unfreeze_top_n]:
            layer.trainable = False
        # Do not unfreeze BatchNorm layers to prevent unstable gradient updates
        for layer in backbone.layers[-unfreeze_top_n:]:
            if isinstance(layer, layers.BatchNormalization):
                layer.trainable = False
            else:
                layer.trainable = True

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    return model
