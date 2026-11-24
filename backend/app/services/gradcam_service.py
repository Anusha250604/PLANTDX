
from pathlib import Path
from typing import Optional, Tuple, Dict

import cv2
import numpy as np
import tensorflow as tf
from PIL import Image

from app.core.config import settings


class GradCAMService:
    _grad_model_cache: Dict[Tuple[int, str], tf.keras.Model] = {}

    @staticmethod
    def find_target_conv_layer(
        model: tf.keras.Model,
    ) -> Optional[str]:
        """Find a suitable convolutional layer for Grad-CAM."""
        try:
            layer = model.get_layer("top_conv")
            if len(layer.output.shape) == 4:
                return "top_conv"
        except Exception:
            pass

        for layer in reversed(model.layers):
            try:
                if len(layer.output.shape) == 4:
                    return layer.name
            except Exception:
                continue

        return None

    @classmethod
    def clear_cache(cls):
        """Clear cached gradient models."""
        cls._grad_model_cache.clear()

    @classmethod
    def get_grad_model(
        cls,
        model: tf.keras.Model,
        target_layer_name: Optional[str] = None,
    ) -> Tuple[tf.keras.Model, str]:
        """Build a model returning feature maps and predictions."""
        layer_name = (
            target_layer_name
            or settings.TARGET_CONV_LAYER
            or "top_conv"
        )
        cache_key = (id(model), layer_name)

        if cache_key in cls._grad_model_cache:
            return cls._grad_model_cache[cache_key], layer_name

        try:
            target_layer = model.get_layer(layer_name)
        except Exception:
            layer_name = cls.find_target_conv_layer(model)
            if not layer_name:
                raise ValueError(
                    "Could not find a convolutional layer for Grad-CAM."
                )
            target_layer = model.get_layer(layer_name)
            cache_key = (id(model), layer_name)

            if cache_key in cls._grad_model_cache:
                return cls._grad_model_cache[cache_key], layer_name

        model_output = model.output

        # Unwrap a single model output if Keras exposes it as a list.
        while isinstance(model_output, (list, tuple)):
            if len(model_output) != 1:
                raise ValueError(
                    f"Expected one model output, got {len(model_output)}."
                )
            model_output = model_output[0]

        grad_model = tf.keras.Model(
            inputs=model.inputs,
            outputs=[target_layer.output, model_output],
        )

        cls._grad_model_cache[cache_key] = grad_model
        return grad_model, layer_name

    @staticmethod
    def generate_heatmap(
        model: tf.keras.Model,
        img_array: np.ndarray,
        class_index: int,
        target_layer_name: Optional[str] = None,
    ) -> np.ndarray:
        """Generate a normalized 2D Grad-CAM heatmap."""
        grad_model, layer_name = GradCAMService.get_grad_model(
            model, target_layer_name
        )

        tensor_input = tf.convert_to_tensor(
            img_array, dtype=tf.float32
        )

        with tf.GradientTape() as tape:
            outputs = grad_model(tensor_input, training=False)

            if not isinstance(outputs, (list, tuple)) or len(outputs) != 2:
                raise ValueError(
                    "Grad-CAM model must return feature maps and predictions."
                )

            conv_outputs, predictions = outputs

            # Keras may return predictions nested inside multiple lists.
            while isinstance(predictions, (list, tuple)):
                if len(predictions) != 1:
                    raise ValueError(
                        "Expected one prediction tensor, "
                        f"got {len(predictions)} outputs."
                    )
                predictions = predictions[0]

            if (
                not hasattr(predictions, "shape")
                or len(predictions.shape) != 2
            ):
                raise ValueError(
                    "Expected predictions with shape (batch, classes), "
                    f"got {getattr(predictions, 'shape', type(predictions))}."
                )

            num_classes = predictions.shape[-1]
            if (
                class_index < 0
                or (
                    num_classes is not None
                    and class_index >= num_classes
                )
            ):
                raise ValueError(
                    f"class_index {class_index} is out of range."
                )

            class_score = predictions[:, class_index]

        grads = tape.gradient(class_score, conv_outputs)

        if grads is None:
            raise ValueError(
                f"Gradient computation failed for layer {layer_name}."
            )

        # Average gradients across spatial dimensions.
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

        # Generate heatmap for the first image in the batch.
        feature_maps = conv_outputs[0]
        heatmap = tf.reduce_sum(
            feature_maps * pooled_grads, axis=-1
        )

        heatmap = tf.maximum(heatmap, 0.0)
        heatmap = tf.math.divide_no_nan(
            heatmap, tf.reduce_max(heatmap)
        )

        result = heatmap.numpy()

        if result.ndim != 2:
            raise ValueError(
                f"Expected a 2D heatmap, got shape {result.shape}."
            )

        if not np.isfinite(result).all():
            raise ValueError(
                "Grad-CAM heatmap contains non-finite values."
            )

        return np.clip(result, 0.0, 1.0)

    @staticmethod
    def create_and_save_overlay(
        original_image_path: Path,
        heatmap: np.ndarray,
        output_dir: Path,
        alpha: float = 0.45,
    ) -> Path:
        """Overlay the heatmap on the original image and save it."""
        original_image_path = Path(original_image_path)
        output_dir = Path(output_dir)

        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be between 0 and 1.")

        if heatmap.ndim != 2 or heatmap.size == 0:
            raise ValueError(
                "Heatmap must be a non-empty 2D array."
            )

        if not np.isfinite(heatmap).all():
            raise ValueError(
                "Heatmap contains non-finite values."
            )

        if not original_image_path.is_file():
            raise FileNotFoundError(
                f"Original image not found: {original_image_path}"
            )

        gradcam_dir = output_dir / "gradcam"
        gradcam_dir.mkdir(parents=True, exist_ok=True)

        original_bgr = cv2.imread(str(original_image_path))

        if original_bgr is None:
            with Image.open(original_image_path) as image:
                original_rgb = np.array(image.convert("RGB"))
            original_bgr = cv2.cvtColor(
                original_rgb, cv2.COLOR_RGB2BGR
            )

        height, width = original_bgr.shape[:2]

        resized_heatmap = cv2.resize(
            np.clip(heatmap, 0.0, 1.0).astype(np.float32),
            (width, height),
            interpolation=cv2.INTER_LINEAR,
        )

        colored_heatmap = cv2.applyColorMap(
            np.uint8(255 * resized_heatmap),
            cv2.COLORMAP_JET,
        )

        overlay = cv2.addWeighted(
            original_bgr,
            1.0 - alpha,
            colored_heatmap,
            alpha,
            0,
        )

        output_path = (
            gradcam_dir
            / f"gradcam_{original_image_path.stem}.jpg"
        )

        if not cv2.imwrite(str(output_path), overlay):
            raise OSError(
                f"Failed to save Grad-CAM overlay: {output_path}"
            )

        return output_path
