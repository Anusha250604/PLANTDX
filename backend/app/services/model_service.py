import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union
import numpy as np
from PIL import Image
import tensorflow as tf

from app.core.config import settings
from app.core.logging_config import logger
from app.utils.image_utils import validate_image_file, preprocess_image_for_model, parse_class_name
from app.services.gradcam_service import GradCAMService


class ModelNotAvailableException(Exception):
    """Raised when an inference request is made but no trained model is loaded."""
    pass


class ModelService:
    _instance: Optional["ModelService"] = None

    def __init__(self):
        self.model: Optional[tf.keras.Model] = None
        self.class_indices: Dict[int, str] = {}
        self.metadata: Dict[str, Any] = {}
        self._is_loaded: bool = False
        self.model_path = settings.get_resolved_path(settings.MODEL_PATH)
        self.class_names_path = settings.get_resolved_path(settings.CLASS_NAMES_PATH)
        self.metadata_path = settings.get_resolved_path(settings.MODEL_METADATA_PATH)

    @classmethod
    def get_instance(cls) -> "ModelService":
        if cls._instance is None:
            cls._instance = cls()
            cls._instance.load_model()
        return cls._instance

    def load_model(self) -> bool:
        """
        Loads the trained EfficientNet-B0 model and class mapping exactly once.
        Validates model output dimension equals 38 classes.
        """
        logger.info(f"Checking for trained model artifact at: {self.model_path}")

        if not self.model_path.exists():
            logger.warning(
                f"Model file not found at {self.model_path}. "
                "Backend will run in development mode. Inference endpoints will report model unavailable."
            )
            self._is_loaded = False
            return False

        try:
            logger.info("Loading Keras EfficientNet-B0 model artifact...")
            self.model = tf.keras.models.load_model(str(self.model_path))

            # Load class mapping
            if self.class_names_path.exists():
                with open(self.class_names_path, "r", encoding="utf-8") as f:
                    raw_classes = json.load(f)
                    if isinstance(raw_classes, dict):
                        classes_list = raw_classes.get("classes", [])
                        if classes_list:
                            self.class_indices = {idx: name for idx, name in enumerate(classes_list)}
                        else:
                            self.class_indices = {int(k): v for k, v in raw_classes.items() if k.isdigit()}
                    elif isinstance(raw_classes, list):
                        self.class_indices = {idx: name for idx, name in enumerate(raw_classes)}
                logger.info(f"Loaded {len(self.class_indices)} class names.")
            else:
                logger.warning(f"Class names file not found at {self.class_names_path}.")
                self.class_indices = {}

            # Validate expected output dimension = 38
            expected_classes = 38
            if self.model.output_shape[-1] != expected_classes:
                logger.error(
                    f"Model output dimension mismatch: expected {expected_classes}, got {self.model.output_shape[-1]}"
                )

            # Load metadata if present
            if self.metadata_path.exists():
                with open(self.metadata_path, "r", encoding="utf-8") as f:
                    self.metadata = json.load(f)

            self._is_loaded = True
            logger.info("EfficientNet-B0 model loaded successfully and ready for inference.")

            # Warm up inference and Grad-CAM computational graphs
            try:
                dummy_input = np.zeros((1, settings.MODEL_INPUT_SIZE, settings.MODEL_INPUT_SIZE, 3), dtype=np.float32)
                _ = self.model(dummy_input, training=False)
                GradCAMService.get_grad_model(self.model, settings.TARGET_CONV_LAYER)
                logger.info("EfficientNet-B0 and Grad-CAM computational graphs pre-warmed successfully.")
            except Exception as warm_err:
                logger.warning(f"Model pre-warm note: {str(warm_err)}")

            return True
        except Exception as e:
            logger.error(f"Error loading trained model artifact: {str(e)}", exc_info=True)
            self.model = None
            self._is_loaded = False
            return False

    def is_loaded(self) -> bool:
        return self._is_loaded and self.model is not None

    def preprocess_image(self, image_input: Union[Path, Image.Image]) -> np.ndarray:
        """Validates and preprocesses image file or PIL Image into EfficientNet input tensor (1, 224, 224, 3)."""
        if isinstance(image_input, Image.Image):
            pil_img = image_input
        else:
            pil_img = validate_image_file(image_input)
        img_array = preprocess_image_for_model(
            pil_img,
            target_size=(settings.MODEL_INPUT_SIZE, settings.MODEL_INPUT_SIZE),
        )
        return img_array

    def predict(
        self,
        img_array: np.ndarray,
        top_k: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Executes real EfficientNet-B0 inference on preprocessed image tensor.
        Returns predicted class, confidence, probabilities, and top-k predictions.
        Raises ModelNotAvailableException if no model is loaded.
        """
        if not self.is_loaded():
            raise ModelNotAvailableException(
                "Model is not available. Please ensure the model artifact exists at "
                f"'{self.model_path}'."
            )

        k_val = top_k if top_k is not None else settings.TOP_K

        # Direct model callable execution avoiding Keras batch iterator overhead
        predictions = self.model(img_array, training=False)
        if isinstance(predictions, tf.Tensor):
            probs = predictions.numpy()[0]
        else:
            probs = np.array(predictions)[0]

        # Top predicted index and confidence
        top_idx = int(np.argmax(probs))
        top_confidence = float(probs[top_idx])

        # Top-k predictions sorted descending
        k = min(k_val, len(probs))
        top_k_indices = np.argsort(probs)[-k:][::-1]

        top_predictions_list = []
        for idx in top_k_indices:
            idx = int(idx)
            raw_name = self.class_indices.get(idx, f"Class_{idx}")
            parsed = parse_class_name(raw_name)
            top_predictions_list.append({
                "class": raw_name,
                "confidence": float(probs[idx]),
                "plant": parsed["plant"],
                "disease": parsed["disease"],
            })

        predicted_raw_name = self.class_indices.get(top_idx, f"Class_{top_idx}")
        parsed_top = parse_class_name(predicted_raw_name)

        is_low_conf = bool(top_confidence < settings.CONFIDENCE_THRESHOLD)
        status_label = parsed_top["status"]
        if is_low_conf:
            status_label = f"Low-confidence ({status_label})"

        return {
            "class_index": top_idx,
            "raw_class": predicted_raw_name,
            "predicted_class": predicted_raw_name,
            "plant": parsed_top["plant"],
            "disease": parsed_top["disease"],
            "status": status_label,
            "confidence": top_confidence,
            "is_low_confidence": is_low_conf,
            "probabilities": [float(p) for p in probs],
            "top_predictions": top_predictions_list,
        }

    def generate_gradcam(
        self,
        original_image_path: Path,
        img_array: np.ndarray,
        class_index: int,
        output_dir: Path,
    ) -> Optional[Path]:
        """
        Generates Grad-CAM heatmap and overlay for the predicted class index.
        Saves under output_dir/gradcam/.
        """
        if not self.is_loaded():
            return None

        try:
            heatmap = GradCAMService.generate_heatmap(
                model=self.model,
                img_array=img_array,
                class_index=class_index,
                target_layer_name=settings.TARGET_CONV_LAYER,
            )
            overlay_path = GradCAMService.create_and_save_overlay(
                original_image_path=original_image_path,
                heatmap=heatmap,
                output_dir=output_dir,
            )
            return overlay_path
        except Exception as e:
            logger.error(f"Grad-CAM generation failed: {str(e)}", exc_info=True)
            return None

    def get_status_info(self) -> Dict[str, Any]:
        """Returns model loading and metadata status for health check."""
        return {
            "status": "healthy" if self.is_loaded() else "degraded",
            "model_loaded": self.is_loaded(),
            "model_name": "EfficientNetB0",
            "num_classes": len(self.class_indices),
            "target_conv_layer": settings.TARGET_CONV_LAYER,
            "confidence_threshold": settings.CONFIDENCE_THRESHOLD,
            "top_k": settings.TOP_K,
            "model_path": str(self.model_path),
            "classes_count": len(self.class_indices),
        }
