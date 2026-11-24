import io
from pathlib import Path
from typing import Tuple, Dict, Union
from PIL import Image
import numpy as np
import tensorflow as tf
from fastapi import HTTPException, status


# Configure PIL decompression bomb protection limit (25 Megapixels)
Image.MAX_IMAGE_PIXELS = 25_000_000
ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}


def validate_image_file(image_input: Union[Path, str, bytes, io.BytesIO]) -> Image.Image:
    """
    Verifies that the input represents a valid, readable, non-empty image.
    Performs integrity verification, format checking, and RGB conversion.
    Protects against decompression bombs, format spoofing, and corrupted data.
    Returns RGB PIL Image.
    Raises HTTPException 400 if invalid or corrupted.
    """
    detected_format = None
    try:
        if isinstance(image_input, (bytes, bytearray)):
            stream = io.BytesIO(image_input)
            with Image.open(stream) as img:
                detected_format = img.format
                img.verify()
            stream.seek(0)
            img = Image.open(stream)
            img = img.convert("RGB")
        elif isinstance(image_input, io.BytesIO):
            image_input.seek(0)
            with Image.open(image_input) as img:
                detected_format = img.format
                img.verify()
            image_input.seek(0)
            img = Image.open(image_input)
            img = img.convert("RGB")
        else:
            image_path = Path(image_input)
            if not image_path.exists() or not image_path.is_file():
                raise FileNotFoundError(f"Image file does not exist at {image_path}")
            with Image.open(image_path) as img:
                detected_format = img.format
                img.verify()
            # Re-open for actual usage since verify() damages image pointer
            img = Image.open(image_path)
            img = img.convert("RGB")

        if detected_format and detected_format.upper() not in ALLOWED_IMAGE_FORMATS:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unsupported image format '{detected_format}'. Allowed formats: {', '.join(sorted(ALLOWED_IMAGE_FORMATS))}.",
            )

        w, h = img.size
        if w <= 0 or h <= 0:
            raise ValueError(f"Invalid image dimensions: {w}x{h}")
        if w > 10000 or h > 10000:
            raise ValueError(f"Image dimensions {w}x{h} exceed maximum allowable limit (10000x10000)")

        # Ensure image data can be fully decoded into memory
        img.load()
        return img
    except Image.DecompressionBombError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Image exceeds maximum allowable pixel dimensions: {str(e)}",
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"The uploaded file is not a valid or readable image. Error: {str(e)}",
        )


def parse_class_name(raw_class_name: str) -> Dict[str, str]:
    """
    Parses class name formatted as 'Crop___Disease' or 'Crop___healthy'.
    Returns dictionary with plant, disease, and health status.
    """
    parts = raw_class_name.split("___")
    if len(parts) >= 2:
        plant_raw = parts[0].strip()
        disease_raw = parts[1].strip()
    else:
        plant_raw = "Plant"
        disease_raw = raw_class_name

    # Normalize plant name
    plant = plant_raw.replace("_", " ").title()

    # Normalize disease name
    disease = disease_raw.replace("_", " ").title()

    # Determine status
    if "healthy" in disease.lower():
        status_str = "Healthy"
    else:
        status_str = "Diseased"

    return {
        "plant": plant,
        "disease": disease,
        "status": status_str,
    }


def preprocess_image_for_model(
    pil_img: Image.Image,
    target_size: Tuple[int, int] = (224, 224),
) -> np.ndarray:
    """
    Resizes image to target_size (height, width) and normalizes pixels using
    tf.keras.applications.efficientnet.preprocess_input, matching the training
    and evaluation preprocessing pipeline.
    Returns model-ready float32 tensor of shape (1, 224, 224, 3).
    """
    # PIL resize takes (width, height)
    pil_size = (target_size[1], target_size[0])
    resized = pil_img.resize(pil_size, Image.Resampling.BILINEAR)

    arr = np.array(resized, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[-1] != 3:
        raise ValueError(f"Expected 3-channel RGB image, got shape {arr.shape}")

    # Standard EfficientNet preprocessing (preserves [0, 255] float scaling)
    normalized = tf.keras.applications.efficientnet.preprocess_input(arr.copy())

    # Add batch dimension: (1, 224, 224, 3)
    batch_arr = np.expand_dims(normalized, axis=0)
    return batch_arr
