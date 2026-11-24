import io
from pathlib import Path
from typing import Dict, List, Set, Tuple, Optional, Any, Union
from PIL import Image, UnidentifiedImageError
import numpy as np
import tensorflow as tf

import sys
# Ensure project root is in sys.path
project_root = Path(__file__).resolve().parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from ml.src.config import default_config, DatasetConfig


def validate_single_image(
    image_path: Path,
    supported_extensions: Optional[Set[str]] = None,
) -> Tuple[bool, Optional[str], Optional[Tuple[int, int]]]:
    """
    Validates a single image file across six criteria:
    1. File exists
    2. File extension is supported
    3. Image can be opened
    4. Image is not corrupted (verify passes)
    5. Dimensions are valid (>0 width & height)
    6. Can be converted to RGB

    Returns:
        (is_valid, error_reason_if_any, (width, height))
    """
    exts = supported_extensions or default_config.SUPPORTED_EXTENSIONS
    exts_lower = {e.lower() for e in exts}

    # 1. Existence check
    if not image_path.exists() or not image_path.is_file():
        return False, "File does not exist or is not a regular file", None

    # 2. Extension check
    ext = image_path.suffix.lower()
    if ext not in exts_lower:
        return False, f"Unsupported file extension '{ext}'", None

    # 3 & 4. Opening and corruption verification
    try:
        with Image.open(image_path) as img:
            img.verify()
    except Exception as e:
        return False, f"Corrupted or invalid image: {str(e)}", None

    # 5 & 6. Dimension validity and RGB conversion
    try:
        with Image.open(image_path) as img:
            w, h = img.size
            if w <= 0 or h <= 0:
                return False, f"Invalid dimensions ({w}x{h})", None
            # Test RGB conversion
            rgb_img = img.convert("RGB")
            # Verify data load
            rgb_img.load()
            return True, None, (w, h)
    except Exception as e:
        return False, f"RGB conversion or data load failure: {str(e)}", None


def validate_image_collection(
    image_paths: List[Path],
    supported_extensions: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    """
    Validates a collection of image paths and generates a structured report.
    Does not delete any files.
    """
    valid_paths: List[str] = []
    corrupted_paths: List[str] = []
    unsupported_paths: List[str] = []
    dimensions: List[Tuple[int, int]] = []
    errors_detail: Dict[str, str] = {}

    for path in image_paths:
        is_valid, reason, size = validate_single_image(path, supported_extensions=supported_extensions)
        if is_valid and size is not None:
            valid_paths.append(str(path))
            dimensions.append(size)
        else:
            if reason and "Unsupported" in reason:
                unsupported_paths.append(str(path))
            else:
                corrupted_paths.append(str(path))
            errors_detail[str(path)] = reason or "Unknown validation error"

    return {
        "valid_image_count": len(valid_paths),
        "invalid_image_count": len(corrupted_paths) + len(unsupported_paths),
        "corrupted_image_paths": corrupted_paths,
        "unsupported_file_paths": unsupported_paths,
        "valid_dimensions_sample": dimensions[:5] if dimensions else [],
        "errors_detail": errors_detail,
    }


def load_image(image_input: Union[str, Path, bytes, Image.Image]) -> Image.Image:
    """
    Loads an image from a file path, raw bytes, or returns the existing PIL Image.
    Raises ValueError or IOError if image cannot be parsed.
    """
    if isinstance(image_input, Image.Image):
        return image_input
    elif isinstance(image_input, (str, Path)):
        p = Path(image_input)
        if not p.exists() or not p.is_file():
            raise FileNotFoundError(f"Image file does not exist: {p}")
        return Image.open(p)
    elif isinstance(image_input, (bytes, bytearray)):
        return Image.open(io.BytesIO(image_input))
    else:
        raise TypeError(f"Unsupported image input type: {type(image_input)}")


def convert_to_rgb(img: Image.Image) -> Image.Image:
    """
    Ensures image is converted to standard 3-channel RGB format.
    Handles Grayscale ('L'), RGBA, CMYK, Palette ('P'), etc.
    """
    if img.mode != "RGB":
        return img.convert("RGB")
    return img


def resize_image(
    img: Image.Image,
    target_size: Optional[Tuple[int, int]] = None,
) -> Image.Image:
    """
    Resizes image to target (height, width).
    Defaults to config.image_dimensions if target_size is not specified.
    """
    size = target_size or default_config.image_dimensions
    # PIL resize expects (width, height)
    pil_size = (size[1], size[0])
    if img.size == pil_size:
        return img
    return img.resize(pil_size, Image.Resampling.BILINEAR)


def image_to_array(img: Image.Image) -> np.ndarray:
    """
    Converts a PIL Image to a float32 NumPy array with shape (height, width, 3).
    Values remain in raw range [0.0, 255.0].
    """
    arr = np.array(img, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[-1] != 3:
        raise ValueError(f"Expected 3-channel image array, got shape {arr.shape}")
    return arr


def normalize_image(
    img_array: np.ndarray,
    model_type: str = "efficientnet",
) -> np.ndarray:
    """
    Applies model-specific pixel normalization:
    - 'baseline': Scales pixel intensities to [0.0, 1.0] via `img_array / 255.0`.
    - 'efficientnet': Uses `tf.keras.applications.efficientnet.preprocess_input`.
      EfficientNet's built-in normalization preserves raw [0, 255] float representations
      or applies standard scaling depending on the TensorFlow version.
    - 'none' / 'raw': Returns array unmodified.
    """
    m_type = model_type.lower()
    if m_type == "baseline":
        return img_array / 255.0
    elif m_type == "efficientnet":
        # tf.keras.applications.efficientnet.preprocess_input expects float in range [0, 255]
        return tf.keras.applications.efficientnet.preprocess_input(img_array.copy())
    elif m_type in ("none", "raw"):
        return img_array
    else:
        raise ValueError(f"Unknown model_type for normalization: '{model_type}'. Choose 'baseline' or 'efficientnet'.")


def preprocess_for_inference(
    image: Union[str, Path, bytes, Image.Image],
    target_size: Optional[Tuple[int, int]] = None,
    model_type: Optional[str] = None,
    config: Optional[DatasetConfig] = None,
) -> np.ndarray:
    """
    Reusable inference preprocessing pipeline:
    1. Validate & load image
    2. Convert to 3-channel RGB
    3. Resize to target dimension (height, width)
    4. Convert to float32 NumPy array
    5. Apply model-specific normalization
    6. Add batch dimension (1, height, width, 3)
    
    Returns:
        Model-ready NumPy array of shape (1, height, width, 3).
    """
    cfg = config or default_config
    m_type = model_type or cfg.DEFAULT_MODEL_TYPE
    t_size = target_size or cfg.image_dimensions

    # 1. Load & validate
    pil_img = load_image(image)

    # 2. RGB conversion
    rgb_img = convert_to_rgb(pil_img)

    # 3. Resize
    resized_img = resize_image(rgb_img, target_size=t_size)

    # 4. Convert to float32 array (H, W, 3)
    arr = image_to_array(resized_img)

    # 5. Normalize
    normalized = normalize_image(arr, model_type=m_type)

    # 6. Add batch dimension -> (1, H, W, 3)
    batch_tensor = np.expand_dims(normalized, axis=0)

    # 7. Validate output shape
    expected_shape = (1, t_size[0], t_size[1], 3)
    if batch_tensor.shape != expected_shape:
        raise ValueError(f"Inference tensor shape mismatch: expected {expected_shape}, got {batch_tensor.shape}")

    return batch_tensor


def validate_preprocessed_tensor(
    tensor: Union[np.ndarray, tf.Tensor],
    expected_shape: Optional[Tuple[int, ...]] = None,
) -> Tuple[bool, Optional[str]]:
    """
    Validates that a preprocessed image or batch tensor satisfies:
    - Valid dimensions (3D single image or 4D batch)
    - 3 color channels
    - Finite float values (no NaN or Inf)
    - Matches expected_shape if provided
    """
    arr = tensor.numpy() if isinstance(tensor, tf.Tensor) else tensor

    if arr.ndim not in (3, 4):
        return False, f"Expected 3D or 4D tensor, got {arr.ndim}D shape {arr.shape}"

    if arr.shape[-1] != 3:
        return False, f"Expected 3 color channels at last dimension, got {arr.shape[-1]}"

    if not np.all(np.isfinite(arr)):
        return False, "Tensor contains NaN or Infinite values"

    if expected_shape is not None and arr.shape != expected_shape:
        return False, f"Shape mismatch: expected {expected_shape}, got {arr.shape}"

    return True, None


# Backwards compatibility helpers
def load_and_preprocess_image(
    image_path: Union[str, Path],
    target_size: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    """Loads, converts to RGB, resizes, and returns a float32 tensor [1, H, W, 3]."""
    size = target_size or default_config.image_dimensions
    return preprocess_for_inference(image_path, target_size=size, model_type="none")


def prepare_for_model(img_array: np.ndarray, model_type: str = "efficientnet") -> np.ndarray:
    """Rescales inputs depending on model requirements."""
    return normalize_image(img_array, model_type=model_type)
