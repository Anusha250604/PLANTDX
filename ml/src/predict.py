import argparse
import json
from pathlib import Path
import numpy as np
import tensorflow as tf

import sys
from pathlib import Path
from typing import Optional

# Add project root to sys.path
project_root = Path(__file__).resolve().parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from ml.src.config import default_config
from ml.src.preprocessing import load_and_preprocess_image
from ml.src.gradcam import compute_gradcam, overlay_gradcam


def predict_single_image(
    image_path: Path,
    model_path: Path,
    class_names_path: Path,
    output_gradcam_path: Optional[Path] = None,
    top_k: int = 3,
):
    if not model_path.exists():
        print(f"Error: Model not found at '{model_path}'.")
        print("Please train the model first.")
        return

    if not image_path.exists():
        print(f"Error: Image not found at '{image_path}'.")
        return

    # Load class mapping
    class_map = {}
    if class_names_path.exists():
        with open(class_names_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            class_map = {int(k): v for k, v in data.items()}

    # Load model
    print(f"Loading model from {model_path}...")
    model = tf.keras.models.load_model(str(model_path))

    # Preprocess
    img_array = load_and_preprocess_image(image_path, target_size=(224, 224))

    # Inference
    preds = model.predict(img_array, verbose=0)[0]
    top_indices = np.argsort(preds)[-top_k:][::-1]

    print("\n" + "=" * 50)
    print(f"INFERENCE RESULTS: {image_path.name}")
    print("=" * 50)
    for rank, idx in enumerate(top_indices, 1):
        class_name = class_map.get(idx, f"Class_{idx}")
        conf = float(preds[idx]) * 100.0
        print(f"Rank {rank}: {class_name:<35} | Confidence: {conf:6.2f}%")

    top_idx = int(top_indices[0])
    if output_gradcam_path:
        print("\nGenerating Grad-CAM visualization...")
        heatmap, _ = compute_gradcam(model, img_array, class_index=top_idx)
        overlay_gradcam(image_path, heatmap, output_gradcam_path)
        print(f"Saved Grad-CAM overlay to: {output_gradcam_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run inference and Grad-CAM on a single leaf image")
    parser.add_argument("--image", type=str, required=True, help="Path to input plant leaf image")
    parser.add_argument("--model", type=str, default=str(default_config.ARTIFACTS_DIR / default_config.MODEL_FILENAME))
    parser.add_argument("--classes", type=str, default=str(default_config.ARTIFACTS_DIR / default_config.CLASS_NAMES_FILENAME))
    parser.add_argument("--gradcam_out", type=str, default=None, help="Optional output path for Grad-CAM overlay")
    parser.add_argument("--top_k", type=int, default=3)

    args = parser.parse_args()
    predict_single_image(
        image_path=Path(args.image),
        model_path=Path(args.model),
        class_names_path=Path(args.classes),
        output_gradcam_path=Path(args.gradcam_out) if args.gradcam_out else None,
        top_k=args.top_k,
    )
