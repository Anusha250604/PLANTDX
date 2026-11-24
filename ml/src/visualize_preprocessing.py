import argparse
from pathlib import Path
from typing import Optional
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from PIL import Image

import sys
# Ensure project root is in sys.path
project_root = Path(__file__).resolve().parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from ml.src.config import default_config, DatasetConfig
from ml.src.preprocessing import load_image, convert_to_rgb, resize_image, image_to_array, normalize_image
from ml.src.augmentation import get_data_augmentation_layers


def find_sample_dataset_image(
    data_dir: Optional[Path] = None,
    config: Optional[DatasetConfig] = None,
) -> Optional[Path]:
    """
    Searches for an actual image file in the raw or splits directory.
    Returns None if no dataset image exists.
    """
    cfg = config or default_config
    search_dirs = []
    if data_dir:
        search_dirs.append(Path(data_dir))
    search_dirs.extend([
        cfg.PLANTVILLAGE_SPLITS / "train",
        cfg.PLANTVILLAGE_RAW,
    ])

    for base_dir in search_dirs:
        if base_dir.exists() and base_dir.is_dir():
            for ext in cfg.SUPPORTED_EXTENSIONS:
                for img_file in base_dir.rglob(f"*{ext}"):
                    if img_file.is_file():
                        return img_file

    return None


def generate_preprocessing_visualization(
    image_path: Optional[Path] = None,
    output_path: Optional[Path] = None,
    config: Optional[DatasetConfig] = None,
) -> Optional[Path]:
    """
    Generates a visual comparison between:
    - Original Image
    - Preprocessed Image (resized & normalized)
    - 4 distinct augmented versions of the original image
    
    Strictly uses actual dataset images. If unavailable, reports cleanly without fabricating.
    """
    cfg = config or default_config
    target_img_path = Path(image_path) if image_path else find_sample_dataset_image(config=cfg)

    print("=" * 65)
    print("PHASE 3: PREPROCESSING & AUGMENTATION VISUALIZATION")
    print("=" * 65)

    if not target_img_path or not target_img_path.exists():
        print("[ERROR] PlantVillage dataset not found. Please place the dataset in the configured data directory.")
        print("Cannot generate preprocessing visualization without actual dataset images.")
        return None

    print(f"Source Image       : {target_img_path}")
    dest_path = Path(output_path) if output_path else (cfg.REPORTS_DIR / "preprocessing_examples.png")
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Original Image
    raw_pil = load_image(target_img_path)
    rgb_pil = convert_to_rgb(raw_pil)

    # 2. Preprocessed Image
    resized_pil = resize_image(rgb_pil, target_size=cfg.image_dimensions)
    arr = image_to_array(resized_pil)
    preprocessed_arr = arr / 255.0  # Normalized to [0, 1] for visualization display

    # 3. Generate 4 Augmented Variations
    aug_layer = get_data_augmentation_layers(config=cfg)
    input_tensor = tf.expand_dims(tf.constant(arr, dtype=tf.float32), axis=0)

    augmented_samples = []
    for _ in range(4):
        aug_tensor = aug_layer(input_tensor, training=True)[0]
        # Clip to valid [0, 255] display range
        aug_arr = np.clip(aug_tensor.numpy(), 0.0, 255.0) / 255.0
        augmented_samples.append(aug_arr)

    # 4. Construct Multi-Panel Figure
    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    plt.suptitle("Plant Disease Preprocessing & Moderate Augmentation Pipeline", fontsize=16, weight="bold")

    # Panel 1: Original
    axes[0, 0].imshow(rgb_pil)
    axes[0, 0].set_title(f"1. Original Image\n({raw_pil.width}x{raw_pil.height})", fontsize=11)
    axes[0, 0].axis("off")

    # Panel 2: Preprocessed
    axes[0, 1].imshow(preprocessed_arr)
    axes[0, 1].set_title(f"2. Preprocessed (Model-Ready)\n({cfg.IMAGE_WIDTH}x{cfg.IMAGE_HEIGHT}, Rescaled)", fontsize=11)
    axes[0, 1].axis("off")

    # Panel 3: Augmented Variation A
    axes[0, 2].imshow(augmented_samples[0])
    axes[0, 2].set_title("3. Augmented Variation 1\n(Horizontal Flip / Small Rotation)", fontsize=11)
    axes[0, 2].axis("off")

    # Panel 4: Augmented Variation B
    axes[1, 0].imshow(augmented_samples[1])
    axes[1, 0].set_title("4. Augmented Variation 2\n(Slight Zoom / Translation)", fontsize=11)
    axes[1, 0].axis("off")

    # Panel 5: Augmented Variation C
    axes[1, 1].imshow(augmented_samples[2])
    axes[1, 1].set_title("5. Augmented Variation 3\n(Subtle Contrast Shift)", fontsize=11)
    axes[1, 1].axis("off")

    # Panel 6: Augmented Variation D
    axes[1, 2].imshow(augmented_samples[3])
    axes[1, 2].set_title("6. Augmented Variation 4\n(Combined Realistic Transforms)", fontsize=11)
    axes[1, 2].axis("off")

    plt.tight_layout()
    plt.savefig(dest_path, dpi=300)
    plt.close()

    print(f"Visualization saved: {dest_path}")
    print("=" * 65)
    return dest_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize Image Preprocessing and Data Augmentation (Phase 3)")
    parser.add_argument("--image_path", type=str, default=None, help="Path to a sample image file")
    parser.add_argument("--output_path", type=str, default=None, help="Path to save preview plot")

    args = parser.parse_args()
    generate_preprocessing_visualization(
        image_path=Path(args.image_path) if args.image_path else None,
        output_path=Path(args.output_path) if args.output_path else None,
    )
