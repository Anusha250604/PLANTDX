import argparse
import math
from pathlib import Path
from typing import Dict, List, Optional
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

import sys
# Ensure project root is in sys.path
project_root = Path(__file__).resolve().parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from ml.src.config import default_config, DatasetConfig
from ml.src.preprocessing import load_image, convert_to_rgb, validate_single_image
from ml.src.dataset import DatasetDiscovery, DatasetDiscoveryError


def find_valid_sample_images_per_class(
    base_dir: Path,
    samples_per_class: int = 1,
    max_classes: Optional[int] = 16,
    config: Optional[DatasetConfig] = None,
) -> Dict[str, List[Path]]:
    """
    Selects valid, uncorrupted sample images for each discovered class directory.
    """
    cfg = config or default_config
    discovery = DatasetDiscovery(config=cfg)

    try:
        classes = discovery.discover_class_folders(base_dir)
    except DatasetDiscoveryError:
        return {}

    if max_classes is not None and len(classes) > max_classes:
        # Uniformly sample classes across the sorted list
        step = max(1, len(classes) // max_classes)
        selected_classes = classes[::step][:max_classes]
    else:
        selected_classes = classes

    samples: Dict[str, List[Path]] = {}
    for c_name in selected_classes:
        c_folder = base_dir / c_name
        valid_paths = []
        for img_path in c_folder.iterdir():
            if img_path.is_file() and img_path.suffix.lower() in cfg.SUPPORTED_EXTENSIONS:
                is_valid, _, _ = validate_single_image(img_path, supported_extensions=cfg.SUPPORTED_EXTENSIONS)
                if is_valid:
                    valid_paths.append(img_path)
                    if len(valid_paths) >= samples_per_class:
                        break
        if valid_paths:
            samples[c_name] = valid_paths

    return samples


def generate_sample_images_grid(
    data_dir: Optional[Path] = None,
    output_path: Optional[Path] = None,
    samples_per_class: Optional[int] = None,
    max_classes: Optional[int] = 16,
    config: Optional[DatasetConfig] = None,
) -> Optional[Path]:
    """
    Generates ml/reports/sample_images.png displaying representative actual dataset images.
    Strictly exits without fabricating if dataset is unavailable.
    """
    cfg = config or default_config
    n_samples = samples_per_class if samples_per_class is not None else cfg.SAMPLES_PER_CLASS
    dest_path = Path(output_path) if output_path else (cfg.REPORTS_DIR / "sample_images.png")
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    # Locate source directory
    search_dirs = []
    if data_dir:
        search_dirs.append(Path(data_dir))
    search_dirs.extend([
        cfg.PLANTVILLAGE_SPLITS / "train",
        cfg.PLANTVILLAGE_RAW,
    ])

    resolved_dir: Optional[Path] = None
    for d in search_dirs:
        if d.exists() and d.is_dir() and any(d.iterdir()):
            resolved_dir = d
            break

    if not resolved_dir:
        print("[ERROR] PlantVillage dataset not found. Please place the dataset in the configured data directory.")
        print("Cannot generate sample image visualization without actual dataset images.")
        return None

    samples = find_valid_sample_images_per_class(
        resolved_dir,
        samples_per_class=n_samples,
        max_classes=max_classes,
        config=cfg,
    )

    if not samples:
        print("[ERROR] No valid images discovered in dataset directory.")
        return None

    all_items = []
    for c_name, paths in samples.items():
        for p in paths:
            all_items.append((c_name, p))

    total_images = len(all_items)
    cols = min(4, total_images)
    rows = math.ceil(total_images / cols)

    plt.figure(figsize=(cols * 3.8, rows * 3.8))
    plt.suptitle("PlantVillage Dataset: Representative Class Leaf Samples", fontsize=15, weight="bold", y=0.99)

    for idx, (c_name, p) in enumerate(all_items):
        ax = plt.subplot(rows, cols, idx + 1)
        img = convert_to_rgb(load_image(p))
        ax.imshow(img)
        # Format label: Wrap long names
        clean_title = c_name.replace("___", "\n").replace("_", " ")
        ax.set_title(f"{clean_title}\n({img.width}x{img.height})", fontsize=9)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(dest_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Sample visualization saved: {dest_path}")
    return dest_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize representative sample images (Phase 4)")
    parser.add_argument("--data_dir", type=str, default=None, help="Path to raw or train split directory")
    parser.add_argument("--output_path", type=str, default=None, help="Output image file path")
    parser.add_argument("--samples_per_class", type=int, default=1, help="Number of samples to display per class")
    parser.add_argument("--max_classes", type=int, default=16, help="Maximum number of classes to display")

    args = parser.parse_args()
    generate_sample_images_grid(
        data_dir=Path(args.data_dir) if args.data_dir else None,
        output_path=Path(args.output_path) if args.output_path else None,
        samples_per_class=args.samples_per_class,
        max_classes=args.max_classes,
    )
