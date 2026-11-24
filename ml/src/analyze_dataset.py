import argparse
import json
from pathlib import Path
from typing import Dict, List, Any, Optional
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

import sys
# Ensure project root is in sys.path
project_root = Path(__file__).resolve().parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from ml.src.config import default_config, DatasetConfig
from ml.src.dataset import DatasetDiscovery, DatasetDiscoveryError
from ml.src.preprocessing import validate_image_collection
from ml.src.duplicate_detection import detect_duplicates


def run_dataset_analysis(
    data_dir: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    check_duplicates: bool = True,
    config: Optional[DatasetConfig] = None,
) -> Optional[Dict[str, Any]]:
    """
    Performs comprehensive dataset inspection, image validation,
    duplicate detection, and distribution reporting.
    Does NOT fabricate results if data is absent.
    """
    cfg = config or default_config
    target_dir = Path(data_dir) if data_dir else cfg.PLANTVILLAGE_RAW
    reports_dir = Path(output_dir) if output_dir else cfg.REPORTS_DIR
    reports_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("PHASE 2: PLANTVILLAGE DATASET DISCOVERY & ANALYSIS")
    print(f"Dataset Path : {target_dir}")
    print("=" * 65)

    discovery = DatasetDiscovery(config=cfg)

    # 1. Check dataset presence
    try:
        resolved_dir = discovery.locate_dataset(target_dir)
        classes = discovery.discover_class_folders(resolved_dir)
    except DatasetDiscoveryError as e:
        print(f"\n[ERROR] {str(e)}")
        print("Dataset statistics could not be generated because the dataset is not present.")
        return None

    num_classes = len(classes)
    print(f"Classes Discovered : {num_classes}")

    # 2. Save discovered class names to artifacts/class_names.json (Section 4)
    class_names_path = cfg.ARTIFACTS_DIR / cfg.CLASS_NAMES_FILENAME
    discovery.save_class_names(classes, output_path=class_names_path)
    print(f"Saved Class Mapping: {class_names_path}")

    # 3. List and inspect image files
    class_to_images, unsupported_files = discovery.list_images_by_class(resolved_dir)
    class_counts = discovery.count_images_per_class(class_to_images)
    total_found_images = sum(class_counts.values())

    all_image_paths = []
    for paths in class_to_images.values():
        all_image_paths.extend(paths)

    print(f"Total Images Found : {total_found_images}")
    print(f"Unsupported Files  : {len(unsupported_files)}")

    # 4. Image Validation (Section 5)
    print("\nValidating image files integrity (corruption, dimensions, RGB)...")
    validation_report = validate_image_collection(
        all_image_paths,
        supported_extensions=cfg.SUPPORTED_EXTENSIONS
    )
    print(f"Valid Images       : {validation_report['valid_image_count']}")
    print(f"Invalid Images     : {validation_report['invalid_image_count']}")

    # 5. Duplicate Detection (Section 6)
    duplicate_info = {}
    if check_duplicates:
        print("\nChecking for duplicate images...")
        dup_report_path = reports_dir / cfg.DUPLICATE_REPORT_FILENAME
        duplicate_info = detect_duplicates(all_image_paths, output_report_path=dup_report_path)
        print(f"Duplicate Groups   : {duplicate_info['duplicate_groups_count']}")
        print(f"Duplicate Images   : {duplicate_info['total_duplicate_images']}")
        print(f"Duplicate Report   : {dup_report_path}")

    # 6. Format distribution
    format_counts = discovery.inspect_image_formats(resolved_dir)

    # 7. Compute actual summary statistics (Section 7)
    counts = list(class_counts.values())
    min_size = min(counts) if counts else 0
    max_size = max(counts) if counts else 0
    avg_size = round(sum(counts) / len(counts), 2) if counts else 0.0

    stats_report = {
        "total_images": total_found_images,
        "valid_images": validation_report["valid_image_count"],
        "invalid_images": validation_report["invalid_image_count"],
        "num_classes": num_classes,
        "min_class_size": min_size,
        "max_class_size": max_size,
        "average_images_per_class": avg_size,
        "classes": class_counts,
        "image_formats": format_counts,
        "image_dimensions_sample": validation_report["valid_dimensions_sample"],
    }

    stats_path = reports_dir / cfg.STATISTICS_FILENAME
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats_report, f, indent=4)
    print(f"Dataset Statistics : {stats_path}")

    # 8. Combined Dataset Report (Section 8)
    dataset_report = {
        "dataset_path": str(resolved_dir),
        "statistics": stats_report,
        "validation_results": {
            "valid_count": validation_report["valid_image_count"],
            "invalid_count": validation_report["invalid_image_count"],
            "corrupted_paths": validation_report["corrupted_image_paths"],
            "unsupported_paths": validation_report["unsupported_file_paths"],
        },
        "duplicate_information": {
            "duplicate_groups_count": duplicate_info.get("duplicate_groups_count", 0),
            "total_duplicate_images": duplicate_info.get("total_duplicate_images", 0),
        },
        "image_format_information": format_counts,
    }

    report_path = reports_dir / cfg.DATASET_REPORT_FILENAME
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(dataset_report, f, indent=4)
    print(f"Full Dataset Report: {report_path}")

    # 9. Class Distribution Visualization (Section 8)
    if class_counts:
        print("\nGenerating class distribution plot...")
        plt.figure(figsize=(12, max(6, int(num_classes * 0.35))))
        sns.set_theme(style="whitegrid")

        sorted_classes = sorted(class_counts.items(), key=lambda x: x[1], reverse=True)
        c_names = [item[0] for item in sorted_classes]
        c_vals = [item[1] for item in sorted_classes]

        ax = sns.barplot(x=c_vals, y=c_names, palette="viridis")
        plt.title(f"PlantVillage Class Distribution (Total Classes: {num_classes})", fontsize=14, weight="bold")
        plt.xlabel("Sample Count", fontsize=11)
        plt.ylabel("Crop / Disease Class", fontsize=11)

        # Annotate bars
        for p in ax.patches:
            val = int(p.get_width())
            ax.annotate(
                f"{val}",
                (val + (max(c_vals) * 0.01), p.get_y() + p.get_height() / 2),
                ha="left",
                va="center",
                fontsize=8,
            )

        plt.tight_layout()
        plot_path = reports_dir / "class_distribution.png"
        plt.savefig(plot_path, dpi=300)
        plt.close()
        print(f"Distribution Plot  : {plot_path}")

    print("\nPhase 2 Dataset Analysis completed successfully.")
    return dataset_report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze PlantVillage Dataset (Phase 2)")
    parser.add_argument("--data_dir", type=str, default=None, help="Path to raw dataset folder")
    parser.add_argument("--output_dir", type=str, default=None, help="Directory to save reports")
    parser.add_argument("--skip_duplicates", action="store_true", help="Skip duplicate checking")

    args = parser.parse_args()

    run_dataset_analysis(
        data_dir=Path(args.data_dir) if args.data_dir else None,
        output_dir=Path(args.output_dir) if args.output_dir else None,
        check_duplicates=not args.skip_duplicates,
    )
