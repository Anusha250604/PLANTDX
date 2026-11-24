import argparse
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any

import sys
# Ensure project root is in sys.path
project_root = Path(__file__).resolve().parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from ml.src.config import default_config, DatasetConfig
from ml.src.dataset import DatasetDiscovery, DatasetDiscoveryError
from ml.src.duplicate_detection import compute_image_hash


def validate_split_ratios(train_ratio: float, val_ratio: float, test_ratio: float) -> None:
    """Validates that split ratios are positive and sum to 1.0."""
    if train_ratio < 0 or val_ratio < 0 or test_ratio < 0:
        raise ValueError(f"Ratios must be non-negative: train={train_ratio}, val={val_ratio}, test={test_ratio}")
    total = train_ratio + val_ratio + test_ratio
    if abs(total - 1.0) > 1e-4:
        raise ValueError(f"Split ratios must sum to 1.0, got {total:.4f} (train={train_ratio}, val={val_ratio}, test={test_ratio})")


def partition_class_images_with_leakage_prevention(
    image_paths: List[Path],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[List[Path], List[Path], List[Path], int]:
    """
    Partitions a single class's image paths into train, val, and test splits.
    
    Prevents data leakage:
    Images with identical content (same hash / duplicate group) are strictly placed
    in the same split partition.
    
    Returns:
        (train_paths, val_paths, test_paths, duplicate_groups_count)
    """
    validate_split_ratios(train_ratio, val_ratio, test_ratio)

    if not image_paths:
        return [], [], [], 0

    # 1. Group images by hash
    hash_to_paths: Dict[str, List[Path]] = defaultdict(list)
    for p in image_paths:
        try:
            h = compute_image_hash(p)
            hash_to_paths[h].append(p)
        except Exception:
            # Fallback to path name if unreadable
            hash_to_paths[p.name].append(p)

    duplicate_groups_count = sum(1 for paths in hash_to_paths.values() if len(paths) > 1)

    # 2. Deterministically shuffle groups
    groups: List[List[Path]] = list(hash_to_paths.values())
    rng = random.Random(seed)
    rng.shuffle(groups)

    total_images = len(image_paths)
    target_train = int(round(total_images * train_ratio))
    target_val = int(round(total_images * val_ratio))

    train_paths: List[Path] = []
    val_paths: List[Path] = []
    test_paths: List[Path] = []

    # 3. Allocate entire duplicate groups to splits
    curr_train = 0
    curr_val = 0

    for group in groups:
        group_len = len(group)
        if curr_train + group_len <= target_train or (curr_train < target_train and not val_paths and not test_paths):
            train_paths.extend(group)
            curr_train += group_len
        elif curr_val + group_len <= target_val or (curr_val < target_val and not test_paths):
            val_paths.extend(group)
            curr_val += group_len
        else:
            test_paths.extend(group)

    # Handle boundary case for tiny classes (< 3 samples)
    if not train_paths and groups:
        train_paths = groups[0]
        test_paths = [p for p in test_paths if p not in train_paths]

    return train_paths, val_paths, test_paths, duplicate_groups_count


def create_stratified_splits(
    data_dir: Optional[Path] = None,
    splits_dir: Optional[Path] = None,
    train_ratio: Optional[float] = None,
    val_ratio: Optional[float] = None,
    test_ratio: Optional[float] = None,
    seed: Optional[int] = None,
    copy_files: bool = True,
    config: Optional[DatasetConfig] = None,
) -> Optional[Dict[str, Any]]:
    """
    Discovers actual dataset classes, performs stratified splitting with leakage prevention,
    populates data/plantvillage/splits/{train,validation,test}/<class>, and saves split_statistics.json.
    """
    cfg = config or default_config
    target_dir = Path(data_dir) if data_dir else cfg.PLANTVILLAGE_RAW
    target_splits = Path(splits_dir) if splits_dir else cfg.PLANTVILLAGE_SPLITS
    reports_dir = cfg.REPORTS_DIR
    reports_dir.mkdir(parents=True, exist_ok=True)

    t_ratio = train_ratio if train_ratio is not None else cfg.TRAIN_RATIO
    v_ratio = val_ratio if val_ratio is not None else cfg.VALIDATION_RATIO
    te_ratio = test_ratio if test_ratio is not None else cfg.TEST_RATIO
    rand_seed = seed if seed is not None else cfg.RANDOM_SEED

    validate_split_ratios(t_ratio, v_ratio, te_ratio)

    print("=" * 65)
    print("PHASE 2: DATASET SPLIT GENERATION (STRATIFIED & LEAKAGE-FREE)")
    print(f"Dataset Path : {target_dir}")
    print(f"Splits Target: {target_splits}")
    print(f"Ratios       : Train={t_ratio*100:.1f}%, Val={v_ratio*100:.1f}%, Test={te_ratio*100:.1f}%")
    print(f"Random Seed  : {rand_seed}")
    print("=" * 65)

    discovery = DatasetDiscovery(config=cfg)

    # 1. Locate dataset
    try:
        resolved_dir = discovery.locate_dataset(target_dir)
        classes = discovery.discover_class_folders(resolved_dir)
    except DatasetDiscoveryError as e:
        print(f"\n[ERROR] {str(e)}")
        print("Split statistics and directories could not be created because the dataset is not present.")
        return None

    class_to_images, _ = discovery.list_images_by_class(resolved_dir)
    num_classes = len(classes)
    total_dataset_images = sum(len(imgs) for imgs in class_to_images.values())

    print(f"Classes Discovered : {num_classes}")
    print(f"Total Images Found : {total_dataset_images}")

    # Automatically generate or overwrite artifacts/class_names.json on every successful run
    class_names_path = cfg.ARTIFACTS_DIR / cfg.CLASS_NAMES_FILENAME
    discovery.save_class_names(
        classes=classes,
        output_path=class_names_path,
        dataset_name=resolved_dir.name or "PlantVillage",
        generated_from=str(resolved_dir.resolve()),
    )
    print(f"Class Metadata Saved : {class_names_path} ({num_classes} classes)")

    # 2. Prepare destination folders under data/plantvillage/splits/
    train_dir = target_splits / "train"
    val_dir = target_splits / "validation"
    test_dir = target_splits / "test"

    if copy_files:
        for p in [train_dir, val_dir, test_dir]:
            p.mkdir(parents=True, exist_ok=True)
            # Remove any stale class directories if dataset classes have changed
            for sub in p.iterdir():
                if sub.is_dir() and sub.name not in classes:
                    print(f"Removing stale split class directory: {sub}")
                    shutil.rmtree(sub)

    per_class_counts: Dict[str, Dict[str, int]] = {}
    total_train = 0
    total_val = 0
    total_test = 0
    total_dup_groups = 0

    # 3. Stratified partition per class
    for idx, class_name in enumerate(classes):
        images = class_to_images.get(class_name, [])
        # Unique deterministic seed per class derived from base seed + index
        class_seed = rand_seed + (idx * 31)

        c_train, c_val, c_test, dup_count = partition_class_images_with_leakage_prevention(
            images,
            train_ratio=t_ratio,
            val_ratio=v_ratio,
            test_ratio=te_ratio,
            seed=class_seed,
        )

        total_train += len(c_train)
        total_val += len(c_val)
        total_test += len(c_test)
        total_dup_groups += dup_count

        per_class_counts[class_name] = {
            "train": len(c_train),
            "validation": len(c_val),
            "test": len(c_test),
            "total": len(images),
        }

        # Populate class subdirectories
        if copy_files:
            for split_name, split_dir, split_images in [
                ("train", train_dir, c_train),
                ("validation", val_dir, c_val),
                ("test", test_dir, c_test),
            ]:
                class_split_folder = split_dir / class_name
                class_split_folder.mkdir(parents=True, exist_ok=True)
                for img_path in split_images:
                    dest_file = class_split_folder / img_path.name
                    if not dest_file.exists():
                        shutil.copy2(img_path, dest_file)

    # 4. Generate split statistics report (Section 11)
    split_stats = {
        "dataset_name": resolved_dir.name or "PlantVillage",
        "num_classes": num_classes,
        "total_images": total_dataset_images,
        "training_count": total_train,
        "validation_count": total_val,
        "test_count": total_test,
        "split_percentages": {
            "train": t_ratio,
            "validation": v_ratio,
            "test": te_ratio,
        },
        "random_seed": rand_seed,
        "duplicate_groups_handled": total_dup_groups,
        "per_class_counts": per_class_counts,
    }

    stats_path = reports_dir / cfg.SPLIT_STATISTICS_FILENAME
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(split_stats, f, indent=4)

    print("\n--- Split Summary ---")
    print(f"Training count     : {total_train} ({total_train / total_dataset_images * 100:.1f}%)" if total_dataset_images else f"Training count : {total_train}")
    print(f"Validation count   : {total_val} ({total_val / total_dataset_images * 100:.1f}%)" if total_dataset_images else f"Validation count : {total_val}")
    print(f"Test count         : {total_test} ({total_test / total_dataset_images * 100:.1f}%)" if total_dataset_images else f"Test count : {total_test}")
    print(f"Duplicate groups   : {total_dup_groups} kept isolated in matching splits")
    print(f"Report saved to    : {stats_path}")
    print("=" * 65)

    return split_stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create Stratified Train/Val/Test Splits (Phase 2)")
    parser.add_argument("--data_dir", type=str, default=None, help="Path to raw dataset folder")
    parser.add_argument("--splits_dir", type=str, default=None, help="Target directory for splits")
    parser.add_argument("--train_ratio", type=float, default=None, help="Train ratio (default 0.70)")
    parser.add_argument("--val_ratio", type=float, default=None, help="Validation ratio (default 0.15)")
    parser.add_argument("--test_ratio", type=float, default=None, help="Test ratio (default 0.15)")
    parser.add_argument("--seed", type=int, default=None, help="Random seed (default 42)")
    parser.add_argument("--no_copy", action="store_true", help="Calculate splits without copying files")

    args = parser.parse_args()

    create_stratified_splits(
        data_dir=Path(args.data_dir) if args.data_dir else None,
        splits_dir=Path(args.splits_dir) if args.splits_dir else None,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        copy_files=not args.no_copy,
    )
