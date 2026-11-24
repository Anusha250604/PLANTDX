import json
from pathlib import Path
from typing import Dict, List, Set, Optional, Tuple, Any, Union
import numpy as np
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight

import sys
# Ensure project root is in sys.path
project_root = Path(__file__).resolve().parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from ml.src.config import default_config, DatasetConfig
from ml.src.augmentation import build_training_pipeline_layers, build_evaluation_pipeline_layers


class DatasetDiscoveryError(Exception):
    """Raised when dataset discovery fails or directory is missing."""
    pass


class DatasetDiscovery:
    def __init__(self, config: Optional[DatasetConfig] = None):
        self.config = config or default_config
        self.supported_extensions: Set[str] = {
            ext.lower() for ext in self.config.SUPPORTED_EXTENSIONS
        }

    def locate_dataset(self, target_path: Optional[Path] = None) -> Path:
        """
        Locates and validates the dataset directory.
        Raises DatasetDiscoveryError with exact required message if missing or invalid.
        """
        path = Path(target_path) if target_path else self.config.PLANTVILLAGE_RAW
        if not path.exists():
            raise DatasetDiscoveryError(
                "PlantVillage dataset not found. Please place the dataset in the configured data directory."
            )
        return path

    def discover_class_folders(self, data_dir: Path) -> List[str]:
        """
        Dynamically enumerates valid class subdirectories.
        Ignores hidden folders and regular files.
        """
        if not data_dir.exists() or not data_dir.is_dir():
            raise DatasetDiscoveryError(
                "PlantVillage dataset not found. Please place the dataset in the configured data directory."
            )

        classes = [
            entry.name for entry in data_dir.iterdir()
            if entry.is_dir() and not entry.name.startswith(".")
        ]
        classes.sort()

        if not classes:
            raise DatasetDiscoveryError(
                "PlantVillage dataset not found. Please place the dataset in the configured data directory."
            )

        return classes

    def list_images_by_class(
        self,
        data_dir: Path,
    ) -> Tuple[Dict[str, List[Path]], List[Path]]:
        """
        Scans class folders and collects supported image paths.
        Returns:
            - Dict mapping class_name -> list of valid image Paths
            - List of unsupported file Paths found
        """
        classes = self.discover_class_folders(data_dir)
        class_to_images: Dict[str, List[Path]] = {}
        unsupported_files: List[Path] = []

        for class_name in classes:
            class_folder = data_dir / class_name
            valid_images = []
            for item in class_folder.iterdir():
                if item.is_file():
                    ext = item.suffix.lower()
                    if ext in self.supported_extensions:
                        valid_images.append(item)
                    else:
                        unsupported_files.append(item)
            class_to_images[class_name] = sorted(valid_images)

        return class_to_images, unsupported_files

    def count_images_per_class(self, class_to_images: Dict[str, List[Path]]) -> Dict[str, int]:
        """Returns image counts per class."""
        return {c_name: len(files) for c_name, files in class_to_images.items()}

    def inspect_image_formats(self, data_dir: Path) -> Dict[str, int]:
        """Detects distribution of file extensions across all subdirectories."""
        format_counts: Dict[str, int] = {}
        classes = self.discover_class_folders(data_dir)

        for c in classes:
            c_dir = data_dir / c
            for item in c_dir.iterdir():
                if item.is_file():
                    ext = item.suffix.lower() or ".no_extension"
                    format_counts[ext] = format_counts.get(ext, 0) + 1

        return dict(sorted(format_counts.items(), key=lambda x: x[1], reverse=True))

    def save_class_names(
        self,
        classes: List[str],
        output_path: Optional[Path] = None,
        dataset_name: Optional[str] = None,
        generated_from: Optional[Union[str, Path]] = None,
    ) -> Path:
        """
        Saves discovered classes to JSON with schema:
        {
            "num_classes": <int>,
            "classes": [ "class_1", "class_2", ... ],
            "dataset_name": <str>,
            "generated_from": <str>
        }
        Ensures classes are deterministically ordered matching train/validation/test labels,
        and completely overwrites the target file so no stale metadata remains.
        """
        if not classes:
            raise DatasetDiscoveryError("Cannot save empty class list.")

        target = output_path or (self.config.ARTIFACTS_DIR / self.config.CLASS_NAMES_FILENAME)
        target = Path(target)
        target.parent.mkdir(parents=True, exist_ok=True)

        # Deterministic alphanumeric sorting matching train/validation/test directory label order
        sorted_classes = sorted(list(dict.fromkeys(classes)))

        payload = {
            "num_classes": len(sorted_classes),
            "classes": sorted_classes,
            "dataset_name": str(dataset_name or "PlantVillage"),
            "generated_from": str(generated_from or self.config.PLANTVILLAGE_RAW),
        }

        # Overwrite file completely to prevent stale classes from lingering
        with open(target, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=4)

        return target


def discover_and_export_classes(
    data_dir: Optional[Path] = None,
    output_path: Optional[Path] = None,
    config: Optional[DatasetConfig] = None,
) -> List[str]:
    """Helper function to discover classes and export artifacts/class_names.json."""
    cfg = config or default_config
    discovery = DatasetDiscovery(config=cfg)
    resolved_dir = discovery.locate_dataset(data_dir)
    classes = discovery.discover_class_folders(resolved_dir)
    discovery.save_class_names(
        classes=classes,
        output_path=output_path,
        dataset_name=resolved_dir.name or "PlantVillage",
        generated_from=str(resolved_dir.resolve()),
    )
    return classes


def load_class_names(
    class_file: Optional[Path] = None,
    fallback_dir: Optional[Path] = None,
    config: Optional[DatasetConfig] = None,
) -> List[str]:
    """
    Loads deterministic class names from artifacts/class_names.json.
    Ensures the identical class ordering is preserved across train, val, test, and inference.
    Falls back to dynamic scanning if the artifact file is absent.
    """
    cfg = config or default_config
    target_file = class_file or (cfg.ARTIFACTS_DIR / cfg.CLASS_NAMES_FILENAME)

    if target_file.exists():
        with open(target_file, "r", encoding="utf-8") as f:
            data = json.load(f)
            classes = data.get("classes", [])
            if classes:
                return sorted(list(dict.fromkeys(classes)))

    # Fallback to discovering from fallback_dir or splits/train or raw
    candidate_dir = fallback_dir or (cfg.PLANTVILLAGE_SPLITS / "train")
    if not candidate_dir.exists() or not any(candidate_dir.iterdir()):
        candidate_dir = cfg.PLANTVILLAGE_RAW

    discovery = DatasetDiscovery(config=cfg)
    try:
        resolved = discovery.locate_dataset(candidate_dir)
        classes = discovery.discover_class_folders(resolved)
        # If artifacts/class_names.json does not exist, persist it dynamically
        if classes and not target_file.exists():
            try:
                discovery.save_class_names(
                    classes=classes,
                    output_path=target_file,
                    dataset_name=resolved.name or "PlantVillage",
                    generated_from=str(resolved.resolve()),
                )
            except Exception:
                pass
        return sorted(list(dict.fromkeys(classes)))
    except DatasetDiscoveryError:
        raise DatasetDiscoveryError(
            "PlantVillage dataset not found. Please place the dataset in the configured data directory."
        )


def create_split_dataset(
    split_dir: Union[str, Path],
    batch_size: Optional[int] = None,
    image_size: Optional[Tuple[int, int]] = None,
    class_names: Optional[List[str]] = None,
    is_training: bool = False,
    apply_augmentation: bool = False,
    model_type: str = "efficientnet",
    shuffle: Optional[bool] = None,
    seed: Optional[int] = None,
    cache: bool = False,
    config: Optional[DatasetConfig] = None,
) -> tf.data.Dataset:
    """
    Builds a high-performance tf.data.Dataset from a split folder using tf.data.AUTOTUNE.
    
    Guarantees:
    - Enforces exact class ordering from class_names.json
    - Configurable batch size
    - Training data is shuffled; validation and test are NOT shuffled by default
    - Augmentation is ONLY applied when is_training=True and apply_augmentation=True
    - Validation/Test datasets have NO random augmentation
    - Pipeline is prefetching with tf.data.AUTOTUNE for maximum GPU throughput (e.g. Google Colab)
    """
    cfg = config or default_config
    p_dir = Path(split_dir)

    if not p_dir.exists():
        raise DatasetDiscoveryError(
            "PlantVillage dataset not found. Please place the dataset in the configured data directory."
        )

    b_size = batch_size if batch_size is not None else cfg.BATCH_SIZE
    img_dims = image_size if image_size is not None else cfg.image_dimensions
    r_seed = seed if seed is not None else cfg.RANDOM_SEED
    do_shuffle = shuffle if shuffle is not None else is_training

    # Resolve class names to guarantee consistent integer mapping
    resolved_classes = class_names or load_class_names(fallback_dir=p_dir, config=cfg)

    # Load images as raw RGB tensors [batch_size, H, W, 3]
    ds = tf.keras.utils.image_dataset_from_directory(
        directory=str(p_dir),
        labels="inferred",
        label_mode="int",
        class_names=resolved_classes,
        color_mode="rgb",
        batch_size=b_size,
        image_size=img_dims,
        shuffle=do_shuffle,
        seed=r_seed if do_shuffle else None,
        interpolation="bilinear",
    )

    # Attach preprocessing and/or augmentation layers
    if is_training and apply_augmentation:
        train_pipeline = build_training_pipeline_layers(config=cfg, model_type=model_type)
        ds = ds.map(
            lambda x, y: (train_pipeline(x, training=True), y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
    else:
        eval_pipeline = build_evaluation_pipeline_layers(config=cfg, model_type=model_type)
        ds = ds.map(
            lambda x, y: (eval_pipeline(x, training=False), y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )

    if cache:
        ds = ds.cache()

    ds = ds.prefetch(buffer_size=tf.data.AUTOTUNE)
    return ds


def create_train_dataset(
    splits_dir: Optional[Union[str, Path]] = None,
    config: Optional[DatasetConfig] = None,
    model_type: str = "efficientnet",
    apply_augmentation: bool = True,
    cache: bool = False,
) -> tf.data.Dataset:
    """Creates training dataset with shuffling, augmentation, and prefetching."""
    cfg = config or default_config
    base_splits = Path(splits_dir) if splits_dir else cfg.PLANTVILLAGE_SPLITS
    train_dir = base_splits / "train"
    return create_split_dataset(
        split_dir=train_dir,
        batch_size=cfg.BATCH_SIZE,
        image_size=cfg.image_dimensions,
        is_training=True,
        apply_augmentation=apply_augmentation,
        model_type=model_type,
        shuffle=True,
        seed=cfg.RANDOM_SEED,
        cache=cache,
        config=cfg,
    )


def create_validation_dataset(
    splits_dir: Optional[Union[str, Path]] = None,
    config: Optional[DatasetConfig] = None,
    model_type: str = "efficientnet",
    cache: bool = False,
) -> tf.data.Dataset:
    """Creates validation dataset (deterministic, NO random augmentation, NO shuffle by default)."""
    cfg = config or default_config
    base_splits = Path(splits_dir) if splits_dir else cfg.PLANTVILLAGE_SPLITS
    val_dir = base_splits / "validation"
    return create_split_dataset(
        split_dir=val_dir,
        batch_size=cfg.BATCH_SIZE,
        image_size=cfg.image_dimensions,
        is_training=False,
        apply_augmentation=False,
        model_type=model_type,
        shuffle=False,
        cache=cache,
        config=cfg,
    )


def create_test_dataset(
    splits_dir: Optional[Union[str, Path]] = None,
    config: Optional[DatasetConfig] = None,
    model_type: str = "efficientnet",
    cache: bool = False,
) -> tf.data.Dataset:
    """Creates test dataset (deterministic, NO random augmentation, NO shuffle by default)."""
    cfg = config or default_config
    base_splits = Path(splits_dir) if splits_dir else cfg.PLANTVILLAGE_SPLITS
    test_dir = base_splits / "test"
    return create_split_dataset(
        split_dir=test_dir,
        batch_size=cfg.BATCH_SIZE,
        image_size=cfg.image_dimensions,
        is_training=False,
        apply_augmentation=False,
        model_type=model_type,
        shuffle=False,
        cache=cache,
        config=cfg,
    )


def compute_class_weights_from_split(
    train_dir: Union[str, Path],
    class_names: Optional[List[str]] = None,
    config: Optional[DatasetConfig] = None,
) -> Dict[int, float]:
    """
    Computes balanced class weights from the training directory using sklearn.utils.class_weight.
    Formula: n_samples / (n_classes * np.bincount(y))
    Returns a dictionary mapping {class_idx: weight}.
    """
    cfg = config or default_config
    p_dir = Path(train_dir)
    classes = class_names or load_class_names(fallback_dir=p_dir, config=cfg)
    
    y: List[int] = []
    for idx, c_name in enumerate(classes):
        c_folder = p_dir / c_name
        if c_folder.exists() and c_folder.is_dir():
            count = sum(1 for f in c_folder.iterdir() if f.is_file() and f.suffix.lower() in cfg.SUPPORTED_EXTENSIONS)
            y.extend([idx] * count)

    if not y:
        raise ValueError(f"No valid images found in {p_dir} to compute class weights.")

    unique_classes = np.unique(y)
    weights = compute_class_weight(class_weight="balanced", classes=unique_classes, y=np.array(y))
    return {int(cls): float(w) for cls, w in zip(unique_classes, weights)}


class DatasetLoader:
    """Compatibility loader for downstream testing and pipeline modules."""
    def __init__(self, data_dir: Optional[Path] = None, config: Optional[DatasetConfig] = None):
        self.config = config or default_config
        self.data_dir = Path(data_dir) if data_dir else self.config.PLANTVILLAGE_RAW
        self.discovery = DatasetDiscovery(config=self.config)
        self.classes: List[str] = []

    def discover_classes(self) -> List[str]:
        self.classes = self.discovery.discover_class_folders(self.data_dir)
        return self.classes

    def collect_image_paths_and_labels(self) -> Tuple[List[str], List[int]]:
        if not self.classes:
            self.discover_classes()
        class_to_idx = {name: idx for idx, name in enumerate(self.classes)}
        class_to_images, _ = self.discovery.list_images_by_class(self.data_dir)
        paths: List[str] = []
        labels: List[int] = []
        for class_name, img_paths in class_to_images.items():
            idx = class_to_idx[class_name]
            for p in img_paths:
                paths.append(str(p))
                labels.append(idx)
        return paths, labels

    def split_data(
        self, paths: List[str], labels: List[int]
    ) -> Dict[str, Tuple[List[str], List[int]]]:
        from ml.src.create_splits import partition_class_images_with_leakage_prevention
        from collections import defaultdict
        class_paths = defaultdict(list)
        for p, l in zip(paths, labels):
            class_paths[l].append(Path(p))
        
        train_p, train_l = [], []
        val_p, val_l = [], []
        test_p, test_l = [], []

        for l, img_paths in class_paths.items():
            t_imgs, v_imgs, te_imgs, _ = partition_class_images_with_leakage_prevention(
                img_paths,
                train_ratio=self.config.TRAIN_RATIO,
                val_ratio=self.config.VALIDATION_RATIO,
                test_ratio=self.config.TEST_RATIO,
                seed=self.config.RANDOM_SEED,
            )
            for p in t_imgs:
                train_p.append(str(p))
                train_l.append(l)
            for p in v_imgs:
                val_p.append(str(p))
                val_l.append(l)
            for p in te_imgs:
                test_p.append(str(p))
                test_l.append(l)

        return {
            "train": (train_p, train_l),
            "val": (val_p, val_l),
            "test": (test_p, test_l),
        }
