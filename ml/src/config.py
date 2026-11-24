import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import Tuple, List, Dict, Any, Set


@dataclass
class DatasetConfig:
    # Project paths
    SRC_DIR: Path = Path(__file__).resolve().parent
    ML_DIR: Path = SRC_DIR.parent
    PROJECT_ROOT: Path = ML_DIR.parent

    # Dataset Root and Paths (configurable via environment variables)
    DATASET_ROOT: Path = Path(os.getenv("DATASET_ROOT", str(PROJECT_ROOT / "data")))
    PLANTVILLAGE_PATH: Path = Path(os.getenv("PLANTVILLAGE_PATH", str(DATASET_ROOT / "plantvillage")))
    PLANTDOC_PATH: Path = Path(os.getenv("PLANTDOC_PATH", str(DATASET_ROOT / "plantdoc")))

    # Specific Data Subdirectories
    PLANTVILLAGE_RAW: Path = PLANTVILLAGE_PATH / "raw"
    PLANTVILLAGE_PROCESSED: Path = PLANTVILLAGE_PATH / "processed"
    PLANTVILLAGE_SPLITS: Path = PLANTVILLAGE_PATH / "splits"

    PLANTDOC_RAW: Path = PLANTDOC_PATH / "raw"
    PLANTDOC_PROCESSED: Path = PLANTDOC_PATH / "processed"
    PLANTDOC_EVALUATION: Path = PLANTDOC_PATH / "evaluation"

    ARTIFACTS_DIR: Path = PROJECT_ROOT / "artifacts"
    REPORTS_DIR: Path = ML_DIR / "reports"

    # Dataset Partition Configuration
    IMAGE_SIZE: int = int(os.getenv("IMAGE_SIZE", "224"))
    IMAGE_HEIGHT: int = int(os.getenv("IMAGE_HEIGHT", str(os.getenv("IMAGE_SIZE", "224"))))
    IMAGE_WIDTH: int = int(os.getenv("IMAGE_WIDTH", str(os.getenv("IMAGE_SIZE", "224"))))
    BATCH_SIZE: int = int(os.getenv("BATCH_SIZE", "32"))
    TRAIN_RATIO: float = float(os.getenv("TRAIN_RATIO", "0.70"))
    VALIDATION_RATIO: float = float(os.getenv("VALIDATION_RATIO", "0.15"))
    TEST_RATIO: float = float(os.getenv("TEST_RATIO", "0.15"))
    RANDOM_SEED: int = int(os.getenv("RANDOM_SEED", "42"))

    # Augmentation Configuration (Moderate & biologically realistic)
    ROTATION_FACTOR: float = float(os.getenv("ROTATION_FACTOR", "0.05"))
    ZOOM_FACTOR: float = float(os.getenv("ZOOM_FACTOR", "0.10"))
    TRANSLATION_FACTOR: float = float(os.getenv("TRANSLATION_FACTOR", "0.05"))
    CONTRAST_FACTOR: float = float(os.getenv("CONTRAST_FACTOR", "0.10"))
    USE_HORIZONTAL_FLIP: bool = os.getenv("USE_HORIZONTAL_FLIP", "true").lower() in ("true", "1", "yes")

    # Model Preprocessing & Training Options
    DEFAULT_MODEL_TYPE: str = os.getenv("DEFAULT_MODEL_TYPE", "efficientnet")
    USE_CLASS_WEIGHTS: bool = os.getenv("USE_CLASS_WEIGHTS", "false").lower() in ("true", "1", "yes")

    # EDA Configuration (Phase 4)
    EDA_SAMPLE_SIZE: int = int(os.getenv("EDA_SAMPLE_SIZE", "1000"))
    SAMPLES_PER_CLASS: int = int(os.getenv("SAMPLES_PER_CLASS", "1"))
    PIXEL_ANALYSIS_SAMPLE_SIZE: int = int(os.getenv("PIXEL_ANALYSIS_SAMPLE_SIZE", "1000"))

    MODELS_DIR: Path = ML_DIR / "models"

    # Baseline Model and Phase 5 Artifact Filenames
    BASELINE_MODEL_FILENAME: str = "baseline_cnn.keras"
    BASELINE_METADATA_FILENAME: str = "baseline_cnn_metadata.json"
    BASELINE_HISTORY_FILENAME: str = "baseline_cnn_history.json"
    BASELINE_METRICS_FILENAME: str = "baseline_cnn_metrics.json"

    # EfficientNet Model and Phase 6 Artifact Filenames
    EFFICIENTNET_MODEL_FILENAME: str = "efficientnet_b0.keras"
    EFFICIENTNET_METADATA_FILENAME: str = "efficientnet_b0_metadata.json"
    EFFICIENTNET_HISTORY_FILENAME: str = "efficientnet_b0_history.json"
    EFFICIENTNET_METRICS_FILENAME: str = "efficientnet_b0_metrics.json"

    # General Model & Metric Filenames (compatibility)
    MODEL_FILENAME: str = "production_model.keras"
    METADATA_FILENAME: str = "model_metadata.json"
    METRICS_FILENAME: str = "model_metrics.json"

    # Training Hyperparameters
    LEARNING_RATE: float = float(os.getenv("LEARNING_RATE", "0.001"))
    STAGE1_LR: float = float(os.getenv("STAGE1_LR", "0.001"))
    STAGE2_LR: float = float(os.getenv("STAGE2_LR", "0.00001"))
    STAGE1_EPOCHS: int = int(os.getenv("STAGE1_EPOCHS", "5"))
    STAGE2_EPOCHS: int = int(os.getenv("STAGE2_EPOCHS", "0"))
    EPOCHS: int = int(os.getenv("EPOCHS", "5"))
    DROPOUT_RATE: float = float(os.getenv("DROPOUT_RATE", "0.3"))
    FINE_TUNE_AT: int = int(os.getenv("FINE_TUNE_AT", "20"))

    # Image format constraints
    SUPPORTED_EXTENSIONS: Set[str] = field(default_factory=lambda: {".jpg", ".jpeg", ".png", ".webp"})

    # Output file names
    CLASS_NAMES_FILENAME: str = "class_names.json"
    DUPLICATE_REPORT_FILENAME: str = "duplicate_report.json"
    STATISTICS_FILENAME: str = "dataset_statistics.json"
    SPLIT_STATISTICS_FILENAME: str = "split_statistics.json"
    DATASET_REPORT_FILENAME: str = "dataset_report.json"
    EDA_SUMMARY_FILENAME: str = "eda_summary.json"
    IMAGE_DIMENSIONS_FILENAME: str = "image_dimensions.json"
    IMAGE_QUALITY_FILENAME: str = "image_quality_report.json"
    CLASS_IMBALANCE_FILENAME: str = "class_imbalance.json"
    HEALTHY_VS_DISEASED_FILENAME: str = "healthy_vs_diseased.json"
    PIXEL_STATISTICS_FILENAME: str = "pixel_statistics.json"
    EDA_REPORT_FILENAME: str = "EDA_REPORT.md"

    @property
    def image_dimensions(self) -> Tuple[int, int]:
        return (self.IMAGE_HEIGHT, self.IMAGE_WIDTH)

    @property
    def image_shape(self) -> Tuple[int, int, int]:
        return (self.IMAGE_HEIGHT, self.IMAGE_WIDTH, 3)

    def ensure_directories(self) -> None:
        """Ensure all required dataset and report directories exist."""
        for path in [
            self.PLANTVILLAGE_RAW,
            self.PLANTVILLAGE_PROCESSED,
            self.PLANTVILLAGE_SPLITS,
            self.PLANTDOC_RAW,
            self.PLANTDOC_PROCESSED,
            self.PLANTDOC_EVALUATION,
            self.ARTIFACTS_DIR,
            self.REPORTS_DIR,
            self.MODELS_DIR,
        ]:
            path.mkdir(parents=True, exist_ok=True)

    def ensure_dirs(self) -> None:
        """Alias for ensure_directories."""
        self.ensure_directories()


default_config = DatasetConfig()
MLConfig = DatasetConfig
