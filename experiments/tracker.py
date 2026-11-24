import csv
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, Optional

EXPERIMENTS_FILE = Path(__file__).parent / "experiments_log.csv"

FIELDNAMES = [
    "experiment_id",
    "timestamp",
    "model_name",
    "dataset",
    "image_size",
    "batch_size",
    "learning_rate",
    "epochs",
    "augmentation",
    "accuracy",
    "precision",
    "recall",
    "f1_score",
    "training_time_sec",
    "notes"
]


def log_experiment(data: Dict[str, Any], file_path: Optional[Path] = None) -> Path:
    target_path = file_path or EXPERIMENTS_FILE
    target_path.parent.mkdir(parents=True, exist_ok=True)

    file_exists = target_path.exists()

    with open(target_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if not file_exists:
            writer.writeheader()

        row = {
            "experiment_id": data.get("experiment_id", f"EXP_{datetime.now().strftime('%Y%m%d_%H%M%S')}"),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model_name": data.get("model_name", "EfficientNetB0"),
            "dataset": data.get("dataset", "PlantVillage"),
            "image_size": data.get("image_size", 224),
            "batch_size": data.get("batch_size", 32),
            "learning_rate": data.get("learning_rate", 0.001),
            "epochs": data.get("epochs", 25),
            "augmentation": data.get("augmentation", "flip,rotation,zoom,contrast"),
            "accuracy": data.get("accuracy", "N/A"),
            "precision": data.get("precision", "N/A"),
            "recall": data.get("recall", "N/A"),
            "f1_score": data.get("f1_score", "N/A"),
            "training_time_sec": data.get("training_time_sec", "N/A"),
            "notes": data.get("notes", "")
        }
        writer.writerow(row)

    return target_path


if __name__ == "__main__":
    # Initialize blank log file with headers if absent
    if not EXPERIMENTS_FILE.exists():
        with open(EXPERIMENTS_FILE, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
            writer.writeheader()
        print(f"Initialized experiment log at {EXPERIMENTS_FILE}")
