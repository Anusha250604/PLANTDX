import hashlib
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from collections import defaultdict

import sys
# Ensure project root is in sys.path
project_root = Path(__file__).resolve().parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from ml.src.config import default_config


def compute_image_hash(image_path: Path, block_size: int = 65536) -> str:
    """
    Computes MD5 hash of raw file bytes for exact duplicate identification.
    Fast and stream-based to prevent excessive memory consumption.
    """
    hasher = hashlib.md5()
    with open(image_path, "rb") as f:
        while chunk := f.read(block_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def detect_duplicates(
    image_paths: List[Path],
    output_report_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Scans a list of image paths and detects duplicate groups.
    Does NOT delete duplicate files.
    """
    hash_to_paths: Dict[str, List[str]] = defaultdict(list)

    for path in image_paths:
        try:
            h = compute_image_hash(path)
            hash_to_paths[h].append(str(path))
        except Exception:
            continue

    # Filter to groups with > 1 file
    duplicate_groups = {
        h: paths for h, paths in hash_to_paths.items() if len(paths) > 1
    }

    duplicate_image_paths = []
    for paths in duplicate_groups.values():
        duplicate_image_paths.extend(paths[1:])  # Copies beyond the primary

    report = {
        "total_images_scanned": len(image_paths),
        "unique_images_count": len(hash_to_paths),
        "duplicate_groups_count": len(duplicate_groups),
        "total_duplicate_images": len(duplicate_image_paths),
        "duplicate_groups": duplicate_groups,
    }

    target_path = output_report_path or (
        default_config.REPORTS_DIR / default_config.DUPLICATE_REPORT_FILENAME
    )
    target_path.parent.mkdir(parents=True, exist_ok=True)

    with open(target_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    return report
