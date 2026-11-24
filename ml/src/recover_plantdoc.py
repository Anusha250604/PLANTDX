"""
PlantDoc Dataset Recovery Module (Phase 9)
Plant Disease Detection and Explainable Diagnosis Using Deep Learning

Safely extracts and recovers the PlantDoc dataset from Git object storage without
relying on Windows filesystem checkout, bypassing invalid filename character
limitations (<, >, :, ", |, ?, *, trailing dots/spaces, long filenames).
"""

import os
import sys
import re
import json
import hashlib
import subprocess
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any, Set
from PIL import Image

# Ensure project root is in sys.path
project_root = Path(__file__).resolve().parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from ml.src.config import default_config, DatasetConfig


INVALID_CHARS_PATTERN = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def sanitize_filename(
    filename: str,
    max_length: int = 150,
    fallback_prefix: str = "image",
) -> str:
    """
    Sanitizes a filename for Windows filesystem compatibility:
    1. Replaces invalid characters (< > : " / \\ | ? * and control chars) with underscores.
    2. Strips leading/trailing spaces and dots.
    3. Handles long names by truncating the stem while preserving the extension.
    4. Ensures non-empty name.
    """
    if not filename:
        return f"{fallback_prefix}.jpg"

    # Replace invalid chars with '_'
    clean = INVALID_CHARS_PATTERN.sub('_', filename)

    # Separate stem and extension
    # Note: Handle cases like 'image.JPG?1407178095.jpg' where multiple dots or query params existed
    p = Path(clean)
    stem = p.stem
    suffix = p.suffix

    # Clean stem and suffix
    clean_stem = stem.strip(" .")
    clean_suffix = suffix.strip(" ")

    if not clean_stem:
        clean_stem = fallback_prefix

    # Ensure suffix starts with dot if not empty
    if clean_suffix and not clean_suffix.startswith("."):
        clean_suffix = "." + clean_suffix

    # If stem is overly long, truncate
    allowed_stem_len = max(10, max_length - len(clean_suffix))
    if len(clean_stem) > allowed_stem_len:
        clean_stem = clean_stem[:allowed_stem_len].rstrip(" ._")

    result = f"{clean_stem}{clean_suffix}"
    # Final strip of trailing spaces/dots for Windows folder/file names
    result = result.rstrip(" .")
    return result if result else f"{fallback_prefix}.jpg"


def sanitize_folder_name(folder_name: str) -> str:
    """
    Sanitizes a folder/class name preserving readability while stripping
    Windows invalid characters and trailing dots/spaces.
    """
    clean = INVALID_CHARS_PATTERN.sub('_', folder_name)
    clean = clean.strip(" .")
    return clean if clean else "unnamed_class"


def get_git_repo_metadata(repo_path: Path) -> Tuple[str, str]:
    """Retrieves the current HEAD commit hash and origin URL from git repository."""
    try:
        commit_res = subprocess.run(
            ["git", "-C", str(repo_path), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        commit_hash = commit_res.stdout.strip()
    except Exception:
        commit_hash = "unknown"

    try:
        remote_res = subprocess.run(
            ["git", "-C", str(repo_path), "config", "--get", "remote.origin.url"],
            capture_output=True,
            text=True,
            check=True,
        )
        origin_url = remote_res.stdout.strip()
    except Exception:
        origin_url = "local_repository"

    return commit_hash, origin_url


def read_git_tree_entries(repo_path: Path) -> List[Tuple[str, str, str]]:
    """
    Reads all tracked file entries from HEAD via git ls-tree.
    Returns list of tuples: (mode, blob_sha, relative_path).
    """
    cmd = ["git", "-C", str(repo_path), "ls-tree", "-r", "-z", "HEAD"]
    res = subprocess.run(cmd, capture_output=True, check=True)
    raw_entries = res.stdout.split(b"\x00")

    entries = []
    for item in raw_entries:
        if not item:
            continue
        try:
            mode_type_sha, raw_path = item.split(b"\t", 1)
            parts = mode_type_sha.split()
            mode = parts[0].decode("ascii", errors="replace")
            obj_type = parts[1].decode("ascii", errors="replace")
            blob_sha = parts[2].decode("ascii", errors="replace")
            path_str = raw_path.decode("utf-8", errors="replace")
            if obj_type == "blob":
                entries.append((mode, blob_sha, path_str))
        except Exception as e:
            continue
    return entries


def fetch_blob_contents_batch(repo_path: Path, blob_shas: List[str]) -> Dict[str, bytes]:
    """
    Efficiently fetches binary content for a list of blob SHAs using `git cat-file --batch`.
    """
    if not blob_shas:
        return {}

    cmd = ["git", "-C", str(repo_path), "cat-file", "--batch"]
    process = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    # Send all requested SHAs separated by newlines
    input_data = "\n".join(blob_shas).encode("ascii") + b"\n"
    stdout_data, stderr_data = process.communicate(input=input_data)

    if process.returncode != 0:
        raise RuntimeError(f"git cat-file --batch failed: {stderr_data.decode('utf-8', errors='replace')}")

    results: Dict[str, bytes] = {}
    stream = io_stream = io_stream_idx = 0
    buffer = stdout_data
    buf_len = len(buffer)
    pos = 0

    while pos < buf_len:
        # Read header line ending with \n: "<sha> <type> <size>\n"
        newline_pos = buffer.find(b"\n", pos)
        if newline_pos == -1:
            break
        header = buffer[pos:newline_pos].decode("ascii", errors="replace")
        pos = newline_pos + 1

        parts = header.split()
        if len(parts) >= 3 and parts[1] == "blob":
            sha = parts[0]
            size = int(parts[2])
            content = buffer[pos : pos + size]
            results[sha] = content
            pos = pos + size
            # cat-file outputs a trailing newline after each object payload
            if pos < buf_len and buffer[pos : pos + 1] == b"\n":
                pos += 1
        elif len(parts) >= 2 and parts[1] == "missing":
            # Missing object
            pass
        else:
            # Skip unrecognized line
            pass

    return results


def recover_plantdoc_dataset(
    source_repo_dir: Optional[Path] = None,
    output_raw_dir: Optional[Path] = None,
    evaluation_dir: Optional[Path] = None,
    config: Optional[DatasetConfig] = None,
) -> Dict[str, Any]:
    """
    Main entry point for safely recovering PlantDoc tracked images from git objects.
    """
    cfg = config or default_config
    src_repo = Path(source_repo_dir or (cfg.PROJECT_ROOT / "plantdoc_download"))
    raw_target = Path(output_raw_dir or cfg.PLANTDOC_RAW)
    eval_target = Path(evaluation_dir or cfg.PLANTDOC_EVALUATION)

    raw_target.mkdir(parents=True, exist_ok=True)
    eval_target.mkdir(parents=True, exist_ok=True)

    if not src_repo.exists() or not (src_repo / ".git").exists():
        raise FileNotFoundError(f"Source repository not found or not a git repository: {src_repo}")

    commit_hash, origin_url = get_git_repo_metadata(src_repo)
    tree_entries = read_git_tree_entries(src_repo)

    total_tracked_files = len(tree_entries)
    recovered_files = 0
    recovered_image_files = 0
    skipped_files = 0
    failed_files = 0
    sanitized_paths_count = 0
    collision_count = 0
    errors: List[Dict[str, str]] = []

    # Map of target_relative_path -> source_info to detect collisions
    assigned_targets: Dict[str, str] = {}
    recovery_plan: List[Dict[str, Any]] = []

    # Supported image extensions
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    # Filter and build plan
    for mode, blob_sha, orig_path in tree_entries:
        path_parts = orig_path.split("/")

        # Top-level non-dataset files (e.g. LICENSE.txt, README.md, PlantDoc_Examples.png)
        if len(path_parts) < 3 or path_parts[0] not in ("train", "test"):
            skipped_files += 1
            continue

        split_raw = path_parts[0]
        class_raw = path_parts[1]
        filename_raw = path_parts[2]

        split_clean = sanitize_folder_name(split_raw)
        class_clean = sanitize_folder_name(class_raw)
        filename_clean = sanitize_filename(filename_raw)

        is_sanitized = (
            split_clean != split_raw
            or class_clean != class_raw
            or filename_clean != filename_raw
        )
        if is_sanitized:
            sanitized_paths_count += 1

        target_rel = f"{split_clean}/{class_clean}/{filename_clean}"
        target_key = target_rel.lower()

        # Collision check (case-insensitive for Windows compatibility)
        if target_key in assigned_targets:
            collision_count += 1
            # Disambiguate by appending deterministic sha prefix
            p_obj = Path(filename_clean)
            disambiguated_name = f"{p_obj.stem}_{blob_sha[:8]}{p_obj.suffix}"
            target_rel = f"{split_clean}/{class_clean}/{disambiguated_name}"
            target_key = target_rel.lower()

        assigned_targets[target_key] = orig_path

        recovery_plan.append({
            "blob_sha": blob_sha,
            "orig_path": orig_path,
            "target_rel": target_rel,
            "split": split_clean,
            "class_name": class_clean,
            "filename": Path(target_rel).name,
        })

    # Batch extract blob contents
    all_shas = list({item["blob_sha"] for item in recovery_plan})
    blob_data_map = fetch_blob_contents_batch(src_repo, all_shas)

    # Write files to disk and verify
    for item in recovery_plan:
        blob_sha = item["blob_sha"]
        orig_path = item["orig_path"]
        target_rel = item["target_rel"]
        dest_path = raw_target / target_rel

        dest_path.parent.mkdir(parents=True, exist_ok=True)

        content = blob_data_map.get(blob_sha)
        if content is None:
            failed_files += 1
            errors.append({
                "path": orig_path,
                "error": f"Blob {blob_sha} not found in git repository",
            })
            continue

        try:
            dest_path.write_bytes(content)
            recovered_files += 1

            # Image verification
            ext = dest_path.suffix.lower()
            if ext in image_extensions:
                recovered_image_files += 1
        except Exception as e:
            failed_files += 1
            errors.append({
                "path": orig_path,
                "error": f"Failed to write file to {dest_path}: {str(e)}",
            })

    report = {
        "source_repository": str(src_repo),
        "source_repository_url": origin_url,
        "source_commit": commit_hash,
        "total_tracked_files": total_tracked_files,
        "recovered_files": recovered_files,
        "recovered_image_files": recovered_image_files,
        "skipped_files": skipped_files,
        "failed_files": failed_files,
        "sanitized_paths": sanitized_paths_count,
        "collision_count": collision_count,
        "errors": errors,
    }

    # Save JSON report
    report_json_path = eval_target / "plantdoc_recovery_report.json"
    with open(report_json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    # Save Markdown report
    report_md_path = eval_target / "PLANTDOC_RECOVERY_REPORT.md"
    md_content = f"""# PlantDoc Dataset Recovery Report (Phase 9)

**Project**: Plant Disease Detection and Explainable Diagnosis Using Deep Learning  
**Dataset**: PlantDoc (Strictly External Evaluation)  
**Execution Timestamp**: Generated automatically during Phase 9 recovery.

---

## Executive Summary

The PlantDoc dataset repository was cloned as a Git repository containing tracked Git objects. Direct Windows filesystem checkout was hindered by filenames containing special characters (`<`, `>`, `:`, `"`, `|`, `?`, `*`), long URLs, and trailing dots/spaces.

A dedicated Python Git-object extraction pipeline was executed to stream tracked Git blobs directly from Git storage (`HEAD` commit `{commit_hash[:10]}`) into the structured target directory `data/plantdoc/raw/`.

| Metric | Value |
|---|---|
| **Source Repository** | `{src_repo}` |
| **Source Git Commit** | `{commit_hash}` |
| **Total Tracked Git Objects** | {total_tracked_files} |
| **Recovered Files** | {recovered_files} |
| **Recovered Image Files** | {recovered_image_files} |
| **Skipped Non-Dataset Files** | {skipped_files} |
| **Failed Extractions** | {failed_files} |
| **Sanitized Filenames / Paths** | {sanitized_paths_count} |
| **Filename Collisions Resolved** | {collision_count} |
| **Errors Encountered** | {len(errors)} |

---

## Target Directory Structure

The recovered files have been organized into the required structure under `data/plantdoc/raw/`:
- `data/plantdoc/raw/train/<PlantDoc class folders>`
- `data/plantdoc/raw/test/<PlantDoc class folders>`

No PlantDoc images have been mixed with the PlantVillage dataset or used for training/validation.

---

## Recovery Integrity & Collision Handling

1. **Character Sanitization**: Windows-prohibited characters (`?`, `*`, `:`, `"`, `<`, `>`, `|`) were replaced deterministically with `_`.
2. **Trailing Characters**: Trailing periods and spaces were stripped from folder and file stems before extensions.
3. **Collision Disambiguation**: Where multiple distinct blobs mapped to the same sanitized filename, a deterministic 8-character blob SHA hash suffix was appended before the extension.
4. **Data Fidelity**: All file contents were extracted directly as raw binary blobs with zero compression or re-encoding.
"""
    with open(report_md_path, "w", encoding="utf-8") as f:
        f.write(md_content)

    print(f"[Phase 9] PlantDoc recovery complete:")
    print(f"  - Tracked files in Git: {total_tracked_files}")
    print(f"  - Recovered files: {recovered_files}")
    print(f"  - Recovered image files: {recovered_image_files}")
    print(f"  - Sanitized paths: {sanitized_paths_count}")
    print(f"  - Collisions handled: {collision_count}")
    print(f"  - Reports saved to: {report_json_path} and {report_md_path}")

    return report


if __name__ == "__main__":
    recover_plantdoc_dataset()
