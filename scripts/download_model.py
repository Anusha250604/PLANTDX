#!/usr/bin/env python3
"""
PlantDx Production Model Downloader
-----------------------------------
Automated, secure utility to retrieve the authoritative EfficientNet-B0 model
artifact from GitHub Releases, verify its SHA-256 cryptographic checksum, and
install it into the designated artifacts directory.

Standard library only. Multi-platform (Windows, Linux, macOS).
"""

import os
import sys
import argparse
import hashlib
import tempfile
import shutil
import json
import urllib.request
import urllib.error
from pathlib import Path
from typing import Optional, Tuple

# Authoritative Model Specifications
DEFAULT_REPO = "Anusha250604/PLANTDX"
ASSET_FILENAME = "efficientnet_b0.keras"
EXPECTED_SHA256 = "e3aea36ff33483cda579d62d2619f9e2908cebe74fbb824decf54e22a7ab8353"
EXPECTED_BYTE_SIZE = 28_363_901  # ~27.05 MiB (28.36 MB decimal)


def compute_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Computes SHA-256 digest of a local file in memory-efficient chunks."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest().lower()


def sanitize_error(message: str, token: Optional[str]) -> str:
    """Removes sensitive authorization tokens from error messages and tracebacks."""
    if token and len(token) >= 4:
        return message.replace(token, "[REDACTED]")
    return message


def resolve_project_root() -> Path:
    """Resolves project root directory relative to this script."""
    return Path(__file__).resolve().parent.parent


def get_auth_token(cli_token: Optional[str]) -> Optional[str]:
    """Retrieves GitHub token from CLI arguments or environment variables."""
    if cli_token and cli_token.strip():
        return cli_token.strip()
    return os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN") or None


def download_stream(
    url: str,
    headers: dict,
    temp_dest: Path,
    token: Optional[str] = None
) -> Tuple[int, str]:
    """
    Streams binary data from URL to a temporary destination while calculating SHA-256.
    Returns (bytes_written, sha256_hexdigest).
    """
    req = urllib.request.Request(url, headers=headers)
    hasher = hashlib.sha256()
    bytes_written = 0

    try:
        with urllib.request.urlopen(req, timeout=120) as response, open(temp_dest, "wb") as out_file:
            content_length = response.headers.get("Content-Length")
            total_expected = int(content_length) if content_length and content_length.isdigit() else None

            chunk_size = 512 * 1024  # 512 KB
            while True:
                chunk = response.read(chunk_size)
                if not chunk:
                    break
                out_file.write(chunk)
                hasher.update(chunk)
                bytes_written += len(chunk)

                if total_expected:
                    percent = (bytes_written / total_expected) * 100
                    mb_done = bytes_written / (1024 * 1024)
                    mb_total = total_expected / (1024 * 1024)
                    sys.stdout.write(f"\r[DOWNLOAD] {mb_done:.1f} MB / {mb_total:.1f} MB ({percent:.1f}%)")
                    sys.stdout.flush()
                else:
                    mb_done = bytes_written / (1024 * 1024)
                    sys.stdout.write(f"\r[DOWNLOAD] {mb_done:.1f} MB downloaded...")
                    sys.stdout.flush()

        sys.stdout.write("\n")
        return bytes_written, hasher.hexdigest().lower()

    except urllib.error.HTTPError as e:
        sys.stdout.write("\n")
        raise e
    except Exception as e:
        sys.stdout.write("\n")
        safe_msg = sanitize_error(str(e), token)
        raise RuntimeError(f"Network error during download: {safe_msg}") from None


def download_model_asset(
    tag: str,
    output_path: Path,
    repo: str = DEFAULT_REPO,
    force: bool = False,
    cli_token: Optional[str] = None
) -> int:
    """
    Orchestrates release resolution, temporary downloading, checksum verification,
    and atomic placement. Returns 0 on success, non-zero on failure.
    """
    project_root = resolve_project_root()
    dest = output_path if output_path.is_absolute() else (project_root / output_path)
    dest_dir = dest.parent

    # 1. Check existing destination file
    if dest.exists():
        current_sha256 = compute_sha256(dest)
        if current_sha256 == EXPECTED_SHA256:
            print(f"[INFO] Authoritative model already exists at: {dest}")
            print(f"[INFO] Verified SHA-256 checksum: {current_sha256}")
            print("[INFO] Model artifact is intact and ready for inference. Use --force to re-download.")
            return 0
        elif not force:
            print(f"[ERROR] Existing file found at '{dest}' with different checksum ({current_sha256}).")
            print("[ERROR] Refusing to overwrite existing file without --force flag.")
            return 1
        else:
            print(f"[WARN] Existing model file at '{dest}' will be replaced (--force enabled).")

    dest_dir.mkdir(parents=True, exist_ok=True)

    token = get_auth_token(cli_token)
    auth_mode = "Authenticated (Token provided)" if token else "Unauthenticated (Public access)"
    print(f"[INFO] Target Repository: {repo}")
    print(f"[INFO] Release Tag:       {tag}")
    print(f"[INFO] Target Asset:      {ASSET_FILENAME}")
    print(f"[INFO] Destination:       {dest}")
    print(f"[INFO] Access Mode:       {auth_mode}")

    # Temporary download file in the destination folder to ensure atomic move on same filesystem
    temp_prefix = f".tmp_{ASSET_FILENAME}_"
    with tempfile.NamedTemporaryFile(prefix=temp_prefix, dir=dest_dir, delete=False) as tf:
        temp_dest = Path(tf.name)

    try:
        download_url = None
        headers = {"User-Agent": "PlantDx-Model-Downloader"}

        # Attempt 1: For private repositories or token authentication, query GitHub Releases API
        if token:
            headers["Authorization"] = f"Bearer {token}"
            api_url = f"https://api.github.com/repos/{repo}/releases/tags/{tag}"
            try:
                print(f"[INFO] Querying GitHub Release API for tag '{tag}'...")
                api_req = urllib.request.Request(api_url, headers=headers)
                with urllib.request.urlopen(api_req, timeout=30) as api_resp:
                    release_data = json.loads(api_resp.read().decode("utf-8"))
                    assets = release_data.get("assets", [])
                    for a in assets:
                        if a.get("name") == ASSET_FILENAME:
                            # Use asset API download endpoint which respects Authorization header
                            download_url = a.get("url")
                            headers["Accept"] = "application/octet-stream"
                            break

                    if not download_url:
                        print(f"[ERROR] Release '{tag}' found, but asset '{ASSET_FILENAME}' was not attached.")
                        return 1
            except urllib.error.HTTPError as api_err:
                if api_err.code == 404:
                    print(f"[ERROR] Release tag '{tag}' was not found in repository '{repo}'.")
                    print("[HINT]  Ensure the release exists and your token has 'repo' read scope.")
                    return 1
                elif api_err.code in (401, 403):
                    print(f"[ERROR] Authentication failed (HTTP {api_err.code}). Please verify your GH_TOKEN.")
                    return 1
                else:
                    print(f"[WARN]  API query returned HTTP {api_err.code}. Falling back to direct asset URL...")

        # Fallback / Direct Browser URL (Default for public repositories)
        if not download_url:
            download_url = f"https://github.com/{repo}/releases/download/{tag}/{ASSET_FILENAME}"
            headers["Accept"] = "*/*"

        print(f"[INFO] Connecting to asset download endpoint...")
        bytes_written, computed_sha256 = download_stream(download_url, headers, temp_dest, token=token)

        # 2. Checksum Verification
        print(f"[INFO] Verifying SHA-256 cryptographic checksum...")
        if computed_sha256 != EXPECTED_SHA256:
            print("[ERROR] Cryptographic checksum mismatch!")
            print(f"        Expected: {EXPECTED_SHA256}")
            print(f"        Received: {computed_sha256}")
            print("[ERROR] Downloaded binary is corrupted or invalid. Installation aborted.")
            return 1

        # 3. Size Verification
        if bytes_written != EXPECTED_BYTE_SIZE:
            print(f"[WARN] Downloaded size ({bytes_written} bytes) differs from expected baseline ({EXPECTED_BYTE_SIZE} bytes).")

        # 4. Atomic installation into final destination
        shutil.move(str(temp_dest), str(dest))
        print(f"[SUCCESS] Checksum verified: {computed_sha256}")
        print(f"[SUCCESS] Model artifact installed successfully at: {dest}")
        print(f"[SUCCESS] EfficientNet-B0 inference and Docker builds are now ready.")
        return 0

    except urllib.error.HTTPError as http_err:
        if http_err.code == 404:
            print(f"[ERROR] HTTP 404 Not Found: Release tag '{tag}' or asset '{ASSET_FILENAME}' does not exist.")
            print("[HINT]  If the repository is private, set GH_TOKEN environment variable:")
            print("        Windows: $env:GH_TOKEN=\"your_token\"")
            print("        Linux:   export GH_TOKEN=\"your_token\"")
        elif http_err.code in (401, 403):
            print(f"[ERROR] HTTP {http_err.code}: Access denied. Token is invalid or lacks repository access.")
        else:
            print(f"[ERROR] HTTP request failed with status {http_err.code}: {http_err.reason}")
        return 1

    except Exception as exc:
        safe_msg = sanitize_error(str(exc), token)
        print(f"[ERROR] Download failed: {safe_msg}")
        return 1

    finally:
        # Guarantee partial or corrupted temporary files are never left behind
        if temp_dest.exists():
            try:
                temp_dest.unlink()
            except Exception:
                pass


def main():
    parser = argparse.ArgumentParser(
        description="PlantDx Model Downloader: Securely fetch and verify EfficientNet-B0 release weights.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Download from public release tag:
  python scripts/download_model.py --tag v1.0.0

  # Download from private repository using environment variable:
  $env:GH_TOKEN = "your_personal_access_token"
  python scripts/download_model.py --tag v1.0.0

  # Force replacement of existing model file:
  python scripts/download_model.py --tag v1.0.0 --force
"""
    )
    parser.add_argument(
        "--tag",
        type=str,
        required=True,
        help="GitHub Release tag (e.g., v1.0.0) where efficientnet_b0.keras is hosted."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/efficientnet_b0.keras"),
        help="Local destination file path (default: artifacts/efficientnet_b0.keras)."
    )
    parser.add_argument(
        "--repo",
        type=str,
        default=DEFAULT_REPO,
        help=f"Target GitHub repository (default: {DEFAULT_REPO})."
    )
    parser.add_argument(
        "--token",
        type=str,
        default=None,
        help="GitHub Personal Access Token for private repository access (prefer GH_TOKEN env var)."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing destination model artifact if present."
    )

    args = parser.parse_args()

    # Clean release tag (strip accidental leading 'refs/tags/')
    tag = args.tag.strip()
    if tag.startswith("refs/tags/"):
        tag = tag[len("refs/tags/"):]

    exit_code = download_model_asset(
        tag=tag,
        output_path=args.output,
        repo=args.repo.strip(),
        force=args.force,
        cli_token=args.token
    )
    sys.exit(exit_code)


if __name__ == "__main__":
    main()

