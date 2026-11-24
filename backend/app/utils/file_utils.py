import os
import uuid
from pathlib import Path
from fastapi import UploadFile, HTTPException, status
from app.core.config import settings
from app.utils.image_utils import validate_image_file


ALLOWED_MIME_TYPES = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/webp",
    "image/pjpeg",
    "image/x-png",
    "application/octet-stream",  # Fallback allowed, content integrity verified by PIL
}


def sanitize_client_filename(client_filename: str) -> str:
    """
    Sanitizes user-supplied filename by stripping path traversal sequences
    and directory components.
    """
    if not client_filename:
        return "unnamed_upload.jpg"
    # Strip both Windows and POSIX separators
    clean_name = os.path.basename(client_filename.replace("\\", "/"))
    # Remove any remaining dangerous characters or traversal prefixes
    clean_name = clean_name.replace("..", "").strip()
    return clean_name or "unnamed_upload.jpg"


def is_safe_path(base_dir: Path, target_path: Path) -> bool:
    """
    Verifies that target_path strictly resolves within base_dir,
    preventing directory traversal attacks.
    """
    try:
        resolved_base = base_dir.resolve()
        resolved_target = target_path.resolve()
        return resolved_target.is_relative_to(resolved_base)
    except Exception:
        return False


def ensure_directory(path: Path) -> Path:
    """Ensure that the given directory exists, creating if necessary."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def generate_safe_filename(original_filename: str) -> str:
    """Generate a sanitized, unique filename preserving extension."""
    ext = Path(original_filename).suffix.lower()
    if ext not in settings.ALLOWED_EXTENSIONS:
        ext = ".jpg"
    unique_id = uuid.uuid4().hex[:12]
    return f"img_{unique_id}{ext}"


async def validate_and_save_upload(
    file: UploadFile,
    destination_dir: Path,
) -> tuple[str, Path, int]:
    """
    Validates uploaded file:
    1. Checks filename and allowed extensions (.jpg, .jpeg, .png, .webp).
    2. Enforces allowed MIME types if present.
    3. Streams file to disk and enforces MAX_UPLOAD_SIZE_MB limit (413 if exceeded).
    4. Rejects empty uploads (400).
    5. Validates actual image content and format using PIL verification (400 if corrupted/invalid).
    
    Returns: (safe_filename, saved_file_path, file_size_bytes)
    """
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file must have a valid filename.",
        )

    # Check MIME content-type if provided
    if file.content_type:
        content_type_clean = file.content_type.lower().split(";")[0].strip()
        if content_type_clean not in ALLOWED_MIME_TYPES:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unsupported MIME type '{file.content_type}'. Allowed types: image/jpeg, image/png, image/webp.",
            )

    ext = Path(file.filename).suffix.lower()
    if ext not in settings.ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file format '{ext}'. Allowed extensions: {', '.join(settings.ALLOWED_EXTENSIONS)}",
        )

    ensure_directory(destination_dir)
    safe_filename = generate_safe_filename(file.filename)
    target_path = destination_dir / safe_filename

    max_bytes = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024
    total_bytes = 0

    try:
        with open(target_path, "wb") as buffer:
            while chunk := await file.read(1024 * 64):
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    buffer.close()
                    if target_path.exists():
                        target_path.unlink()
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail=f"File exceeds maximum allowed size of {settings.MAX_UPLOAD_SIZE_MB}MB.",
                    )
                buffer.write(chunk)
    except HTTPException:
        raise
    except Exception as e:
        if target_path.exists():
            target_path.unlink()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to save uploaded file: {str(e)}",
        )

    if total_bytes == 0:
        if target_path.exists():
            target_path.unlink()
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The uploaded file is empty.",
        )

    # Validate image content integrity
    try:
        pil_img = validate_image_file(target_path)
    except HTTPException:
        if target_path.exists():
            target_path.unlink()
        raise
    except Exception as e:
        if target_path.exists():
            target_path.unlink()
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"The uploaded file is not a valid or readable image. Error: {str(e)}",
        )

    return safe_filename, target_path, total_bytes, pil_img

