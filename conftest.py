import os
import sys
import tempfile
from pathlib import Path

# Ensure project root and backend are in sys.path for standalone pytest invocations
project_root = Path(__file__).resolve().parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

backend_dir = project_root / "backend"
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))


def _ensure_writable_keras_home() -> str:
    """
    Inspects and isolates KERAS_HOME before TensorFlow or Keras is imported.
    Ensures all test suites (including ml/tests) run with a verified-writable
    Keras directory, preventing sandbox PermissionError on C:\\Users\\hp\\.keras
    and avoiding pollution of the developer's user profile.
    """
    def _is_writable(path: Path) -> bool:
        try:
            path.mkdir(parents=True, exist_ok=True)
            probe = path / f".write_probe_{os.getpid()}"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink()
            return True
        except (OSError, PermissionError):
            return False

    existing = os.environ.get("KERAS_HOME")
    if existing and _is_writable(Path(existing)):
        return existing

    # Allocate an isolated writable test directory for Keras
    target = Path(tempfile.gettempdir()) / "plantdx_isolated_keras_test"
    if not _is_writable(target):
        target = Path(tempfile.mkdtemp(prefix="plantdx_keras_"))

    os.environ["KERAS_HOME"] = str(target)
    return str(target)


_ensure_writable_keras_home()

