import os
import sys
import shutil
import tempfile
from pathlib import Path
import pytest

# Ensure project root and backend are in sys.path
backend_dir = Path(__file__).resolve().parent.parent
project_root = backend_dir.parent
for p in [str(project_root), str(backend_dir)]:
    if p not in sys.path:
        sys.path.insert(0, p)

# ==============================================================================
# Isolated Test Environment Setup:
# 1. Database Isolation: Set DATABASE_URL to an isolated temporary SQLite file
#    BEFORE importing any application modules or initializing SQLAlchemy engines.
#    This strictly isolates test execution from the host database (plant_disease.db)
#    and preserves all 91 historical production/development records.
# 2. Keras/TensorFlow Isolation: Set KERAS_HOME to an isolated, verified-writable
#    directory BEFORE any ML or application modules initialize.
# ==============================================================================
_temp_test_dir = tempfile.mkdtemp(prefix="plantdx_isolated_test_")
_temp_test_db = Path(_temp_test_dir) / "isolated_test_plant_disease.db"
os.environ["DATABASE_URL"] = f"sqlite:///{_temp_test_db}"


def _is_dir_writable(path: Path) -> bool:
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / f".write_probe_{os.getpid()}"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        return True
    except (OSError, PermissionError):
        return False


_existing_keras_home = os.environ.get("KERAS_HOME")
if not _existing_keras_home or not _is_dir_writable(Path(_existing_keras_home)):
    _temp_keras_dir = Path(_temp_test_dir) / ".keras"
    _temp_keras_dir.mkdir(parents=True, exist_ok=True)
    os.environ["KERAS_HOME"] = str(_temp_keras_dir)

import app.db.database as db_module
from app.db.database import init_db
from app.db.seed import seed_disease_information


@pytest.fixture(scope="session", autouse=True)
def isolated_test_database():
    """
    Session-wide fixture that initializes the isolated temporary database
    and seeds the standard 38-class disease information catalogue.
    Cleans up the temporary database and directory on session completion.
    """
    # Initialize schema and seed data into isolated database
    init_db()
    with db_module.SessionLocal() as session:
        seed_disease_information(session)

    yield {
        "engine": db_module.engine,
        "SessionLocal": db_module.SessionLocal,
        "db_path": _temp_test_db,
    }

    # Teardown: close engine connections and remove temporary directory
    db_module.engine.dispose()
    try:
        if _temp_test_db.exists():
            _temp_test_db.unlink()
        if Path(_temp_test_dir).exists():
            shutil.rmtree(_temp_test_dir, ignore_errors=True)
    except Exception:
        pass
