"""
Focused Unit Tests for Phase 2.1A Configuration Stabilization:
1. DEBUG Environment Variable Collision Handling (Booleans, Logging Levels, Invalid Values).
2. Database Path Consistency (Anchoring relative SQLite paths to canonical project root DB).
3. Preservation of existing databases and in-memory/external URL integrity.
"""

import os
import sqlite3
import pytest
from pathlib import Path
from pydantic import ValidationError

from app.core.config import Settings
from app.db.database import engine, get_db


def test_debug_valid_booleans():
    """Verify that standard boolean types and representations evaluate correctly."""
    # Native booleans
    assert Settings(DEBUG=True).DEBUG is True
    assert Settings(DEBUG=False).DEBUG is False

    # Numeric representations
    assert Settings(DEBUG=1).DEBUG is True
    assert Settings(DEBUG=0).DEBUG is False

    # String representations
    assert Settings(DEBUG="true").DEBUG is True
    assert Settings(DEBUG="True").DEBUG is True
    assert Settings(DEBUG="TRUE").DEBUG is True
    assert Settings(DEBUG="  true  ").DEBUG is True
    assert Settings(DEBUG="1").DEBUG is True
    assert Settings(DEBUG="yes").DEBUG is True
    assert Settings(DEBUG="on").DEBUG is True
    assert Settings(DEBUG="t").DEBUG is True
    assert Settings(DEBUG="y").DEBUG is True

    assert Settings(DEBUG="false").DEBUG is False
    assert Settings(DEBUG="False").DEBUG is False
    assert Settings(DEBUG="FALSE").DEBUG is False
    assert Settings(DEBUG="  false  ").DEBUG is False
    assert Settings(DEBUG="0").DEBUG is False
    assert Settings(DEBUG="no").DEBUG is False
    assert Settings(DEBUG="off").DEBUG is False
    assert Settings(DEBUG="f").DEBUG is False
    assert Settings(DEBUG="n").DEBUG is False


def test_debug_logging_level_strings():
    """
    Verify that host environment variables setting DEBUG to logging-level strings
    (e.g., DEBUG=WARN, DEBUG=INFO, DEBUG=DEBUG) are handled safely without crashing.
    """
    # Debug / Trace log levels -> DEBUG is True
    assert Settings(DEBUG="DEBUG").DEBUG is True
    assert Settings(DEBUG="debug").DEBUG is True
    assert Settings(DEBUG="Debug").DEBUG is True
    assert Settings(DEBUG="  DEBUG  ").DEBUG is True
    assert Settings(DEBUG="trace").DEBUG is True
    assert Settings(DEBUG="TRACE").DEBUG is True

    # Reduced / production log levels -> DEBUG is False
    assert Settings(DEBUG="WARN").DEBUG is False
    assert Settings(DEBUG="warn").DEBUG is False
    assert Settings(DEBUG="warning").DEBUG is False
    assert Settings(DEBUG="WARNING").DEBUG is False
    assert Settings(DEBUG="INFO").DEBUG is False
    assert Settings(DEBUG="info").DEBUG is False
    assert Settings(DEBUG="ERROR").DEBUG is False
    assert Settings(DEBUG="error").DEBUG is False
    assert Settings(DEBUG="CRITICAL").DEBUG is False
    assert Settings(DEBUG="critical").DEBUG is False


def test_debug_invalid_values_raise_validation_error():
    """
    Verify that arbitrary invalid strings or unsupported types do not silently pass,
    preventing misconfiguration in production.
    """
    invalid_cases = [
        "banana",
        "foobar",
        "prod",
        "development",
        "2",
        "-1",
        "null",
        "None",
        2,
        -1,
        100,
        [1, 2],
        {"debug": True},
    ]
    for invalid_val in invalid_cases:
        with pytest.raises((ValidationError, ValueError)):
            Settings(DEBUG=invalid_val)


def test_production_mode_forces_debug_false():
    """Verify that APP_ENV='production' explicitly hardens DEBUG to False."""
    prod_settings_bool = Settings(APP_ENV="production", DEBUG=True)
    assert prod_settings_bool.DEBUG is False

    prod_settings_str = Settings(APP_ENV="production", DEBUG="DEBUG")
    assert prod_settings_str.DEBUG is False


def test_database_path_consistency_from_root_and_backend():
    """
    Verify that relative SQLite database URLs resolve to the exact same canonical
    database file whether executed from project root or backend/ directory.
    """
    original_cwd = os.getcwd()
    try:
        # 1. From current directory (root)
        s_root = Settings(DATABASE_URL="sqlite:///./plant_disease.db")
        resolved_root = s_root.get_resolved_database_url()
        assert "plant_disease.db" in resolved_root
        p_root = Path(s_root.get_resolved_path("plant_disease.db"))
        assert p_root.is_absolute()
        assert p_root.name == "plant_disease.db"

        # 2. From backend directory
        backend_dir = s_root.BASE_DIR
        os.chdir(str(backend_dir))
        s_backend = Settings(DATABASE_URL="sqlite:///./plant_disease.db")
        resolved_backend = s_backend.get_resolved_database_url()
        p_backend = Path(s_backend.get_resolved_path("plant_disease.db"))
        assert p_backend.is_absolute()
        assert p_backend.name == "plant_disease.db"

        # Verify exact path equality between both launch directories
        assert resolved_root == resolved_backend
        assert p_root.resolve() == p_backend.resolve()

        # Verify historical DB contents when local snapshot exists (read-only)
        if p_root.exists():
            uri = f"file:{p_root.resolve().as_posix()}?mode=ro"
            conn = sqlite3.connect(uri, uri=True)
            cur = conn.cursor()
            cur.execute("SELECT COUNT(*) FROM predictions")
            assert cur.fetchone()[0] >= 91
            cur.execute("SELECT COUNT(*) FROM disease_information")
            assert cur.fetchone()[0] == 38
            conn.close()

    finally:
        os.chdir(original_cwd)


_snapshot_settings = Settings()
_has_local_db_snapshots = (
    (_snapshot_settings.PROJECT_ROOT / "plant_disease.db").exists()
    and (_snapshot_settings.BASE_DIR / "plant_disease.db").exists()
)


@pytest.mark.skipif(
    not _has_local_db_snapshots,
    reason="Local historical SQLite database snapshots are excluded from Git in CI",
)
def test_both_database_files_preserved():
    """
    Verify that neither local historical database snapshot was overwritten or deleted.
    Root: plant_disease.db (>= 91 historical predictions preserved, 38 diseases)
    Backend: backend/plant_disease.db (7 predictions, 22 diseases)
    """
    s = Settings()
    root_db = s.PROJECT_ROOT / "plant_disease.db"
    backend_db = s.BASE_DIR / "plant_disease.db"

    assert root_db.exists(), "Root database must be preserved"
    assert backend_db.exists(), "Backend database must be preserved"

    with sqlite3.connect(f"file:{root_db.resolve().as_posix()}?mode=ro", uri=True) as conn:
        cur = conn.cursor()
        cur.execute("SELECT COUNT(*) FROM predictions")
        assert cur.fetchone()[0] >= 91
        cur.execute("SELECT COUNT(*) FROM disease_information")
        assert cur.fetchone()[0] == 38

    with sqlite3.connect(f"file:{backend_db.resolve().as_posix()}?mode=ro", uri=True) as conn:
        cur = conn.cursor()
        cur.execute("SELECT COUNT(*) FROM predictions")
        assert cur.fetchone()[0] == 7
        cur.execute("SELECT COUNT(*) FROM disease_information")
        assert cur.fetchone()[0] == 22


def test_isolated_database_initialization_and_persistence(tmp_path):
    """
    Verify SQLite schema initialization, required tables, 38-class catalog seeding,
    and prediction persistence/cascade behavior in an isolated temporary database.
    """
    from sqlalchemy import create_engine, inspect
    from sqlalchemy.orm import sessionmaker
    from app.db.database import init_db
    from app.db.models import Prediction, PredictionDetail, DiseaseInformation

    temp_db = tmp_path / "ci_verification.db"
    temp_engine = create_engine(
        f"sqlite:///{temp_db.as_posix()}",
        connect_args={"check_same_thread": False},
    )
    try:
        init_db(target_engine=temp_engine)
        inspector = inspect(temp_engine)
        tables = set(inspector.get_table_names())
        assert {"users", "predictions", "prediction_details", "disease_information"}.issubset(tables)

        session_factory = sessionmaker(autocommit=False, autoflush=False, bind=temp_engine)
        with session_factory() as session:
            assert session.query(DiseaseInformation).count() == 38
            pred = Prediction(
                original_filename="ci_sample.png",
                image_path="uploads/ci_sample.png",
                predicted_class="Tomato___Early_blight",
                plant_name="Tomato",
                disease_name="Early Blight",
                status="Diseased",
                confidence=0.95,
            )
            session.add(pred)
            session.flush()
            session.add(
                PredictionDetail(
                    prediction_id=pred.id,
                    top_predictions_json="[]",
                    gradcam_path=None,
                )
            )
            session.commit()
            assert session.query(Prediction).count() == 1
            session.delete(pred)
            session.commit()
            assert session.query(Prediction).count() == 0
            assert session.query(PredictionDetail).count() == 0
    finally:
        temp_engine.dispose()


def test_in_memory_and_external_database_urls_preserved():
    """Verify that in-memory SQLite URLs and non-SQLite URLs are not altered."""
    s_mem1 = Settings(DATABASE_URL="sqlite:///:memory:")
    assert s_mem1.DATABASE_URL == "sqlite:///:memory:"

    s_mem2 = Settings(DATABASE_URL="sqlite://")
    assert s_mem2.DATABASE_URL == "sqlite://"

    pg_url = "postgresql://user:secret@localhost:5432/plantdx_db"
    s_pg = Settings(DATABASE_URL=pg_url)
    assert s_pg.DATABASE_URL == pg_url

    docker_abs_url = "sqlite:////app/data/plant_disease.db"
    s_docker = Settings(DATABASE_URL=docker_abs_url)
    assert s_docker.DATABASE_URL == docker_abs_url

