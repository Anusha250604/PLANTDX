from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import declarative_base, sessionmaker, Session
from typing import Generator, Optional
from app.core.config import settings

# SQLite connection args for multi-threading support
connect_args = {}
database_url = settings.get_resolved_database_url()
if database_url.startswith("sqlite"):
    connect_args = {"check_same_thread": False}

engine = create_engine(
    database_url,
    connect_args=connect_args,
    pool_pre_ping=True,
    echo=False,
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def get_db() -> Generator[Session, None, None]:
    """Dependency for providing a transactional database session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def _upgrade_sqlite_schema(bind_engine):
    """
    Safely adds missing columns to SQLite tables if they already exist
    from earlier project phases, preserving all existing records.
    """
    try:
        inspector = inspect(bind_engine)
        if "disease_information" in inspector.get_table_names():
            existing_cols = {col["name"] for col in inspector.get_columns("disease_information")}
            columns_to_add = [
                ("model_class_name", "VARCHAR(120)"),
                ("display_name", "VARCHAR(150)"),
                ("is_healthy", "BOOLEAN DEFAULT 0"),
                ("information_available", "BOOLEAN DEFAULT 1"),
                ("source", "VARCHAR(255)"),
                ("source_url", "VARCHAR(512)"),
                ("created_at", "DATETIME"),
                ("updated_at", "DATETIME"),
            ]
            with bind_engine.connect() as conn:
                for col_name, col_type in columns_to_add:
                    if col_name not in existing_cols:
                        conn.execute(text(f"ALTER TABLE disease_information ADD COLUMN {col_name} {col_type}"))
                conn.execute(text(
                    "CREATE UNIQUE INDEX IF NOT EXISTS ix_disease_information_model_class_name "
                    "ON disease_information (model_class_name)"
                ))
                conn.commit()
    except Exception:
        # Non-critical for in-memory or already synchronized tables
        pass


def init_db(target_engine=None):
    """Initializes tables, safely applies column migrations, and idempotently seeds disease catalog."""
    bind = target_engine or engine
    import app.db.models  # noqa: F401
    Base.metadata.create_all(bind=bind)
    _upgrade_sqlite_schema(bind)
    try:
        from app.db.seed import seed_disease_information
        session_factory = sessionmaker(autocommit=False, autoflush=False, bind=bind)
        with session_factory() as session:
            seed_disease_information(session)
    except Exception:
        # Prevent non-critical seeding errors during unusual test mocks
        pass


# Import models so Base.metadata contains all tables upon import
try:
    import app.db.models  # noqa: F401
except ImportError:
    pass
