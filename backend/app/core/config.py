import os
from pathlib import Path
from typing import List, Union, Optional, Any
from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    APP_NAME: str = "Plant Disease Detection API"
    APP_ENV: str = "development"
    DEBUG: bool = True
    ENABLE_DOCS: Optional[bool] = None
    VERSION: str = "1.0.0"
    API_V1_STR: str = "/api/v1"

    # Base directory for the backend and project root
    BASE_DIR: Path = Path(__file__).resolve().parent.parent.parent
    PROJECT_ROOT: Path = BASE_DIR.parent

    # Database
    DATABASE_URL: str = "sqlite:///./plant_disease.db"

    # ML Model Artifacts (EfficientNet-B0 transfer learning baseline)
    MODEL_PATH: str = "artifacts/efficientnet_b0.keras"
    MODEL_INPUT_SIZE: int = 224
    IMAGE_SIZE: int = 224
    CLASS_NAMES_PATH: str = "artifacts/class_names.json"
    MODEL_METADATA_PATH: str = "artifacts/efficientnet_b0_metadata.json"
    TARGET_CONV_LAYER: str = "top_conv"

    # Inference & Prediction Thresholds
    CONFIDENCE_THRESHOLD: float = 0.50
    TOP_K: int = 3

    # Uploads & Outputs
    UPLOAD_DIR: str = "./uploads"
    OUTPUT_DIR: str = "./outputs"
    MAX_UPLOAD_SIZE_MB: int = 10
    ALLOWED_EXTENSIONS: List[str] = [".jpg", ".jpeg", ".png", ".webp"]

    # CORS Allowed Origins
    ALLOWED_ORIGINS: Union[str, List[str]] = [
        "http://localhost:5173",
        "http://localhost:3000",
        "http://127.0.0.1:5173",
    ]

    LOG_LEVEL: str = "INFO"

    @field_validator("DEBUG", mode="before")
    @classmethod
    def parse_debug_value(cls, v: Any) -> Any:
        """
        Safely parses DEBUG values to support standard booleans and common logging-level strings
        (e.g. 'DEBUG', 'WARN', 'INFO') without crashing startup when host environments define
        DEBUG as a logging level.
        """
        if isinstance(v, bool):
            return v
        if isinstance(v, (int, float)):
            if v == 1:
                return True
            elif v == 0:
                return False
            raise ValueError(f"Invalid numeric boolean value for DEBUG: {v}")
        if isinstance(v, str):
            v_clean = v.strip().lower()
            if v_clean in ("true", "1", "yes", "t", "y", "on"):
                return True
            if v_clean in ("false", "0", "no", "f", "n", "off"):
                return False
            if v_clean in ("debug", "trace"):
                return True
            if v_clean in ("warn", "warning", "info", "error", "critical"):
                return False
            raise ValueError(
                f"Invalid DEBUG configuration value: {v!r}. "
                "Must be a valid boolean (true/false) or recognized logging level string "
                "(debug/trace/info/warn/warning/error/critical)."
            )
        raise ValueError(f"Unsupported type for DEBUG: {type(v).__name__}")

    @field_validator("ALLOWED_ORIGINS", mode="before")
    @classmethod
    def assemble_allowed_origins(cls, v: Union[str, List[str]]) -> List[str]:
        if isinstance(v, str) and not v.startswith("["):
            return [i.strip() for i in v.split(",") if i.strip()]
        elif isinstance(v, list):
            return v
        return ["http://localhost:5173", "http://localhost:3000"]

    def get_resolved_database_url(self) -> str:
        """
        Resolves the database URL so that relative SQLite paths (e.g. 'sqlite:///./plant_disease.db')
        are consistently anchored to the project root canonical database, regardless of whether
        the process was launched from the repository root or the backend/ directory.
        """
        if not self.DATABASE_URL or not self.DATABASE_URL.startswith("sqlite"):
            return self.DATABASE_URL

        # Preserve in-memory databases untouched
        if self.DATABASE_URL in ("sqlite://", "sqlite:///:memory:"):
            return self.DATABASE_URL

        try:
            from sqlalchemy.engine.url import make_url

            parsed = make_url(self.DATABASE_URL)
            if parsed.database and parsed.database != ":memory:":
                db_str = str(parsed.database)
                is_abs = Path(db_str).is_absolute() or db_str.startswith("/") or db_str.startswith("\\")
                if not is_abs:
                    resolved = self.get_resolved_path(parsed.database)
                    return parsed.set(database=resolved.as_posix()).render_as_string(hide_password=False)
            return self.DATABASE_URL
        except Exception:
            return self.DATABASE_URL

    @model_validator(mode="after")
    def post_process_settings(self) -> "Settings":
        """
        Production hardening and path normalization:
        1. If APP_ENV is 'production', explicitly force DEBUG=False unless explicitly configured otherwise.
        2. Anchor relative SQLite paths to the canonical project database.
        """
        if self.APP_ENV.lower() == "production":
            self.DEBUG = False

        self.DATABASE_URL = self.get_resolved_database_url()
        return self

    def get_resolved_path(self, relative_or_absolute_path: str) -> Path:
        """
        Resolves path flexibly:
        1. If absolute, return directly.
        2. If path exists relative to PROJECT_ROOT, return that.
        3. If path exists relative to BASE_DIR, return that.
        4. Otherwise, default to PROJECT_ROOT for artifact paths, and BASE_DIR for local storage.
        """
        p = Path(relative_or_absolute_path)
        if p.is_absolute():
            return p

        # Check project root first (e.g. artifacts/efficientnet_b0.keras)
        proj_candidate = (self.PROJECT_ROOT / p).resolve()
        if proj_candidate.exists():
            return proj_candidate

        # Check backend base dir (e.g. uploads/, outputs/, plant_disease.db)
        base_candidate = (self.BASE_DIR / p).resolve()
        if base_candidate.exists():
            return base_candidate

        # Fallback based on path prefix
        p_str = str(relative_or_absolute_path).replace("\\", "/")
        if p_str.startswith("artifacts") or "artifacts" in p_str:
            return proj_candidate
        return base_candidate


settings = Settings()
