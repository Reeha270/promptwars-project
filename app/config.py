"""Application configuration loaded securely from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings for ResQOrbit."""

    project_root: Path = PROJECT_ROOT
    data_dir: Path = PROJECT_ROOT / "data"
    samples_dir: Path = PROJECT_ROOT / "data" / "samples"
    models_dir: Path = PROJECT_ROOT / "data" / "models"
    uploads_dir: Path = PROJECT_ROOT / "data" / "uploads"
    outputs_dir: Path = PROJECT_ROOT / "data" / "outputs"
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "").strip()
    gemini_model: str = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
    detector_model_path: Path = Path(
        os.getenv("RESQORBIT_MODEL_PATH", str(PROJECT_ROOT / "data" / "models" / "detector.onnx"))
    )
    host: str = os.getenv("RESQORBIT_HOST", "127.0.0.1")
    port: int = int(os.getenv("RESQORBIT_PORT", "8000"))
    max_upload_bytes: int = int(os.getenv("RESQORBIT_MAX_UPLOAD_MB", "50")) * 1024 * 1024
    debug: bool = os.getenv("RESQORBIT_DEBUG", "false").lower() == "true"

    @property
    def gemini_configured(self) -> bool:
        """Return True only when a non-empty Gemini API key is present."""
        return bool(self.gemini_api_key)

    def ensure_directories(self) -> None:
        """Create required runtime directories if missing."""
        for directory in (
            self.data_dir,
            self.samples_dir,
            self.models_dir,
            self.uploads_dir,
            self.outputs_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


def get_settings() -> Settings:
    """Return current settings instance reading fresh environment overrides."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    raw_model_path = os.getenv(
        "RESQORBIT_MODEL_PATH", str(PROJECT_ROOT / "data" / "models" / "detector.onnx")
    )
    model_path = Path(raw_model_path)
    if not model_path.is_absolute():
        model_path = PROJECT_ROOT / model_path
    return Settings(
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL,
        detector_model_path=model_path,
        host=os.getenv("RESQORBIT_HOST", "127.0.0.1"),
        port=int(os.getenv("RESQORBIT_PORT", "8000")),
        max_upload_bytes=int(os.getenv("RESQORBIT_MAX_UPLOAD_MB", "50")) * 1024 * 1024,
        debug=os.getenv("RESQORBIT_DEBUG", "false").lower() == "true",
    )
