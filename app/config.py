"""Application settings. Everything is overridable with ACI_* environment variables."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="ACI_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Arabic Call Intelligence Platform"
    version: str = "0.1.0"
    environment: str = "dev"

    # --- storage ---------------------------------------------------------
    data_dir: Path = Path("data")
    max_upload_mb: float = 25.0
    max_duration_seconds: float = 1800.0  # 30 minutes
    allowed_extensions: tuple[str, ...] = ("wav", "mp3", "m4a", "flac")

    # --- audio -----------------------------------------------------------
    target_sample_rate: int = 16000
    ffmpeg_binary: str = "ffmpeg"
    ffprobe_binary: str = "ffprobe"

    # --- ASR -------------------------------------------------------------
    asr_backend: str = "faster-whisper"
    asr_model: str = "small"
    asr_device: str = "cpu"
    asr_compute_type: str = "int8"
    asr_beam_size: int = 5
    asr_language: str = "ar"
    asr_model_dir: Path | None = None
    asr_cpu_threads: int = 0  # 0 = let ctranslate2 decide

    # --- diarization -----------------------------------------------------
    diarization_enabled: bool = False
    diarization_model: str = "pyannote/speaker-diarization-3.1"
    hf_token: str | None = None

    # --- optional LLM interpretation layer -------------------------------
    llm_provider: str = "none"  # none | openai-compatible
    llm_base_url: str = "https://api.openai.com/v1"
    llm_api_key: str | None = None
    llm_model: str = "gpt-4o-mini"
    llm_timeout_seconds: float = 45.0

    # --- jobs / server ---------------------------------------------------
    max_concurrent_jobs: int = 1
    job_timeout_seconds: float = 1800.0
    cors_origins: str = "*"

    # --- logging ---------------------------------------------------------
    log_level: str = "INFO"
    log_json: bool = True

    @field_validator("allowed_extensions", mode="before")
    @classmethod
    def _split_extensions(cls, value):
        if isinstance(value, str):
            return tuple(p.strip().lower().lstrip(".") for p in value.split(",") if p.strip())
        return tuple(str(p).lower().lstrip(".") for p in value)

    @field_validator("data_dir", mode="after")
    @classmethod
    def _expand(cls, value: Path) -> Path:
        return value.expanduser()

    @property
    def max_upload_bytes(self) -> int:
        return int(self.max_upload_mb * 1024 * 1024)

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def llm_enabled(self) -> bool:
        return self.llm_provider != "none" and bool(self.llm_api_key)


@lru_cache
def get_settings() -> Settings:
    return Settings()
