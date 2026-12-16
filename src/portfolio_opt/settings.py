"""Application settings loaded from environment."""

from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="", case_sensitive=False)

    app_name: str = "portfolio-opt"
    environment: str = "development"
    docs_enabled: bool = True
    log_level: str = "INFO"

    max_upload_bytes: int = Field(default=5 * 1024 * 1024, ge=1)
    max_rows: int = Field(default=5000, ge=1)
    max_assets: int = Field(default=200, ge=2)
    max_missing_ratio: float = Field(default=0.05, ge=0.0, le=1.0)
    solver_timeout_seconds: float = Field(default=5.0, gt=0.0)

    rate_limit_requests: int = Field(default=60, ge=1)
    rate_limit_window_seconds: int = Field(default=60, ge=1)
    max_concurrent_optimizations: int = Field(default=2, ge=1)

    api_key: str | None = None
