"""Centralized application settings via environment variables."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables.

    Environment variable names match field names in uppercase,
    e.g. ``MODEL_REPOSITORY``, ``TRITON_URL``.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    model_repository: str
    triton_url: str
    default_imgsz: int
    default_opset: int
    downloads_dir: str
    api_host: str
    api_port: int
    log_level: str
    max_batch_size: int


def get_settings() -> Settings:
    """Return a Settings instance."""
    return Settings()
