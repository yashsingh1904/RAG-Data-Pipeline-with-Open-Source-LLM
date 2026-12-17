"""Application configuration loaded from environment variables and `.env`."""

from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for the RAG pipeline, loaded safely from environment variables.

    Centralizes model names, storage paths, retrieval thresholds, and secret API keys
    so credentials stay masked via SecretStr and defaults work without a live `.env`.
    """

    groq_api_key: SecretStr = SecretStr("")
    generator_model: str = "openai/gpt-oss-20b"
    judge_model: str = "openai/gpt-oss-120b"
    qdrant_path: Path = Path("data/qdrant")
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    top_k: int = 5
    refusal_threshold: float = 0.35

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


def get_settings() -> Settings:
    """Create and return a fresh Settings instance from the current environment.

    Using a helper function keeps configuration instantiation consistent across modules
    while respecting runtime environment overrides.
    """
    return Settings()
