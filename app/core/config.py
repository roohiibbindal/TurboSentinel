"""Service settings from environment variables / .env (never hard-coded secrets)."""
from __future__ import annotations

from functools import lru_cache

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from src.utils.config import PROJECT_ROOT


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=PROJECT_ROOT / ".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "TurboSentinel API"
    api_prefix: str = "/api/v1"
    environment: str = Field("local", description="local | docker | ci")
    model_dir: str = str(PROJECT_ROOT / "artifacts" / "models")
    database_url: str | None = None

    auth_enabled: bool = True
    jwt_secret_key: SecretStr = Field(SecretStr(""), description="set JWT_SECRET_KEY in .env")
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 60
    api_username: str = "admin"
    api_password: SecretStr = Field(SecretStr(""), description="set API_PASSWORD in .env")

    max_engines_per_request: int = 100
    max_cycles_per_engine: int = 600
    cors_origins: list[str] = ["http://localhost:8501"]


@lru_cache
def get_settings() -> Settings:
    return Settings()
