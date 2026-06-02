import os
from functools import lru_cache
from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    OPENAI_API_KEY: str
    NEWS_API_KEY: Optional[str] = None  # Optional — sentiment degrades gracefully

    AMFI_NAV_URL: str = "https://www.amfiindia.com/spages/NAVAll.txt"
    AMFI_SCHEME_MASTER_URL: str = "https://www.amfiindia.com/spages/NAVAll.txt"

    VECTOR_STORE_PATH: str = "./data/vector_store"
    AMFI_CACHE_PATH: str = "./data/amfi_cache"

    DATA_REFRESH_HOURS: int = 24
    TOP_N_RECOMMENDATIONS: int = 3
    MIN_SCHEME_HISTORY_DAYS: int = 365

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )


@lru_cache()
def get_settings() -> Settings:
    settings = Settings()
    if not settings.OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY is not set. Please configure it in .env")
    return settings


def ensure_directories():
    settings = get_settings()
    os.makedirs(settings.VECTOR_STORE_PATH, exist_ok=True)
    os.makedirs(settings.AMFI_CACHE_PATH, exist_ok=True)