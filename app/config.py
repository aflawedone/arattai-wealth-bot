"""Application configuration and environment variable loading for Arth-AI."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Optional

from dotenv import load_dotenv

load_dotenv(".env.local")
load_dotenv(".env")

logger = logging.getLogger(__name__)


def _normalize_database_url(raw_url: str) -> str:
    """Normalize PostgreSQL URLs to use psycopg2 driver across SQLAlchemy 2.0/2.1+."""
    cleaned = (raw_url or "").strip()
    if not cleaned:
        return "sqlite:///./arth_ai.db"
    if cleaned.startswith("postgres://"):
        return "postgresql+psycopg2://" + cleaned[len("postgres://") :]
    if cleaned.startswith("postgresql://"):
        return "postgresql+psycopg2://" + cleaned[len("postgresql://") :]
    return cleaned


def _parse_optional_int(raw_val: str, var_name: str) -> Optional[int]:
    """Parse an integer environment variable safely, returning None when unset."""
    cleaned = (raw_val or "").strip()
    if not cleaned:
        return None
    try:
        return int(cleaned)
    except ValueError:
        logger.warning("Invalid integer value for %s: %r", var_name, cleaned)
        return None


@dataclass(frozen=True)
class Settings:
    """Centralized runtime settings loaded from environment variables."""

    TELEGRAM_BOT_TOKEN: str
    WEBHOOK_URL: str
    WEBHOOK_SECRET: str
    DATABASE_URL: str
    DATABASE_IS_CONFIGURED: bool
    ALLOWED_TELEGRAM_USER_ID: Optional[int]
    FINNHUB_API_KEY: str
    TIMEZONE: str
    PORT: int

    # Cache TTLs (seconds) per PRD specification
    CACHE_TTL_STOCKS: int = 300      # 5 minutes
    CACHE_TTL_METALS: int = 3600     # 1 hour
    CACHE_TTL_FD_RATES: int = 86400  # 24 hours
    CACHE_TTL_IPO: int = 300         # 5 minutes
    CACHE_TTL_NEWS: int = 300        # 5 minutes

    @classmethod
    def from_env(cls) -> "Settings":
        raw_db = os.getenv("DATABASE_URL", "").strip()
        webhook_url = (
            os.getenv("WEBHOOK_URL", "").strip()
            or os.getenv("RENDER_EXTERNAL_URL", "").strip()
        )
        return cls(
            TELEGRAM_BOT_TOKEN=os.getenv("TELEGRAM_BOT_TOKEN", "").strip(),
            WEBHOOK_URL=webhook_url,
            WEBHOOK_SECRET=os.getenv("WEBHOOK_SECRET", "").strip(),
            DATABASE_URL=_normalize_database_url(raw_db),
            DATABASE_IS_CONFIGURED=bool(raw_db),
            ALLOWED_TELEGRAM_USER_ID=_parse_optional_int(
                os.getenv("ALLOWED_TELEGRAM_USER_ID", ""),
                "ALLOWED_TELEGRAM_USER_ID",
            ),
            FINNHUB_API_KEY=os.getenv("FINNHUB_API_KEY", "").strip(),
            TIMEZONE=os.getenv("TIMEZONE", "Asia/Kolkata").strip() or "Asia/Kolkata",
            PORT=int(os.getenv("PORT", "8000") or "8000"),
        )


settings = Settings.from_env()
