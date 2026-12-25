"""Application configuration and environment variable loading for Arth-AI."""

from __future__ import annotations

import hashlib
import logging
import os
import re
from dataclasses import dataclass
from typing import Optional

from dotenv import load_dotenv

load_dotenv(".env.local")
load_dotenv(".env")

logger = logging.getLogger(__name__)

_TELEGRAM_SECRET_RE = re.compile(r"^[A-Za-z0-9_-]{1,256}$")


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


def _normalize_webhook_secret(raw_secret: str) -> str:
    """Ensure WEBHOOK_SECRET conforms to Telegram's [A-Za-z0-9_-]{1,256} rule (e.g. Render generateValue base64)."""
    cleaned = (raw_secret or "").strip()
    if not cleaned:
        return ""
    if _TELEGRAM_SECRET_RE.fullmatch(cleaned):
        return cleaned
    return hashlib.sha256(cleaned.encode("utf-8")).hexdigest()


def _normalize_webhook_url(raw_url: str, fallback_url: str = "") -> str:
    """Ensure WEBHOOK_URL includes https:// scheme and no trailing slash."""
    cleaned = (raw_url or "").strip() or (fallback_url or "").strip()
    if not cleaned:
        return ""
    if not cleaned.startswith(("http://", "https://")):
        cleaned = f"https://{cleaned}"
    return cleaned.rstrip("/")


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


def _parse_id_list(*raw_values: str) -> list[int]:
    """Parse one or more comma/space-separated Telegram user ID strings into an ordered list of ints."""
    ids: list[int] = []
    seen: set[int] = set()
    for raw in raw_values:
        for token in re.split(r"[\s,;]+", (raw or "").strip()):
            if not token:
                continue
            try:
                val = int(token)
                if val not in seen:
                    seen.add(val)
                    ids.append(val)
            except ValueError:
                logger.warning("Ignoring invalid Telegram user ID token: %r", token)
    return ids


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
    ALLOWED_TELEGRAM_USER_IDS: frozenset[int] = frozenset()

    # Cache TTLs (seconds) per PRD specification
    CACHE_TTL_STOCKS: int = 300      # 5 minutes
    CACHE_TTL_METALS: int = 3600     # 1 hour
    CACHE_TTL_FD_RATES: int = 86400  # 24 hours
    CACHE_TTL_IPO: int = 300         # 5 minutes
    CACHE_TTL_NEWS: int = 300        # 5 minutes

    def get_env_allowed_user_ids(self) -> set[int]:
        """Return all authorized Telegram user IDs configured via environment variables."""
        ids = set(self.ALLOWED_TELEGRAM_USER_IDS)
        if self.ALLOWED_TELEGRAM_USER_ID is not None:
            ids.add(self.ALLOWED_TELEGRAM_USER_ID)
        return ids

    @classmethod
    def from_env(cls) -> "Settings":
        raw_db = os.getenv("DATABASE_URL", "").strip()
        webhook_url = _normalize_webhook_url(
            os.getenv("WEBHOOK_URL", ""),
            os.getenv("RENDER_EXTERNAL_URL", ""),
        )
        raw_primary = os.getenv("ALLOWED_TELEGRAM_USER_ID", "")
        raw_extra = os.getenv("ALLOWED_TELEGRAM_USER_IDS", "")
        parsed_ids = _parse_id_list(raw_primary, raw_extra)
        primary_id = parsed_ids[0] if parsed_ids else _parse_optional_int(raw_primary, "ALLOWED_TELEGRAM_USER_ID")
        return cls(
            TELEGRAM_BOT_TOKEN=os.getenv("TELEGRAM_BOT_TOKEN", "").strip(),
            WEBHOOK_URL=webhook_url,
            WEBHOOK_SECRET=_normalize_webhook_secret(os.getenv("WEBHOOK_SECRET", "")),
            DATABASE_URL=_normalize_database_url(raw_db),
            DATABASE_IS_CONFIGURED=bool(raw_db),
            ALLOWED_TELEGRAM_USER_ID=primary_id,
            FINNHUB_API_KEY=os.getenv("FINNHUB_API_KEY", "").strip(),
            TIMEZONE=os.getenv("TIMEZONE", "Asia/Kolkata").strip() or "Asia/Kolkata",
            PORT=int(os.getenv("PORT", "8000") or "8000"),
            ALLOWED_TELEGRAM_USER_IDS=frozenset(parsed_ids),
        )


settings = Settings.from_env()
