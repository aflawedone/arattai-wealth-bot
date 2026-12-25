"""Shared pytest fixtures for isolated DB and config testing."""

from __future__ import annotations

from pathlib import Path

import pytest

from app import config, database


@pytest.fixture()
def isolated_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Configure an isolated temporary SQLite database for each test."""
    db_path = tmp_path / "test_arth_ai.db"
    db_url = f"sqlite:///{db_path}"
    database.configure_engine(db_url)
    database.init_db()
    yield db_url
    database.engine.dispose()


@pytest.fixture()
def authorized_user(monkeypatch: pytest.MonkeyPatch) -> int:
    """Set a deterministic ALLOWED_TELEGRAM_USER_ID for handler tests."""
    owner_id = 987654321
    patched = config.Settings(
        TELEGRAM_BOT_TOKEN="test-token",
        WEBHOOK_URL="",
        WEBHOOK_SECRET="",
        DATABASE_URL=config.settings.DATABASE_URL,
        DATABASE_IS_CONFIGURED=True,
        ALLOWED_TELEGRAM_USER_ID=owner_id,
        FINNHUB_API_KEY="",
        TIMEZONE="Asia/Kolkata",
        PORT=8000,
    )
    monkeypatch.setattr(config, "settings", patched)
    return owner_id
