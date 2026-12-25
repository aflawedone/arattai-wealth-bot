"""SQLAlchemy database models, session lifecycle, and PostgreSQL/SQLite TTL cache helpers."""

from __future__ import annotations

import json
import logging
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, Generator, Optional

from sqlalchemy import (
    Column,
    Date,
    DateTime,
    Float,
    Integer,
    String,
    Text,
    create_engine,
    text,
)
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, declarative_base, sessionmaker

from app.config import settings

logger = logging.getLogger(__name__)

Base = declarative_base()


def _utcnow_naive() -> datetime:
    """Return current UTC timestamp as a naive datetime for consistent SQLite/PostgreSQL comparisons."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


class PortfolioHolding(Base):
    """Persisted user portfolio trade holdings for tracking & capital gains estimation."""

    __tablename__ = "portfolio_holdings"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    symbol = Column(String(32), nullable=False, index=True)
    asset_type = Column(String(32), nullable=False, default="equity")
    buy_price = Column(Float, nullable=False)
    quantity = Column(Float, nullable=False)
    buy_date = Column(Date, nullable=False)
    status = Column(String(16), nullable=False, default="ACTIVE", index=True)
    stop_loss = Column(Float, nullable=True)
    target_price = Column(Float, nullable=True)
    created_at = Column(DateTime, nullable=False, default=_utcnow_naive)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "symbol": self.symbol,
            "asset_type": self.asset_type,
            "buy_price": self.buy_price,
            "quantity": self.quantity,
            "buy_date": self.buy_date.isoformat() if self.buy_date else None,
            "status": self.status,
            "stop_loss": self.stop_loss,
            "target_price": self.target_price,
        }


class ApiCache(Base):
    """Persistent TTL cache table to shield free-tier financial APIs from rate-limit blocks."""

    __tablename__ = "api_cache"

    cache_key = Column(String(255), primary_key=True)
    payload_json = Column(Text, nullable=False)
    expires_at = Column(DateTime, nullable=False, index=True)


def _create_db_engine(database_url: str) -> Engine:
    """Create a SQLAlchemy engine tuned for Neon serverless PostgreSQL or local SQLite."""
    if database_url.startswith("sqlite"):
        return create_engine(
            database_url,
            connect_args={"check_same_thread": False},
            future=True,
        )
    return create_engine(
        database_url,
        pool_pre_ping=True,
        pool_recycle=280,
        pool_size=5,
        max_overflow=5,
        future=True,
    )


engine: Engine = _create_db_engine(settings.DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, expire_on_commit=False)


def configure_engine(database_url: str) -> Engine:
    """Reconfigure engine and SessionLocal (primarily for isolated tests)."""
    global engine, SessionLocal
    engine = _create_db_engine(database_url)
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, expire_on_commit=False)
    return engine


def init_db() -> bool:
    """Create database tables if they do not exist."""
    try:
        Base.metadata.create_all(bind=engine)
        logger.info("Database schema initialized successfully.")
        return True
    except Exception as exc:
        logger.error("Failed to initialize database schema: %s", exc)
        return False


@contextmanager
def get_db() -> Generator[Session, None, None]:
    """Yield a transactional SQLAlchemy session with automatic rollback on errors."""
    db = SessionLocal()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def check_db_health() -> tuple[bool, str, Optional[str]]:
    """Verify database connectivity and return (healthy, backend_name, error_detail)."""
    backend = "PostgreSQL (Neon)" if not engine.url.drivername.startswith("sqlite") else "SQLite (Local)"
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True, backend, None
    except Exception as exc:
        logger.warning("Database health check failed: %s", exc)
        return False, backend, str(exc)


def get_cached(cache_key: str, allow_stale: bool = False) -> Optional[Any]:
    """Retrieve JSON payload from api_cache if fresh (or stale when allow_stale=True)."""
    now = _utcnow_naive()
    try:
        with get_db() as db:
            entry = db.query(ApiCache).filter(ApiCache.cache_key == cache_key).first()
            if entry is None:
                return None
            if not allow_stale and entry.expires_at < now:
                return None
            return json.loads(entry.payload_json)
    except Exception as exc:
        logger.debug("Cache read skipped for %s: %s", cache_key, exc)
        return None


def set_cached(cache_key: str, payload: Any, ttl_seconds: int) -> None:
    """Store JSON-serializable payload in api_cache with a TTL in seconds."""
    expires_at = _utcnow_naive() + timedelta(seconds=max(1, ttl_seconds))
    serialized = json.dumps(payload, default=str)
    try:
        with get_db() as db:
            entry = db.query(ApiCache).filter(ApiCache.cache_key == cache_key).first()
            if entry is None:
                entry = ApiCache(
                    cache_key=cache_key,
                    payload_json=serialized,
                    expires_at=expires_at,
                )
                db.add(entry)
            else:
                entry.payload_json = serialized
                entry.expires_at = expires_at
    except Exception as exc:
        logger.debug("Cache write skipped for %s: %s", cache_key, exc)


def cached_fetch(
    cache_key: str,
    ttl_seconds: int,
    fetcher: Callable[[], Any],
    fallback: Optional[Callable[[], Any]] = None,
) -> tuple[Any, str]:
    """
    Fetch data using DB-backed TTL caching with stale-cache and heuristic fallback.

    Returns:
        (data, source_tag) where source_tag is one of: "cache", "live", "stale_cache", "fallback".
    """
    cached = get_cached(cache_key, allow_stale=False)
    if cached is not None:
        return cached, "cache"

    try:
        fresh = fetcher()
        if fresh is not None:
            set_cached(cache_key, fresh, ttl_seconds)
            return fresh, "live"
    except Exception as exc:
        logger.warning("Live fetch failed for %s: %s", cache_key, exc)

    stale = get_cached(cache_key, allow_stale=True)
    if stale is not None:
        return stale, "stale_cache"

    if fallback is not None:
        return fallback(), "fallback"

    raise RuntimeError(f"Unable to fetch data for {cache_key} and no fallback available.")


def add_holding(
    symbol: str,
    asset_type: str,
    buy_price: float,
    quantity: float,
    buy_date: date,
    stop_loss: Optional[float] = None,
    target_price: Optional[float] = None,
) -> PortfolioHolding:
    """Insert a new active holding into portfolio_holdings."""
    with get_db() as db:
        holding = PortfolioHolding(
            symbol=symbol.upper().strip(),
            asset_type=asset_type.lower().strip(),
            buy_price=float(buy_price),
            quantity=float(quantity),
            buy_date=buy_date,
            status="ACTIVE",
            stop_loss=stop_loss,
            target_price=target_price,
        )
        db.add(holding)
        db.flush()
        db.refresh(holding)
        return holding


def get_active_holdings(symbol: Optional[str] = None) -> list[PortfolioHolding]:
    """Fetch all ACTIVE holdings, optionally filtered by symbol."""
    with get_db() as db:
        query = db.query(PortfolioHolding).filter(PortfolioHolding.status == "ACTIVE")
        if symbol:
            normalized = symbol.upper().strip()
            candidates = {normalized}
            if "." not in normalized and not normalized.startswith("^"):
                candidates.add(f"{normalized}.NS")
                candidates.add(f"{normalized}.BO")
            query = query.filter(PortfolioHolding.symbol.in_(list(candidates)))
        return query.order_by(PortfolioHolding.buy_date.asc(), PortfolioHolding.id.asc()).all()
