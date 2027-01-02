"""SQLAlchemy database models, session lifecycle, and PostgreSQL/SQLite TTL cache helpers."""

from __future__ import annotations

import json
import logging
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, Generator, Optional

from sqlalchemy import (
    BigInteger,
    Boolean,
    Column,
    Date,
    DateTime,
    Float,
    Integer,
    String,
    Text,
    create_engine,
    inspect,
    or_,
    text,
)
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, declarative_base, sessionmaker

from app import config

logger = logging.getLogger(__name__)

Base = declarative_base()


def _utcnow_naive() -> datetime:
    """Return current UTC timestamp as a naive datetime for consistent SQLite/PostgreSQL comparisons."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


class PortfolioHolding(Base):
    """Persisted user portfolio trade holdings for tracking & capital gains estimation."""

    __tablename__ = "portfolio_holdings"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    telegram_user_id = Column(BigInteger, nullable=True, index=True)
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
            "telegram_user_id": self.telegram_user_id,
            "symbol": self.symbol,
            "asset_type": self.asset_type,
            "buy_price": self.buy_price,
            "quantity": self.quantity,
            "buy_date": self.buy_date.isoformat() if self.buy_date else None,
            "status": self.status,
            "stop_loss": self.stop_loss,
            "target_price": self.target_price,
        }


class AuthorizedUser(Base):
    """Family/authorized Telegram user IDs allowed to interact with the bot."""

    __tablename__ = "authorized_users"

    user_id = Column(BigInteger, primary_key=True)
    label = Column(String(64), nullable=False, default="Family")
    added_at = Column(DateTime, nullable=False, default=_utcnow_naive)


class ApiCache(Base):
    """Persistent TTL cache table to shield free-tier financial APIs from rate-limit blocks."""

    __tablename__ = "api_cache"

    cache_key = Column(String(255), primary_key=True)
    payload_json = Column(Text, nullable=False)
    expires_at = Column(DateTime, nullable=False, index=True)


class TraderConfig(Base):
    """Per-user day-trader budget, risk limits, and guardrail rules."""

    __tablename__ = "trader_configs"

    telegram_user_id = Column(BigInteger, primary_key=True)
    budget_inr = Column(Float, nullable=False, default=100000.0)
    budget_usd = Column(Float, nullable=False, default=5000.0)
    max_loss_inr = Column(Float, nullable=False, default=1500.0)
    max_loss_usd = Column(Float, nullable=False, default=50.0)
    max_daily_loss_pct = Column(Float, nullable=False, default=3.0)
    max_position_pct = Column(Float, nullable=False, default=35.0)
    cash_buffer_pct = Column(Float, nullable=False, default=10.0)
    min_reward_risk = Column(Float, nullable=False, default=1.0)
    max_trades_per_day = Column(Integer, nullable=False, default=3)
    experience_mode = Column(String(16), nullable=False, default="beginner")
    blocked_json = Column(Text, nullable=False, default="[]")
    updated_at = Column(DateTime, nullable=False, default=_utcnow_naive)


class TraderPlan(Base):
    """Persisted day-trade entry/stop/target plan (from trader-entry + trader-exit)."""

    __tablename__ = "trader_plans"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    telegram_user_id = Column(BigInteger, nullable=False, index=True)
    symbol = Column(String(32), nullable=False, index=True)
    market = Column(String(8), nullable=False, default="IN")
    session_date = Column(String(16), nullable=False)
    setup_type = Column(String(24), nullable=False, default="orb")
    entry_price = Column(Float, nullable=False)
    stop_price = Column(Float, nullable=False)
    stop_rule = Column(String(32), nullable=False, default="or-mid")
    target_price = Column(Float, nullable=False)
    target_r = Column(Float, nullable=False, default=2.0)
    risk_per_share = Column(Float, nullable=False)
    reward_risk = Column(Float, nullable=False)
    or_high = Column(Float, nullable=True)
    or_low = Column(Float, nullable=True)
    flat_by = Column(String(24), nullable=False, default="15:25 IST")
    status = Column(String(24), nullable=False, default="ACTIVE", index=True)
    timemachine_json = Column(Text, nullable=True)
    created_at = Column(DateTime, nullable=False, default=_utcnow_naive)


class TraderPriceAlert(Base):
    """Persisted stop, target, and pct-move price alerts pushed by APScheduler."""

    __tablename__ = "trader_price_alerts"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    telegram_user_id = Column(BigInteger, nullable=False, index=True)
    symbol = Column(String(32), nullable=False, index=True)
    rule_type = Column(String(16), nullable=False)
    target_value = Column(Float, nullable=False)
    reference_price = Column(Float, nullable=True)
    label = Column(String(120), nullable=False, default="")
    active = Column(Boolean, nullable=False, default=True, index=True)
    triggered_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, nullable=False, default=_utcnow_naive)


class TraderPaperOrder(Base):
    """Paper-trading bracket order ledger (tracks daily risk & trades/day limits)."""

    __tablename__ = "trader_paper_orders"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    telegram_user_id = Column(BigInteger, nullable=False, index=True)
    symbol = Column(String(32), nullable=False, index=True)
    market = Column(String(8), nullable=False, default="IN")
    side = Column(String(8), nullable=False, default="BUY")
    qty = Column(Integer, nullable=False)
    entry_price = Column(Float, nullable=False)
    stop_loss = Column(Float, nullable=False)
    take_profit = Column(Float, nullable=False)
    max_loss_amount = Column(Float, nullable=False)
    reward_risk = Column(Float, nullable=False)
    status = Column(String(24), nullable=False, default="OPEN", index=True)
    trade_date = Column(String(16), nullable=False, index=True)
    notes = Column(String(255), nullable=False, default="")
    created_at = Column(DateTime, nullable=False, default=_utcnow_naive)


def _create_db_engine(database_url: str) -> Engine:
    """Create a SQLAlchemy engine tuned for Neon serverless PostgreSQL or local SQLite."""
    if database_url.startswith("sqlite"):
        return create_engine(
            database_url,
            connect_args={"check_same_thread": False, "timeout": 15},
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


engine: Engine = _create_db_engine(config.settings.DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, expire_on_commit=False)


def configure_engine(database_url: str) -> Engine:
    """Reconfigure engine and SessionLocal (primarily for isolated tests)."""
    global engine, SessionLocal
    engine = _create_db_engine(database_url)
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, expire_on_commit=False)
    return engine


def init_db() -> bool:
    """Create database tables and run idempotent lightweight column migrations."""
    try:
        Base.metadata.create_all(bind=engine)
        cols = {col["name"] for col in inspect(engine).get_columns("portfolio_holdings")}
        if "telegram_user_id" not in cols:
            with engine.begin() as conn:
                conn.execute(text("ALTER TABLE portfolio_holdings ADD COLUMN telegram_user_id BIGINT"))
                conn.execute(
                    text(
                        "CREATE INDEX IF NOT EXISTS ix_portfolio_holdings_telegram_user_id "
                        "ON portfolio_holdings (telegram_user_id)"
                    )
                )
        trader_cols = {col["name"] for col in inspect(engine).get_columns("trader_configs")}
        if "experience_mode" not in trader_cols:
            with engine.begin() as conn:
                conn.execute(
                    text(
                        "ALTER TABLE trader_configs ADD COLUMN experience_mode VARCHAR(16) NOT NULL DEFAULT 'beginner'"
                    )
                )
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


def is_owner_user(user_id: Optional[int]) -> bool:
    """Return True if user_id matches the primary configured owner."""
    owner_id = config.settings.ALLOWED_TELEGRAM_USER_ID
    return user_id is not None and owner_id is not None and user_id == owner_id


def is_user_authorized(user_id: Optional[int]) -> bool:
    """Check if a Telegram user ID is in env allowlist or DB authorized_users table."""
    if user_id is None:
        return False
    if user_id in config.settings.get_env_allowed_user_ids():
        return True
    try:
        with get_db() as db:
            return db.query(AuthorizedUser).filter(AuthorizedUser.user_id == user_id).first() is not None
    except Exception as exc:
        logger.warning("DB authorization lookup failed for user_id=%s: %s", user_id, exc)
        return False


def add_authorized_user(user_id: int, label: str = "Family") -> AuthorizedUser:
    """Add or update an authorized Telegram user in DB."""
    clean_label = (label or "Family").strip()[:64] or "Family"
    with get_db() as db:
        entry = db.query(AuthorizedUser).filter(AuthorizedUser.user_id == user_id).first()
        if entry is None:
            entry = AuthorizedUser(user_id=user_id, label=clean_label)
            db.add(entry)
        else:
            entry.label = clean_label
        db.flush()
        db.refresh(entry)
        return entry


def remove_authorized_user(user_id: int) -> bool:
    """Remove a non-owner authorized user from DB; returns True if deleted."""
    with get_db() as db:
        entry = db.query(AuthorizedUser).filter(AuthorizedUser.user_id == user_id).first()
        if entry is None:
            return False
        db.delete(entry)
        return True


def get_all_authorized_users() -> list[dict[str, Any]]:
    """Return all authorized users from env allowlist and DB."""
    users_map: dict[int, dict[str, Any]] = {}
    owner_id = config.settings.ALLOWED_TELEGRAM_USER_ID
    for uid in sorted(config.settings.get_env_allowed_user_ids()):
        users_map[uid] = {
            "user_id": uid,
            "label": "Owner" if uid == owner_id else "Allowed (Env)",
            "source": "env",
            "is_owner": uid == owner_id,
        }
    try:
        with get_db() as db:
            for row in db.query(AuthorizedUser).order_by(AuthorizedUser.added_at.asc()).all():
                if row.user_id not in users_map:
                    users_map[row.user_id] = {
                        "user_id": row.user_id,
                        "label": row.label,
                        "source": "db",
                        "is_owner": row.user_id == owner_id,
                    }
    except Exception as exc:
        logger.warning("Failed to list DB authorized users: %s", exc)
    return list(users_map.values())


def add_holding(
    symbol: str,
    asset_type: str,
    buy_price: float,
    quantity: float,
    buy_date: date,
    stop_loss: Optional[float] = None,
    target_price: Optional[float] = None,
    telegram_user_id: Optional[int] = None,
) -> PortfolioHolding:
    """Insert a new active holding into portfolio_holdings."""
    with get_db() as db:
        holding = PortfolioHolding(
            telegram_user_id=telegram_user_id,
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


def get_active_holdings(
    symbol: Optional[str] = None,
    telegram_user_id: Optional[int] = None,
) -> list[PortfolioHolding]:
    """Fetch ACTIVE holdings, optionally filtered by symbol and/or owner Telegram user ID."""
    with get_db() as db:
        query = db.query(PortfolioHolding).filter(PortfolioHolding.status == "ACTIVE")
        if telegram_user_id is not None:
            if is_owner_user(telegram_user_id):
                query = query.filter(
                    or_(
                        PortfolioHolding.telegram_user_id == telegram_user_id,
                        PortfolioHolding.telegram_user_id.is_(None),
                    )
                )
            else:
                query = query.filter(PortfolioHolding.telegram_user_id == telegram_user_id)
        if symbol:
            normalized = symbol.upper().strip()
            candidates = {normalized}
            if "." not in normalized and not normalized.startswith("^"):
                candidates.add(f"{normalized}.NS")
                candidates.add(f"{normalized}.BO")
            query = query.filter(PortfolioHolding.symbol.in_(list(candidates)))
        return query.order_by(PortfolioHolding.buy_date.asc(), PortfolioHolding.id.asc()).all()


def _resolve_uid(telegram_user_id: Optional[int]) -> int:
    if telegram_user_id is not None:
        return int(telegram_user_id)
    return int(config.settings.ALLOWED_TELEGRAM_USER_ID or 0)


def get_or_create_trader_config(telegram_user_id: Optional[int] = None) -> TraderConfig:
    """Return per-user day-trader configuration, creating defaults if missing."""
    uid = _resolve_uid(telegram_user_id)
    with get_db() as db:
        cfg = db.query(TraderConfig).filter(TraderConfig.telegram_user_id == uid).first()
        if cfg is None:
            cfg = TraderConfig(telegram_user_id=uid)
            db.add(cfg)
            db.flush()
            db.refresh(cfg)
        return cfg


def update_trader_config(
    telegram_user_id: Optional[int] = None,
    *,
    budget_inr: Optional[float] = None,
    budget_usd: Optional[float] = None,
    max_loss_inr: Optional[float] = None,
    max_loss_usd: Optional[float] = None,
    max_position_pct: Optional[float] = None,
    cash_buffer_pct: Optional[float] = None,
    min_reward_risk: Optional[float] = None,
    max_trades_per_day: Optional[int] = None,
    experience_mode: Optional[str] = None,
) -> TraderConfig:
    """Update per-user budget, risk rules, or UI experience mode ('beginner' or 'pro')."""
    uid = _resolve_uid(telegram_user_id)
    with get_db() as db:
        cfg = db.query(TraderConfig).filter(TraderConfig.telegram_user_id == uid).first()
        if cfg is None:
            cfg = TraderConfig(telegram_user_id=uid)
            db.add(cfg)
        if budget_inr is not None:
            cfg.budget_inr = float(budget_inr)
        if budget_usd is not None:
            cfg.budget_usd = float(budget_usd)
        if max_loss_inr is not None:
            cfg.max_loss_inr = float(max_loss_inr)
        if max_loss_usd is not None:
            cfg.max_loss_usd = float(max_loss_usd)
        if max_position_pct is not None:
            cfg.max_position_pct = float(max_position_pct)
        if cash_buffer_pct is not None:
            cfg.cash_buffer_pct = float(cash_buffer_pct)
        if min_reward_risk is not None:
            cfg.min_reward_risk = float(min_reward_risk)
        if max_trades_per_day is not None:
            cfg.max_trades_per_day = int(max_trades_per_day)
        if experience_mode is not None:
            norm = experience_mode.strip().lower()
            if norm not in {"beginner", "pro"}:
                raise ValueError("experience_mode must be 'beginner' or 'pro'.")
            cfg.experience_mode = norm
        cfg.updated_at = _utcnow_naive()
        db.flush()
        db.refresh(cfg)
        return cfg


def get_user_experience_mode(telegram_user_id: Optional[int] = None) -> str:
    """Return 'pro' or 'beginner' (default) for the given Telegram user."""
    try:
        cfg = get_or_create_trader_config(telegram_user_id)
        mode = (getattr(cfg, "experience_mode", None) or "beginner").strip().lower()
        return "pro" if mode == "pro" else "beginner"
    except Exception as exc:
        logger.debug("Defaulting to beginner mode for user %s: %s", telegram_user_id, exc)
        return "beginner"


def set_user_experience_mode(telegram_user_id: Optional[int], mode: str) -> str:
    """Persist 'beginner' or 'pro' experience mode per user and return normalized value."""
    norm = (mode or "beginner").strip().lower()
    if norm not in {"beginner", "pro"}:
        raise ValueError("Mode must be 'beginner' or 'pro'.")
    update_trader_config(telegram_user_id, experience_mode=norm)
    return norm


def save_trader_plan(
    *,
    telegram_user_id: Optional[int],
    symbol: str,
    market: str,
    session_date: str,
    setup_type: str,
    entry_price: float,
    stop_price: float,
    stop_rule: str,
    target_price: float,
    target_r: float,
    risk_per_share: float,
    reward_risk: float,
    or_high: Optional[float] = None,
    or_low: Optional[float] = None,
    flat_by: str = "15:25 IST",
) -> TraderPlan:
    """Save latest trade plan for the user (superseding previous active plans for the same symbol)."""
    uid = _resolve_uid(telegram_user_id)
    norm_sym = symbol.strip().upper()
    with get_db() as db:
        db.query(TraderPlan).filter(
            TraderPlan.telegram_user_id == uid,
            TraderPlan.symbol == norm_sym,
            TraderPlan.status == "ACTIVE",
        ).update({"status": "REPLACED"})
        plan = TraderPlan(
            telegram_user_id=uid,
            symbol=norm_sym,
            market=market,
            session_date=session_date,
            setup_type=setup_type,
            entry_price=float(entry_price),
            stop_price=float(stop_price),
            stop_rule=stop_rule,
            target_price=float(target_price),
            target_r=float(target_r),
            risk_per_share=float(risk_per_share),
            reward_risk=float(reward_risk),
            or_high=or_high,
            or_low=or_low,
            flat_by=flat_by,
            status="ACTIVE",
        )
        db.add(plan)
        db.flush()
        db.refresh(plan)
        return plan


def get_latest_trader_plan(
    telegram_user_id: Optional[int] = None,
    symbol: Optional[str] = None,
) -> Optional[TraderPlan]:
    """Fetch the user's most recent active trade plan (optionally filtered by symbol)."""
    uid = _resolve_uid(telegram_user_id)
    with get_db() as db:
        q = db.query(TraderPlan).filter(
            TraderPlan.telegram_user_id == uid,
            TraderPlan.status == "ACTIVE",
        )
        if symbol:
            q = q.filter(TraderPlan.symbol == symbol.strip().upper())
        return q.order_by(TraderPlan.id.desc()).first()


def save_plan_timemachine(plan_id: int, summary_dict: dict[str, Any]) -> None:
    """Attach Time Machine JSON results to an existing TraderPlan."""
    with get_db() as db:
        plan = db.query(TraderPlan).filter(TraderPlan.id == plan_id).first()
        if plan is not None:
            plan.timemachine_json = json.dumps(summary_dict, default=str)


def add_price_alert(
    *,
    telegram_user_id: Optional[int],
    symbol: str,
    rule_type: str,
    target_value: float,
    reference_price: Optional[float] = None,
    label: str = "",
) -> TraderPriceAlert:
    """Create and persist a live price/stop/target/pct alert."""
    uid = _resolve_uid(telegram_user_id)
    with get_db() as db:
        alert = TraderPriceAlert(
            telegram_user_id=uid,
            symbol=symbol.strip().upper(),
            rule_type=rule_type.strip().lower(),
            target_value=float(target_value),
            reference_price=float(reference_price) if reference_price is not None else None,
            label=(label or "").strip()[:120],
            active=True,
        )
        db.add(alert)
        db.flush()
        db.refresh(alert)
        return alert


def get_active_price_alerts(telegram_user_id: Optional[int] = None) -> list[TraderPriceAlert]:
    """Return all active alerts (for a specific user, or across all users when None)."""
    with get_db() as db:
        q = db.query(TraderPriceAlert).filter(TraderPriceAlert.active.is_(True))
        if telegram_user_id is not None:
            q = q.filter(TraderPriceAlert.telegram_user_id == int(telegram_user_id))
        return q.order_by(TraderPriceAlert.id.desc()).all()


def deactivate_price_alert(alert_id: int, mark_triggered: bool = False) -> None:
    """Mark an alert inactive (either cleared by user or triggered once)."""
    with get_db() as db:
        alert = db.query(TraderPriceAlert).filter(TraderPriceAlert.id == alert_id).first()
        if alert is not None:
            alert.active = False
            if mark_triggered:
                alert.triggered_at = _utcnow_naive()


def clear_user_price_alerts(telegram_user_id: Optional[int] = None, symbol: Optional[str] = None) -> int:
    """Clear active alerts for a user (optionally for one symbol); returns count cleared."""
    uid = _resolve_uid(telegram_user_id)
    with get_db() as db:
        q = db.query(TraderPriceAlert).filter(
            TraderPriceAlert.telegram_user_id == uid,
            TraderPriceAlert.active.is_(True),
        )
        if symbol:
            q = q.filter(TraderPriceAlert.symbol == symbol.strip().upper())
        count = q.update({"active": False})
        return int(count or 0)


def add_paper_order(
    *,
    telegram_user_id: Optional[int],
    symbol: str,
    market: str,
    qty: int,
    entry_price: float,
    stop_loss: float,
    take_profit: float,
    max_loss_amount: float,
    reward_risk: float,
    trade_date: str,
    notes: str = "",
) -> TraderPaperOrder:
    """Record a confirmed paper-trading bracket order."""
    uid = _resolve_uid(telegram_user_id)
    with get_db() as db:
        order = TraderPaperOrder(
            telegram_user_id=uid,
            symbol=symbol.strip().upper(),
            market=market,
            side="BUY",
            qty=int(qty),
            entry_price=float(entry_price),
            stop_loss=float(stop_loss),
            take_profit=float(take_profit),
            max_loss_amount=float(max_loss_amount),
            reward_risk=float(reward_risk),
            status="OPEN",
            trade_date=trade_date,
            notes=(notes or "")[:255],
        )
        db.add(order)
        db.flush()
        db.refresh(order)
        return order


def get_paper_orders(
    telegram_user_id: Optional[int] = None,
    trade_date: Optional[str] = None,
    limit: int = 20,
) -> list[TraderPaperOrder]:
    """Fetch recent paper orders for risk accounting and ledger view."""
    uid = _resolve_uid(telegram_user_id)
    with get_db() as db:
        q = db.query(TraderPaperOrder).filter(TraderPaperOrder.telegram_user_id == uid)
        if trade_date:
            q = q.filter(TraderPaperOrder.trade_date == trade_date)
        return q.order_by(TraderPaperOrder.id.desc()).limit(limit).all()


def has_daily_briefing_sent(date_str: str) -> bool:
    """Return True if the daily briefing lock row exists for YYYY-MM-DD."""
    key = f"briefing_sent:{date_str}"
    try:
        with get_db() as db:
            return db.query(ApiCache.cache_key).filter(ApiCache.cache_key == key).first() is not None
    except Exception as exc:
        logger.debug("Briefing check skipped for %s: %s", date_str, exc)
        return False


def try_claim_daily_briefing(date_str: str) -> bool:
    """Atomically claim today's morning briefing delivery slot once per calendar date."""
    from sqlalchemy.exc import IntegrityError

    key = f"briefing_sent:{date_str}"
    now = _utcnow_naive()
    expires = now + timedelta(days=3)
    try:
        with get_db() as db:
            db.add(
                ApiCache(
                    cache_key=key,
                    payload_json=json.dumps({"sent_at_utc": now.isoformat()}),
                    expires_at=expires,
                )
            )
        return True
    except IntegrityError:
        return False
    except Exception as exc:
        logger.warning("Could not claim daily briefing lock for %s: %s", date_str, exc)
        return False


def release_daily_briefing(date_str: str) -> None:
    """Release today's claim if delivery failed for all recipients so the next cycle can retry."""
    key = f"briefing_sent:{date_str}"
    try:
        with get_db() as db:
            db.query(ApiCache).filter(ApiCache.cache_key == key).delete()
    except Exception as exc:
        logger.debug("Could not release daily briefing lock for %s: %s", date_str, exc)


