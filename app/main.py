"""FastAPI entrypoint, Telegram webhook handler, /health keep-alive, and 09:00 AM IST scheduler."""

from __future__ import annotations

import asyncio
import html
import logging
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any, Optional
from zoneinfo import ZoneInfo

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger
from fastapi import FastAPI, Header, HTTPException, Request
from telegram import BotCommand, Update
from telegram.constants import ParseMode
from telegram.ext import Application

from app.config import settings
from app.database import check_db_health, get_active_holdings, get_all_authorized_users, init_db
from app.handlers import register_handlers
from app.services.day_trader import evaluate_due_price_alerts, market_clock_summary
from app.services.market_data import (
    currency_symbol_for_ticker,
    fetch_finnhub_news,
    fetch_gold_silver_rates,
    fetch_live_price,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

DEFAULT_STOP_LOSS_PCT = -7.0
DEFAULT_TARGET_PCT = 15.0

BOT_COMMANDS = [
    BotCommand("start", "Open interactive menu & command guide"),
    BotCommand("tutorial", "Step-by-step tutorial: Stocks, Trading, ETFs, FD/RD & Bot"),
    BotCommand("mode", "Switch Beginner Guided Mode <-> Pro Modular Cockpit"),
    BotCommand("daytrade", "Day-Trader Hub (Scanner, Plan, Time Machine, Risk, Alerts)"),
    BotCommand("scan", "Scan India/US setups or Opening-Range Breakouts"),
    BotCommand("tradeplan", "Build Opening-Range entry, stop loss & 2R target plan"),
    BotCommand("timemachine", "10,000-replay Monte Carlo + 60D backtest fan chart"),
    BotCommand("risk", "Position sizer & PASS/BLOCK risk check"),
    BotCommand("alert", "Set live stop, target & pct price alerts"),
    BotCommand("paper", "View paper day-trade bracket order ledger"),
    BotCommand("indices", "Live BSE Sensex, Nifty 50 & Nasdaq points/comparison"),
    BotCommand("search", "Search company, points growth/loss & day comparison"),
    BotCommand("predict", "Forecast & dark-mode chart (e.g. /predict TCS)"),
    BotCommand("screen", "Top 3 sector stocks (e.g. /screen IT)"),
    BotCommand("trends", "30D/90D momentum across global & Indian ETFs"),
    BotCommand("ipo", "Active NSE Mainboard IPOs & QIB/OFS scoring"),
    BotCommand("rates", "Live GOLDBEES/SILVERBEES, PSU FD & RD returns"),
    BotCommand("allocate", "Asset split & donut chart (e.g. /allocate 100000 moderate)"),
    BotCommand("buy", "Log holding (e.g. /buy INFY.NS 20 1520 2024-06-10)"),
    BotCommand("portfolio", "View live holdings, P&L & holding days"),
    BotCommand("tax", "Post-Budget 2024 STCG/LTCG & FD tax calculator"),
    BotCommand("earnings", "US SEC EDGAR quarterly revenue & EPS summary"),
    BotCommand("pelosi", "Congress STOCK Act PTR trade disclosures"),
    BotCommand("users", "Manage authorized family users (owner only)"),
]


def build_morning_briefing_text(telegram_user_id: Optional[int] = None) -> str:
    """Compile daily 09:00 AM IST global cues, Gold/Silver rates, and portfolio stop-loss/target alerts."""
    now_ist = datetime.now(ZoneInfo(settings.TIMEZONE))
    lines = [
        f"☀️ <b>Arth-AI Morning Briefing — {now_ist.strftime('%a, %d %b %Y')} (09:00 IST)</b>\n",
        "<b>Global &amp; Indian Market Cues:</b>",
    ]

    cues = [
        ("^NSEI", "Nifty 50", ""),
        ("^BSESN", "Sensex", ""),
        ("^GSPC", "S&P 500", ""),
        ("^IXIC", "Nasdaq", ""),
    ]
    for sym, label, _ in cues:
        try:
            cmp_val, prev_val, _ = fetch_live_price(sym)
            if cmp_val is not None:
                chg_pct = ((cmp_val - prev_val) / prev_val * 100.0) if prev_val else 0.0
                dot = "🟢" if chg_pct >= 0 else "🔴"
                lines.append(f"• {dot} <b>{label}:</b> {cmp_val:,.2f} ({chg_pct:+.2f}%)")
        except Exception as exc:
            logger.debug("Briefing cue skipped for %s: %s", sym, exc)

    try:
        metals = fetch_gold_silver_rates()
        gold_s = f"Rs {metals['goldbees_price']:,.2f}" if metals.get("goldbees_price") else "N/A"
        silver_s = f"Rs {metals['silverbees_price']:,.2f}" if metals.get("silverbees_price") else "N/A"
        lines.append(f"\n<b>Gold &amp; Silver ETFs:</b> GOLDBEES {gold_s}  |  SILVERBEES {silver_s}")
    except Exception as exc:
        logger.debug("Briefing metals lookup failed: %s", exc)

    try:
        news, _ = fetch_finnhub_news(category="general", limit=2)
        if news:
            lines.append("\n<b>Macro Headlines:</b>")
            for item in news[:2]:
                lines.append(f"• {html.escape(item['headline'])}")
    except Exception:
        pass

    holdings = get_active_holdings(telegram_user_id=telegram_user_id)
    alerts: list[str] = []
    if holdings:
        seen_prices: dict[str, Optional[float]] = {}
        for h in holdings:
            if h.symbol not in seen_prices:
                try:
                    cmp_val, _, _ = fetch_live_price(h.symbol)
                except Exception:
                    cmp_val = None
                seen_prices[h.symbol] = cmp_val
            cmp_val = seen_prices[h.symbol]
            if cmp_val is None or h.buy_price <= 0:
                continue
            pnl_pct = ((cmp_val - h.buy_price) / h.buy_price) * 100.0
            cur = currency_symbol_for_ticker(h.symbol)

            if h.stop_loss is not None and cmp_val <= h.stop_loss:
                alerts.append(
                    f"🛑 <b>{html.escape(h.symbol)}</b> hit custom Stop-Loss ({cur} {cmp_val:,.2f} <= {cur} {h.stop_loss:,.2f})"
                )
            elif h.target_price is not None and cmp_val >= h.target_price:
                alerts.append(
                    f"🎯 <b>{html.escape(h.symbol)}</b> hit custom Target ({cur} {cmp_val:,.2f} >= {cur} {h.target_price:,.2f})"
                )
            elif pnl_pct <= DEFAULT_STOP_LOSS_PCT:
                alerts.append(
                    f"🛑 <b>{html.escape(h.symbol)}</b> Stop-Loss Alert: {pnl_pct:+.2f}% (CMP {cur} {cmp_val:,.2f})"
                )
            elif pnl_pct >= DEFAULT_TARGET_PCT:
                alerts.append(
                    f"🎯 <b>{html.escape(h.symbol)}</b> Target Alert: {pnl_pct:+.2f}% (CMP {cur} {cmp_val:,.2f})"
                )

    lines.append("\n<b>Portfolio Stop-Loss / Target Alerts:</b>")
    if alerts:
        lines.extend(alerts)
    elif holdings:
        lines.append(f"• All {len(holdings)} active holdings within normal range (-7% / +15%).")
    else:
        lines.append("• No active holdings saved yet. Use /buy to track stocks.")

    return "\n".join(lines)


async def send_daily_morning_briefing(ptb_app: Optional[Application]) -> None:
    """Scheduled APScheduler job sending the 09:00 AM IST briefing to all authorized users."""
    if ptb_app is None or not settings.TELEGRAM_BOT_TOKEN:
        logger.info("Skipping scheduled morning briefing: Telegram bot not configured.")
        return

    recipients = await asyncio.to_thread(get_all_authorized_users)
    if not recipients:
        logger.info("Skipping scheduled morning briefing: no authorized recipients configured.")
        return

    for user in recipients:
        uid = user["user_id"]
        try:
            text = await asyncio.to_thread(build_morning_briefing_text, uid)
            await ptb_app.bot.send_message(
                chat_id=uid,
                text=text,
                parse_mode=ParseMode.HTML,
            )
            logger.info("Daily 09:00 IST morning briefing sent to user_id=%s.", uid)
        except Exception as exc:
            logger.error("Failed to send morning briefing to user_id=%s: %s", uid, exc)


async def check_and_push_price_alerts(ptb_app: Optional[Application]) -> None:
    """Check active user price alerts during India/US market hours and push Telegram notifications."""
    if ptb_app is None or not settings.TELEGRAM_BOT_TOKEN:
        return
    clock = market_clock_summary()
    if not (clock["india_open"] or clock["us_open"]):
        return
    try:
        notifications = await asyncio.to_thread(evaluate_due_price_alerts)
        for uid, msg_html in notifications:
            try:
                await ptb_app.bot.send_message(
                    chat_id=uid,
                    text=msg_html,
                    parse_mode=ParseMode.HTML,
                )
            except Exception as exc:
                logger.warning("Failed to deliver price alert to user_id=%s: %s", uid, exc)
    except Exception as exc:
        logger.debug("Price alert evaluation cycle failed: %s", exc)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize DB, Telegram Application (webhook mode), and 09:00 AM IST APScheduler."""
    init_db()

    ptb_app: Optional[Application] = None
    webhook_registered = False
    webhook_error: Optional[str] = None
    if settings.TELEGRAM_BOT_TOKEN:
        ptb_app = Application.builder().token(settings.TELEGRAM_BOT_TOKEN).build()
        register_handlers(ptb_app)
        await ptb_app.initialize()
        await ptb_app.start()

        try:
            await ptb_app.bot.set_my_commands(BOT_COMMANDS)
        except Exception as exc:
            logger.warning("Failed to set Telegram bot commands menu: %s", exc)

        if settings.WEBHOOK_URL:
            webhook_endpoint = f"{settings.WEBHOOK_URL.rstrip('/')}/webhook"
            try:
                kwargs: dict[str, Any] = {"url": webhook_endpoint}
                if settings.WEBHOOK_SECRET:
                    kwargs["secret_token"] = settings.WEBHOOK_SECRET
                await ptb_app.bot.set_webhook(**kwargs)
                webhook_registered = True
                logger.info("Telegram webhook registered at %s", webhook_endpoint)
            except Exception as exc:
                webhook_error = str(exc)
                logger.warning("Failed to set Telegram webhook (continuing startup): %s", exc)
    else:
        logger.warning("TELEGRAM_BOT_TOKEN not set; running FastAPI health/API server without active bot token.")

    scheduler = AsyncIOScheduler(timezone=settings.TIMEZONE)
    scheduler.add_job(
        send_daily_morning_briefing,
        trigger=CronTrigger(day_of_week="mon-fri", hour=9, minute=0, timezone=settings.TIMEZONE),
        args=[ptb_app],
        id="daily_morning_briefing",
        replace_existing=True,
    )
    scheduler.add_job(
        check_and_push_price_alerts,
        trigger=IntervalTrigger(minutes=5),
        args=[ptb_app],
        id="day_trader_price_alerts",
        replace_existing=True,
    )
    scheduler.start()
    logger.info("APScheduler started (Mon-Fri 09:00 %s + market-hours price alerts).", settings.TIMEZONE)

    db_ok, _, db_err = await asyncio.to_thread(check_db_health)
    app.state.ptb_app = ptb_app
    app.state.scheduler = scheduler
    app.state.webhook_registered = webhook_registered
    app.state.webhook_error = webhook_error
    app.state.db_health_cache = (db_ok, "PostgreSQL (Neon)" if settings.DATABASE_IS_CONFIGURED else "SQLite (Local)", db_err)
    app.state.db_health_checked_at = datetime.now(ZoneInfo(settings.TIMEZONE))

    try:
        yield
    finally:
        if scheduler.running:
            scheduler.shutdown(wait=False)
        if ptb_app is not None:
            try:
                await ptb_app.stop()
                await ptb_app.shutdown()
            except Exception as exc:
                logger.warning("Error during Telegram application shutdown: %s", exc)


app = FastAPI(
    title="Arth-AI Wealth & Stock Bot",
    version="1.0.0",
    description="24/7 Personal Indian & Global Wealth, Quant Forecasting, and Tax Telegram Bot.",
    lifespan=lifespan,
)


@app.api_route("/", methods=["GET", "HEAD"])
async def root() -> dict[str, str]:
    """Basic root endpoint (supports GET & HEAD for uptime monitors)."""
    return {"service": "Arth-AI Wealth & Stock Bot", "status": "running"}


@app.api_route("/health", methods=["GET", "HEAD"])
async def health(db: bool = False) -> dict[str, Any]:
    """UptimeRobot keep-alive and Render healthcheck endpoint (throttles Neon DB probes to preserve free CU-hrs)."""
    now_ist = datetime.now(ZoneInfo(settings.TIMEZONE))
    cached_health = getattr(app.state, "db_health_cache", None)
    checked_at = getattr(app.state, "db_health_checked_at", None)
    cache_expired = checked_at is None or (now_ist - checked_at).total_seconds() >= 21600

    if db or cached_health is None or cache_expired:
        db_ok, backend, db_err = await asyncio.to_thread(check_db_health)
        app.state.db_health_cache = (db_ok, backend, db_err)
        app.state.db_health_checked_at = now_ist
    else:
        db_ok, backend, db_err = cached_health

    scheduler: Optional[AsyncIOScheduler] = getattr(app.state, "scheduler", None)
    ptb_app: Optional[Application] = getattr(app.state, "ptb_app", None)

    return {
        "status": "ok",
        "database": "connected" if db_ok else "degraded",
        "database_backend": backend,
        "database_error": db_err,
        "bot_configured": ptb_app is not None,
        "webhook_registered": bool(getattr(app.state, "webhook_registered", False)),
        "webhook_error": getattr(app.state, "webhook_error", None),
        "scheduler_running": bool(scheduler and scheduler.running),
        "timestamp_ist": now_ist.isoformat(),
    }


@app.post("/webhook")
async def telegram_webhook(
    request: Request,
    x_telegram_bot_api_secret_token: Optional[str] = Header(default=None),
) -> dict[str, bool]:
    """Receive asynchronous Telegram webhook updates."""
    if settings.WEBHOOK_SECRET and x_telegram_bot_api_secret_token != settings.WEBHOOK_SECRET:
        raise HTTPException(status_code=403, detail="Invalid webhook secret token.")

    ptb_app: Optional[Application] = getattr(app.state, "ptb_app", None)
    if ptb_app is None:
        raise HTTPException(status_code=503, detail="Telegram bot token is not configured.")

    try:
        payload = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid JSON payload: {exc}") from exc

    try:
        update = Update.de_json(payload, ptb_app.bot)
        if update is not None:
            await ptb_app.process_update(update)
    except Exception as exc:
        logger.exception("Error processing Telegram update: %s", exc)
        # Return 200 to Telegram so failed updates do not infinitely retry-loop
        return {"ok": False}

    return {"ok": True}
