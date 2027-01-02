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
from app.database import (
    check_db_health,
    get_active_holdings,
    get_all_authorized_users,
    has_daily_briefing_sent,
    init_db,
    release_daily_briefing,
    try_claim_daily_briefing,
)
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
    BotCommand("briefing", "Fetch today's 09:00 AM IST market & portfolio briefing"),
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
        f"☀️ <b>Arth-AI Daily Briefing — {now_ist.strftime('%a, %d %b %Y')} (09:00 IST)</b>",
    ]
    if now_ist.weekday() >= 5:
        lines.append("🗓 <i>Weekend Summary — Equity markets closed today (latest close shown).</i>")
    lines.append("\n<b>Global &amp; Indian Market Cues:</b>")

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


async def send_daily_morning_briefing(
    ptb_app: Optional[Application],
    *,
    force: bool = False,
    app_state: Any = None,
) -> int:
    """Send the daily 09:00 AM IST briefing to all authorized users (exactly once per date unless force=True)."""
    if ptb_app is None or not settings.TELEGRAM_BOT_TOKEN:
        logger.info("Skipping scheduled morning briefing: Telegram bot not configured.")
        return 0

    now_ist = datetime.now(ZoneInfo(settings.TIMEZONE))
    today_ist = now_ist.date().isoformat()

    recipients = await asyncio.to_thread(get_all_authorized_users)
    if not recipients:
        logger.info("Skipping scheduled morning briefing: no authorized recipients configured.")
        return 0

    if not force:
        claimed = await asyncio.to_thread(try_claim_daily_briefing, today_ist)
        if not claimed:
            if app_state is not None:
                app_state.briefing_sent_date = today_ist
            logger.debug("Morning briefing already sent/claimed for %s; skipping duplicate.", today_ist)
            return 0

    sent_count = 0
    for user in recipients:
        uid = user["user_id"]
        try:
            text = await asyncio.to_thread(build_morning_briefing_text, uid)
            await ptb_app.bot.send_message(
                chat_id=uid,
                text=text,
                parse_mode=ParseMode.HTML,
            )
            sent_count += 1
            logger.info("Daily 09:00 IST morning briefing sent to user_id=%s.", uid)
        except Exception as exc:
            logger.error("Failed to send morning briefing to user_id=%s: %s", uid, exc)

    if sent_count > 0:
        if app_state is not None:
            app_state.briefing_sent_date = today_ist
    elif not force:
        await asyncio.to_thread(release_daily_briefing, today_ist)
    return sent_count


async def maybe_catchup_morning_briefing(ptb_app: Optional[Application], app_state: Any = None) -> bool:
    """If current IST time is >= 09:00 AM and today's briefing hasn't sent yet (e.g. cold sleep), send it once."""
    if ptb_app is None or not settings.TELEGRAM_BOT_TOKEN:
        return False

    now_ist = datetime.now(ZoneInfo(settings.TIMEZONE))
    if now_ist.hour < 9:
        return False

    today_ist = now_ist.date().isoformat()
    if app_state is not None and getattr(app_state, "briefing_sent_date", None) == today_ist:
        return False

    lock = getattr(app_state, "briefing_lock", None) if app_state is not None else None

    async def _attempt() -> bool:
        if app_state is not None and getattr(app_state, "briefing_sent_date", None) == today_ist:
            return False
        already_sent = await asyncio.to_thread(has_daily_briefing_sent, today_ist)
        if already_sent:
            if app_state is not None:
                app_state.briefing_sent_date = today_ist
            return False
        count = await send_daily_morning_briefing(ptb_app, app_state=app_state)
        return count > 0

    if lock is not None:
        async with lock:
            return await _attempt()
    return await _attempt()


async def check_and_push_price_alerts(ptb_app: Optional[Application], app_state: Any = None) -> None:
    """Periodic 5-minute safeguard: catch up any missed 09:00 IST briefing and push due price alerts."""
    await maybe_catchup_morning_briefing(ptb_app, app_state=app_state)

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

    db_ok, _, db_err = await asyncio.to_thread(check_db_health)
    app.state.ptb_app = ptb_app
    app.state.webhook_registered = webhook_registered
    app.state.webhook_error = webhook_error
    app.state.db_health_cache = (db_ok, "PostgreSQL (Neon)" if settings.DATABASE_IS_CONFIGURED else "SQLite (Local)", db_err)
    app.state.db_health_checked_at = datetime.now(ZoneInfo(settings.TIMEZONE))
    app.state.briefing_lock = asyncio.Lock()
    app.state.briefing_sent_date = None

    scheduler = AsyncIOScheduler(timezone=settings.TIMEZONE)
    scheduler.add_job(
        send_daily_morning_briefing,
        trigger=CronTrigger(hour=9, minute=0, timezone=settings.TIMEZONE),
        args=[ptb_app],
        kwargs={"app_state": app.state},
        id="daily_morning_briefing",
        misfire_grace_time=3600,
        coalesce=True,
        replace_existing=True,
    )
    scheduler.add_job(
        check_and_push_price_alerts,
        trigger=IntervalTrigger(minutes=5),
        args=[ptb_app],
        kwargs={"app_state": app.state},
        id="day_trader_price_alerts",
        coalesce=True,
        replace_existing=True,
    )
    scheduler.start()
    app.state.scheduler = scheduler
    logger.info("APScheduler started (Daily 09:00 %s w/ catch-up + market-hours price alerts).", settings.TIMEZONE)

    catchup_task: Optional[asyncio.Task[Any]] = None
    if ptb_app is not None and settings.TELEGRAM_BOT_TOKEN:
        catchup_task = asyncio.create_task(maybe_catchup_morning_briefing(ptb_app, app_state=app.state))

    try:
        yield
    finally:
        if catchup_task is not None and not catchup_task.done():
            catchup_task.cancel()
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
    """UptimeRobot/cron keep-alive and Render healthcheck endpoint (throttles Neon probes + catches missed 9 AM briefings)."""
    now_ist = datetime.now(ZoneInfo(settings.TIMEZONE))
    today_ist = now_ist.date().isoformat()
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
    briefing_sent_today = getattr(app.state, "briefing_sent_date", None) == today_ist

    if ptb_app is not None and settings.TELEGRAM_BOT_TOKEN and now_ist.hour >= 9 and not briefing_sent_today:
        asyncio.create_task(maybe_catchup_morning_briefing(ptb_app, app_state=app.state))

    return {
        "status": "ok",
        "database": "connected" if db_ok else "degraded",
        "database_backend": backend,
        "database_error": db_err,
        "bot_configured": ptb_app is not None,
        "webhook_registered": bool(getattr(app.state, "webhook_registered", False)),
        "webhook_error": getattr(app.state, "webhook_error", None),
        "scheduler_running": bool(scheduler and scheduler.running),
        "briefing_sent_today": briefing_sent_today,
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
