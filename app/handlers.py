"""Telegram Bot CommandHandlers, inline interactive menus, and single-user authorization."""

from __future__ import annotations

import asyncio
import html
import logging
from datetime import date, datetime
from functools import wraps
from typing import Any, Callable, Coroutine, Optional
from zoneinfo import ZoneInfo

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Message, Update
from telegram.constants import ParseMode
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from app import config
from app.database import (
    add_authorized_user,
    add_holding,
    check_db_health,
    get_active_holdings,
    get_all_authorized_users,
    is_owner_user,
    is_user_authorized,
    remove_authorized_user,
)
from app.services.charts import (
    generate_allocation_donut_chart,
    generate_price_forecast_chart,
)
from app.services.ipo_service import fetch_active_ipos
from app.services.market_data import (
    calculate_rd_maturity,
    currency_symbol_for_ticker,
    fetch_company_quote_comparison,
    fetch_company_with_exchange_twin,
    fetch_gold_silver_rates,
    fetch_live_price,
    fetch_major_indices,
    fetch_psu_fd_rates,
    format_price,
    resolve_ticker,
    search_and_compare_companies,
)
from app.services.quant_engine import (
    SECTOR_UNIVERSES,
    analyze_macro_trends,
    analyze_stock,
    build_allocation_plan,
    screen_sector,
)
from app.services.tax_engine import (
    calculate_portfolio_symbol_tax,
    calculate_tax,
    infer_asset_type,
)

logger = logging.getLogger(__name__)


def _esc(value: Any) -> str:
    """Escape dynamic strings safely for Telegram HTML parse mode."""
    return html.escape(str(value))


def _set_awaiting(context: ContextTypes.DEFAULT_TYPE, mode: Optional[str]) -> None:
    """Safely set or clear interactive prompt state on context.user_data."""
    user_data = getattr(context, "user_data", None)
    if isinstance(user_data, dict):
        if mode is None:
            user_data.pop("awaiting", None)
        else:
            user_data["awaiting"] = mode


def _get_awaiting(context: ContextTypes.DEFAULT_TYPE) -> Optional[str]:
    user_data = getattr(context, "user_data", None)
    if isinstance(user_data, dict):
        return user_data.get("awaiting")
    return None


def _main_menu_keyboard() -> InlineKeyboardMarkup:
    """Interactive inline button dashboard for one-tap mobile navigation."""
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton("🔎 Search Company", callback_data="prompt:search"),
                InlineKeyboardButton("📊 Sensex & Nasdaq", callback_data="cmd:indices"),
            ],
            [
                InlineKeyboardButton("🔮 Predict Stock", callback_data="prompt:predict"),
                InlineKeyboardButton("🔍 Screen Sector", callback_data="prompt:screen"),
            ],
            [
                InlineKeyboardButton("📈 Macro Trends", callback_data="cmd:trends"),
                InlineKeyboardButton("🏦 Active IPOs", callback_data="cmd:ipo"),
            ],
            [
                InlineKeyboardButton("🪙 Gold / FD / RD", callback_data="cmd:rates"),
                InlineKeyboardButton("🥧 Capital Split", callback_data="prompt:allocate"),
            ],
            [
                InlineKeyboardButton("➕ Log Trade", callback_data="prompt:buy"),
                InlineKeyboardButton("💼 My Portfolio", callback_data="cmd:portfolio"),
            ],
            [
                InlineKeyboardButton("🧾 Tax Calculator", callback_data="prompt:tax"),
            ],
        ]
    )


def _back_to_menu_keyboard(extra_rows: Optional[list[list[InlineKeyboardButton]]] = None) -> InlineKeyboardMarkup:
    rows = list(extra_rows or [])
    rows.append([InlineKeyboardButton("🏠 Main Menu", callback_data="menu:home")])
    return InlineKeyboardMarkup(rows)


def _search_help_markup() -> InlineKeyboardMarkup:
    return _back_to_menu_keyboard(
        [
            [
                InlineKeyboardButton("BSE Sensex", callback_data="run:search:BSE Sensex"),
                InlineKeyboardButton("Nasdaq", callback_data="run:search:Nasdaq"),
                InlineKeyboardButton("Tata", callback_data="run:search:Tata"),
            ],
            [
                InlineKeyboardButton("Reliance", callback_data="run:search:Reliance"),
                InlineKeyboardButton("Infosys", callback_data="run:search:Infosys"),
                InlineKeyboardButton("Nvidia", callback_data="run:search:Nvidia"),
            ],
        ]
    )


def _predict_help_markup() -> InlineKeyboardMarkup:
    return _back_to_menu_keyboard(
        [
            [
                InlineKeyboardButton("BSE Sensex", callback_data="run:predict:^BSESN"),
                InlineKeyboardButton("Nasdaq", callback_data="run:predict:^IXIC"),
                InlineKeyboardButton("TCS.NS", callback_data="run:predict:TCS.NS"),
            ],
            [
                InlineKeyboardButton("INFY.NS", callback_data="run:predict:INFY.NS"),
                InlineKeyboardButton("RELIANCE.NS", callback_data="run:predict:RELIANCE.NS"),
                InlineKeyboardButton("NVDA", callback_data="run:predict:NVDA"),
            ],
        ]
    )


def _screen_help_markup() -> InlineKeyboardMarkup:
    return _back_to_menu_keyboard(
        [
            [
                InlineKeyboardButton("IT", callback_data="run:screen:IT"),
                InlineKeyboardButton("US_TECH", callback_data="run:screen:US_TECH"),
                InlineKeyboardButton("BANKING", callback_data="run:screen:BANKING"),
            ],
            [
                InlineKeyboardButton("PHARMA", callback_data="run:screen:PHARMA"),
                InlineKeyboardButton("AUTO", callback_data="run:screen:AUTO"),
                InlineKeyboardButton("FMCG", callback_data="run:screen:FMCG"),
            ],
            [
                InlineKeyboardButton("ENERGY", callback_data="run:screen:ENERGY"),
                InlineKeyboardButton("METALS", callback_data="run:screen:METALS"),
            ],
        ]
    )


def _allocate_help_markup() -> InlineKeyboardMarkup:
    return _back_to_menu_keyboard(
        [
            [
                InlineKeyboardButton("₹50K • Low Risk", callback_data="run:allocate:50000:low"),
                InlineKeyboardButton("₹1L • Moderate", callback_data="run:allocate:100000:moderate"),
            ],
            [
                InlineKeyboardButton("₹2.5L • High Risk", callback_data="run:allocate:250000:high"),
                InlineKeyboardButton("₹5L • Moderate", callback_data="run:allocate:500000:moderate"),
            ],
        ]
    )


def _tax_help_markup() -> InlineKeyboardMarkup:
    return _back_to_menu_keyboard(
        [
            [
                InlineKeyboardButton("Equity LTCG Sample", callback_data="run:tax:eq_ltcg"),
                InlineKeyboardButton("Equity STCG Sample", callback_data="run:tax:eq_stcg"),
            ],
            [
                InlineKeyboardButton("Gold ETF Sample", callback_data="run:tax:gold_stcg"),
                InlineKeyboardButton("FD + TDS Sample", callback_data="run:tax:fd_tds"),
            ],
        ]
    )


def authorized_only(
    func: Callable[[Update, ContextTypes.DEFAULT_TYPE], Coroutine[Any, Any, Any]],
) -> Callable[[Update, ContextTypes.DEFAULT_TYPE], Coroutine[Any, Any, Any]]:
    """Decorator enforcing Telegram access via env allowlist and DB authorized_users."""

    @wraps(func)
    async def wrapper(update: Update, context: ContextTypes.DEFAULT_TYPE, *args: Any, **kwargs: Any) -> Any:
        user = update.effective_user
        user_id = getattr(user, "id", None)
        allowed = await asyncio.to_thread(is_user_authorized, user_id)
        if not allowed:
            logger.warning("Unauthorized Telegram request blocked (user_id=%s)", user_id)
            cb_query = getattr(update, "callback_query", None)
            eff_msg = getattr(update, "effective_message", None)
            if cb_query is not None:
                await cb_query.answer("⛔ Unauthorized access.", show_alert=True)
            elif eff_msg is not None:
                if user_id is not None:
                    await eff_msg.reply_text(
                        "⛔ <b>Access Restricted</b>\n\n"
                        f"Your Telegram User ID is: <code>{user_id}</code>\n"
                        "Share this ID with the bot owner so they can authorize you:\n"
                        f"<code>/allow {user_id}</code>",
                        parse_mode=ParseMode.HTML,
                    )
                else:
                    await eff_msg.reply_text("⛔ Unauthorized access.")
            return None
        return await func(update, context, *args, **kwargs)

    return wrapper


def owner_only(
    func: Callable[[Update, ContextTypes.DEFAULT_TYPE], Coroutine[Any, Any, Any]],
) -> Callable[[Update, ContextTypes.DEFAULT_TYPE], Coroutine[Any, Any, Any]]:
    """Decorator restricting admin commands (/allow, /revoke, /users) to the primary owner."""

    @wraps(func)
    async def wrapper(update: Update, context: ContextTypes.DEFAULT_TYPE, *args: Any, **kwargs: Any) -> Any:
        user = update.effective_user
        user_id = getattr(user, "id", None)
        if not is_owner_user(user_id):
            eff_msg = getattr(update, "effective_message", None)
            if eff_msg is not None:
                await eff_msg.reply_text("⛔ Only the bot owner can manage authorized users.")
            return None
        return await func(update, context, *args, **kwargs)

    return wrapper


def _build_start_text(holdings_count: int, db_ok: bool, db_err: Optional[str], is_owner: bool = False) -> str:
    """Build clean mobile-friendly /start dashboard text with tap-to-copy examples."""
    lines = [
        "<b>Arth-AI — Personal Wealth, Stock &amp; Tax Assistant</b>",
        f"💼 <b>Tracked Holdings:</b> {holdings_count} active  |  ⏰ <b>Briefing:</b> Mon–Fri 9:00 AM IST",
    ]
    if not db_ok:
        lines.append(f"⚠️ <i>Storage temporarily unavailable ({_esc(db_err or 'retrying')})</i>")

    lines.extend(
        [
            "",
            "👇 <b>Tap a button below</b> or copy/tap any example:",
            "",
            "• <b>Search Company &amp; Day Compare</b> → /search",
            "   Ex: <code>/search Tata</code> or <code>/search BSE Sensex</code>",
            "• <b>BSE Sensex &amp; Nasdaq Live</b> → /indices",
            "• <b>Stock Forecast &amp; Chart</b> → /predict",
            "   Ex: <code>/predict TCS</code> or <code>/predict NVDA</code>",
            "• <b>Fundamental Screener</b> → /screen",
            "   Ex: <code>/screen IT</code> or <code>/screen US_TECH</code>",
            "• <b>Sector Momentum</b> → /trends",
            "• <b>Active Mainboard IPOs</b> → /ipo",
            "• <b>Gold, Silver &amp; PSU FD/RD</b> → /rates",
            "• <b>Asset Allocation Chart</b> → /allocate",
            "   Ex: <code>/allocate 100000 moderate</code>",
            "• <b>Log a Buy Trade</b> → /buy",
            "   Ex: <code>/buy INFY.NS 20 1520 2024-06-10</code>",
            "• <b>Live Portfolio P&amp;L</b> → /portfolio",
            "• <b>Budget 2024 Tax Calc</b> → /tax",
            "   Ex: <code>/tax INFY.NS</code> or <code>/tax 1500 2100 50 400 equity</code>",
        ]
    )
    if is_owner:
        lines.append("• <b>Family Access</b> → /users  |  <code>/allow &lt;id&gt; Father</code>")
    return "\n".join(lines)


@authorized_only
async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /start and /help: display interactive menu + examples (verifies DB silently)."""
    _set_awaiting(context, None)
    user_id = getattr(update.effective_user, "id", None)
    db_ok, _, db_err = await asyncio.to_thread(check_db_health)
    holdings = await asyncio.to_thread(get_active_holdings, None, user_id) if db_ok else []
    msg = _build_start_text(len(holdings), db_ok, db_err, is_owner=is_owner_user(user_id))
    await update.effective_message.reply_text(
        msg,
        parse_mode=ParseMode.HTML,
        reply_markup=_main_menu_keyboard(),
    )


async def _execute_predict(target_msg: Message, raw_ticker: str) -> None:
    status_msg = await target_msg.reply_text(
        f"⏳ Running quant &amp; Ridge 15D forecast for <b>{_esc(raw_ticker.upper())}</b>...",
        parse_mode=ParseMode.HTML,
    )
    try:
        analysis = await asyncio.to_thread(analyze_stock, raw_ticker)
        chart_buf = await asyncio.to_thread(
            generate_price_forecast_chart,
            symbol=analysis["symbol"],
            dates=analysis["chart_data"]["dates"],
            closes=analysis["chart_data"]["closes"],
            dma_20=analysis["chart_data"]["dma_20"],
            dma_50=analysis["chart_data"]["dma_50"],
            forecast_dates=analysis["chart_data"]["forecast_dates"],
            forecast_prices=analysis["chart_data"]["forecast_prices"],
            signal=analysis["signal"],
            current_price=analysis["current_price"],
            target_price=analysis["target_15d"],
            rsi=analysis["rsi_14"],
            support=analysis["support"],
            resistance=analysis["resistance"],
            currency=analysis["currency"],
        )

        cur = _esc(analysis["currency"])
        pe_str = f"{analysis['pe_ratio']:.2f}" if analysis["pe_ratio"] is not None else "N/A"
        roe_str = f"{analysis['roe_pct']:.1f}%" if analysis["roe_pct"] is not None else "N/A"
        de_str = f"{analysis['debt_to_equity_ratio']:.2f}" if analysis["debt_to_equity_ratio"] is not None else "N/A"

        caption = (
            f"<b>{_esc(analysis['name'])} ({_esc(analysis['symbol'])})</b>\n"
            f"<b>Signal:</b> {_esc(analysis['signal'].upper())}  |  "
            f"<b>CMP:</b> {cur} {analysis['current_price']:,.2f}\n"
            f"<b>15D Target:</b> {cur} {analysis['target_15d']:,.2f} ({analysis['upside_pct']:+.2f}%)\n"
            f"<b>RSI(14):</b> {analysis['rsi_14']:.1f}  |  <b>MACD:</b> {analysis['macd']:+.2f} "
            f"(Sig {analysis['macd_signal']:+.2f})\n"
            f"<b>20-DMA:</b> {cur} {analysis['dma_20']:,.2f}  |  "
            f"<b>50-DMA:</b> {cur} {analysis['dma_50']:,.2f}\n"
            f"<b>Support / Resistance:</b> {cur} {analysis['support']:,.2f} / {cur} {analysis['resistance']:,.2f}\n"
            f"<b>Fundamentals:</b> P/E {pe_str}  •  ROE {roe_str}  •  D/E {de_str}"
        )
        sentiment = analysis.get("sentiment") or {}
        if sentiment.get("sentiment") and sentiment["sentiment"] != "N/A":
            caption += f"\n<b>Finnhub News Sentiment:</b> {_esc(sentiment['sentiment'])}"

        safe_sym = analysis["symbol"][:24]
        markup = _back_to_menu_keyboard(
            [
                [
                    InlineKeyboardButton("🔄 Refresh", callback_data=f"run:predict:{safe_sym}"),
                    InlineKeyboardButton("🔮 Another Stock", callback_data="prompt:predict"),
                ]
            ]
        )

        await target_msg.reply_photo(
            photo=chart_buf,
            caption=caption[:1020],
            parse_mode=ParseMode.HTML,
            reply_markup=markup,
        )
        await status_msg.delete()
    except Exception as exc:
        logger.exception("/predict failed for %s", raw_ticker)
        await status_msg.edit_text(
            f"❌ Could not analyze <b>{_esc(raw_ticker.upper())}</b>: {_esc(exc)}\n\n"
            f"Try e.g. <code>/predict TCS.NS</code> or <code>/predict NVDA</code>",
            parse_mode=ParseMode.HTML,
            reply_markup=_predict_help_markup(),
        )


def _predict_usage_text() -> str:
    return (
        "<b>🔮 Stock Technicals &amp; 15-Day Forecast</b>\n\n"
        "<b>How to use:</b>\n"
        "• Indian stocks (auto-adds <code>.NS</code>): <code>/predict TCS</code> or <code>/predict RELIANCE.NS</code>\n"
        "• US stocks: <code>/predict NVDA</code> or <code>/predict AAPL</code>\n\n"
        "<i>Tap a quick example below, or just reply with any ticker symbol (e.g.</i> <code>INFY</code><i>):</i>"
    )


@authorized_only
async def predict_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /predict <ticker>: send technical/ML analysis and dark-mode price+forecast PNG."""
    if not context.args:
        _set_awaiting(context, "predict")
        await update.effective_message.reply_text(
            _predict_usage_text(),
            parse_mode=ParseMode.HTML,
            reply_markup=_predict_help_markup(),
        )
        return

    _set_awaiting(context, None)
    await _execute_predict(update.effective_message, context.args[0].strip())


async def _execute_screen(target_msg: Message, sector_input: str) -> None:
    status_msg = await target_msg.reply_text(
        f"🔍 Screening <b>{_esc(sector_input.upper())}</b> fundamentals...",
        parse_mode=ParseMode.HTML,
    )
    try:
        result = await asyncio.to_thread(screen_sector, sector_input)
        picks = result.get("top_picks", [])
        if not picks:
            await status_msg.edit_text(
                f"No companies passed screening criteria in <b>{_esc(result['sector'])}</b> right now.",
                parse_mode=ParseMode.HTML,
                reply_markup=_screen_help_markup(),
            )
            return

        lines = [
            f"<b>Top Fundamental Picks — {_esc(result['sector'])}</b>",
            f"<i>Filter: ROE &gt; 15% • D/E &lt; 1.0 • Positive EPS Growth "
            f"(Strict matches: {result['strict_count']}/{result['screened_count']})</i>\n",
        ]
        for idx, item in enumerate(picks, start=1):
            cur = _esc(item.get("currency", "Rs"))
            price_s = f"{cur} {item['current_price']:,.2f}" if item.get("current_price") is not None else "N/A"
            roe_s = f"{item['roe_pct']:.1f}%" if item.get("roe_pct") is not None else "N/A"
            de_s = f"{item['debt_to_equity_ratio']:.2f}" if item.get("debt_to_equity_ratio") is not None else "N/A"
            eps_s = f"{item['eps_growth_pct']:+.1f}%" if item.get("eps_growth_pct") is not None else "N/A"
            pe_s = f"{item['pe_ratio']:.1f}" if item.get("pe_ratio") is not None else "N/A"

            lines.append(
                f"<b>{idx}. {_esc(item['name'])} ({_esc(item['symbol'])})</b>\n"
                f"   CMP: {price_s}  |  ROE: {roe_s}  |  D/E: {de_s}  |  EPS Growth: {eps_s}  |  P/E: {pe_s}"
            )

        if not result.get("strict_criteria_met_for_all"):
            lines.append("\n<i>Note: Includes top near-qualifying sector leaders where Yahoo Finance data was sparse or D/E &gt;= 1.0.</i>")

        buttons = [
            [
                InlineKeyboardButton(f"🔮 Predict {p['symbol']}", callback_data=f"run:predict:{p['symbol'][:24]}")
                for p in picks[:2]
            ]
        ]
        await status_msg.edit_text(
            "\n".join(lines),
            parse_mode=ParseMode.HTML,
            reply_markup=_back_to_menu_keyboard(buttons),
        )
    except Exception as exc:
        logger.exception("/screen failed for %s", sector_input)
        await status_msg.edit_text(
            f"❌ Screening failed: {_esc(exc)}",
            parse_mode=ParseMode.HTML,
            reply_markup=_screen_help_markup(),
        )


def _screen_usage_text() -> str:
    sectors_list = ", ".join(sorted(SECTOR_UNIVERSES.keys()))
    return (
        "<b>🔍 Fundamental Stock Screener</b>\n"
        "<i>Screens for ROE &gt; 15%, Debt/Equity &lt; 1.0, and positive EPS growth.</i>\n\n"
        "<b>Examples:</b>\n"
        "• <code>/screen IT</code>\n"
        "• <code>/screen US_TECH</code>\n"
        "• <code>/screen PHARMA</code>\n"
        f"<b>Supported:</b> {_esc(sectors_list)}\n\n"
        "<i>Tap a sector button below or reply with a sector name:</i>"
    )


@authorized_only
async def screen_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /screen <sector>: filter sector stocks by ROE > 15%, D/E < 1.0, EPS growth > 0."""
    if not context.args:
        _set_awaiting(context, "screen")
        await update.effective_message.reply_text(
            _screen_usage_text(),
            parse_mode=ParseMode.HTML,
            reply_markup=_screen_help_markup(),
        )
        return

    _set_awaiting(context, None)
    await _execute_screen(update.effective_message, "_".join(context.args))


async def _execute_trends(target_msg: Message) -> None:
    status_msg = await target_msg.reply_text(
        "📈 Analyzing 30D &amp; 90D momentum across global &amp; Indian sectors...",
        parse_mode=ParseMode.HTML,
    )
    try:
        data = await asyncio.to_thread(analyze_macro_trends)
        ranked = data.get("ranked_sectors", [])
        if not ranked:
            await status_msg.edit_text(
                "❌ Unable to fetch sector ETF momentum right now.",
                reply_markup=_back_to_menu_keyboard(),
            )
            return

        top = data["top_sector"]
        lines = [
            "<b>Global &amp; Indian Macro Sector Trends</b>",
            f"🏆 <b>Strongest Domain:</b> {_esc(top['label'])} (<code>{_esc(top['symbol'])}</code>) "
            f"[30D: {top['ret_30d_pct']:+.2f}%, 90D: {top['ret_90d_pct']:+.2f}%]\n",
        ]
        for idx, row in enumerate(ranked, start=1):
            trend_icon = "🟢" if row["above_50dma"] else "🟡"
            lines.append(
                f"{idx}. {trend_icon} <b>{_esc(row['symbol'])}</b> ({_esc(row['label'])})\n"
                f"    30D: <b>{row['ret_30d_pct']:+.2f}%</b>  |  90D: <b>{row['ret_90d_pct']:+.2f}%</b>  |  "
                f"Score: {row['momentum_score']:+.1f}"
            )

        macro_news = data.get("macro_news") or []
        if macro_news:
            lines.append("\n<b>Finnhub Macro Cues:</b>")
            for news in macro_news[:2]:
                lines.append(f"• {_esc(news['headline'])}")

        await status_msg.edit_text(
            "\n".join(lines),
            parse_mode=ParseMode.HTML,
            reply_markup=_back_to_menu_keyboard(
                [[InlineKeyboardButton("🔄 Refresh Trends", callback_data="cmd:trends")]]
            ),
        )
    except Exception as exc:
        logger.exception("/trends failed")
        await status_msg.edit_text(
            f"❌ Trends analysis failed: {_esc(exc)}",
            parse_mode=ParseMode.HTML,
            reply_markup=_back_to_menu_keyboard(),
        )


@authorized_only
async def trends_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /trends: compare 30D/90D momentum across global and Indian sector ETFs."""
    _set_awaiting(context, None)
    await _execute_trends(update.effective_message)


async def _execute_ipo(target_msg: Message) -> None:
    status_msg = await target_msg.reply_text("🏦 Checking NSE Mainboard IPO feeds...")
    try:
        payload, cache_source = await asyncio.to_thread(fetch_active_ipos)
        ipos = payload.get("ipos", [])
        feed_status = payload.get("feed_status", "NSE Feed")

        lines = [
            "<b>NSE Mainboard IPO Tracker</b>",
            f"<i>Source: {_esc(feed_status)} ({_esc(cache_source)})</i>\n",
        ]
        if not ipos:
            lines.append(
                "No active Mainboard IPOs found in the current feed.\n"
                "Evaluation benchmarks used: QIB &gt; 10x, Fresh Issue &gt;= 60%, P/E discount vs peers."
            )
        else:
            for ipo in ipos:
                qib_s = f"{ipo['qib_subscription']:.2f}x" if ipo.get("qib_subscription") is not None else "TBA"
                nii_s = f"{ipo['nii_subscription']:.2f}x" if ipo.get("nii_subscription") is not None else "TBA"
                ret_s = f"{ipo['retail_subscription']:.2f}x" if ipo.get("retail_subscription") is not None else "TBA"
                notes_s = " | ".join(ipo.get("analysis_notes") or [])
                lines.append(
                    f"• <b>{_esc(ipo['name'])}</b> — <b>{_esc(ipo['verdict'])}</b>\n"
                    f"  Band: {_esc(ipo['price_band'])}  |  Size: {_esc(ipo['issue_size'])}  |  {_esc(ipo['dates'])}\n"
                    f"  Sub: QIB {qib_s} • NII {nii_s} • Retail {ret_s}\n"
                    f"  <i>{_esc(notes_s)}</i>"
                )

        await status_msg.edit_text(
            "\n".join(lines),
            parse_mode=ParseMode.HTML,
            reply_markup=_back_to_menu_keyboard(
                [[InlineKeyboardButton("🔄 Refresh IPOs", callback_data="cmd:ipo")]]
            ),
        )
    except Exception as exc:
        logger.exception("/ipo failed")
        await status_msg.edit_text(
            f"❌ IPO lookup failed: {_esc(exc)}",
            parse_mode=ParseMode.HTML,
            reply_markup=_back_to_menu_keyboard(),
        )


@authorized_only
async def ipo_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /ipo: evaluate active NSE Mainboard IPOs on QIB, Fresh/OFS & P/E."""
    _set_awaiting(context, None)
    await _execute_ipo(update.effective_message)


async def _execute_rates(target_msg: Message) -> None:
    status_msg = await target_msg.reply_text(
        "🪙 Fetching Gold/Silver ETFs &amp; PSU FD rates...",
        parse_mode=ParseMode.HTML,
    )
    try:
        metals, (fd_rates, fd_source) = await asyncio.gather(
            asyncio.to_thread(fetch_gold_silver_rates),
            asyncio.to_thread(fetch_psu_fd_rates),
        )

        def _fmt_etf(price: Any, chg: Any) -> str:
            if price is None:
                return "Unavailable"
            chg_s = f" ({chg:+.2f}%)" if chg is not None else ""
            return f"Rs {price:,.2f}{chg_s}"

        lines = [
            "<b>Gold, Silver &amp; Indian Fixed-Income Rates</b>\n",
            "<b>Precious Metals (NSE ETFs + Spot Backup):</b>",
            f"• <b>GOLDBEES.NS:</b> {_fmt_etf(metals['goldbees_price'], metals['goldbees_change_pct'])}",
            f"• <b>SILVERBEES.NS:</b> {_fmt_etf(metals['silverbees_price'], metals['silverbees_change_pct'])}",
        ]
        if metals.get("spot_xau_usd") or metals.get("spot_xag_usd"):
            lines.append(
                f"• Global Spot (Gold-API): Gold ${metals.get('spot_xau_usd') or 'N/A'}/oz  |  "
                f"Silver ${metals.get('spot_xag_usd') or 'N/A'}/oz"
            )

        lines.append(f"\n<b>Top Indian PSU Bank FD Rates</b> <i>({_esc(fd_source)})</i>:")
        for fd in fd_rates:
            lines.append(
                f"• <b>{_esc(fd['bank'])}</b>: {fd['rate_pct']:.2f}% p.a. "
                f"(Sr: {fd['senior_rate_pct']:.2f}%) — {_esc(fd['tenure'])}"
            )

        best_rate = fd_rates[0]["rate_pct"] if fd_rates else 7.10
        rd_1y = calculate_rd_maturity(10_000.0, best_rate, 12)
        rd_3y = calculate_rd_maturity(10_000.0, best_rate, 36)

        lines.append(
            f"\n<b>RD Maturity Calculator (Rs 10,000/mo @ {best_rate:.2f}% p.a., Quarterly Compounding):</b>\n"
            f"• <b>1 Year (12m):</b> Invested Rs {rd_1y['total_deposited']:,.0f} → "
            f"Maturity <b>Rs {rd_1y['maturity_amount']:,.0f}</b> (+Rs {rd_1y['interest_earned']:,.0f})\n"
            f"• <b>3 Years (36m):</b> Invested Rs {rd_3y['total_deposited']:,.0f} → "
            f"Maturity <b>Rs {rd_3y['maturity_amount']:,.0f}</b> (+Rs {rd_3y['interest_earned']:,.0f})"
        )

        await status_msg.edit_text(
            "\n".join(lines),
            parse_mode=ParseMode.HTML,
            reply_markup=_back_to_menu_keyboard(
                [[InlineKeyboardButton("🔄 Refresh Rates", callback_data="cmd:rates")]]
            ),
        )
    except Exception as exc:
        logger.exception("/rates failed")
        await status_msg.edit_text(
            f"❌ Rates lookup failed: {_esc(exc)}",
            parse_mode=ParseMode.HTML,
            reply_markup=_back_to_menu_keyboard(),
        )


@authorized_only
async def rates_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /rates: Gold/Silver ETFs, top PSU Bank FD rates, and quarterly-compounded RD returns."""
    _set_awaiting(context, None)
    await _execute_rates(update.effective_message)


async def _execute_allocate(target_msg: Message, raw_amount: str, raw_risk: str) -> None:
    try:
        amount = float(raw_amount.replace(",", "").strip())
        plan = build_allocation_plan(amount, raw_risk.strip().lower())
        chart_buf = await asyncio.to_thread(
            generate_allocation_donut_chart,
            amount=plan["amount"],
            risk=plan["risk"],
            allocations=plan["allocations"],
            currency="Rs",
        )

        lines = [
            f"<b>Asset Allocation Plan — Rs {plan['amount']:,.0f} ({_esc(plan['risk'].title())} Risk)</b>\n"
        ]
        for bucket in plan["allocations"]:
            lines.append(
                f"• <b>{_esc(bucket['label'])}:</b> {bucket['pct']:.0f}% → <b>Rs {bucket['amount']:,.0f}</b>"
            )

        await target_msg.reply_photo(
            photo=chart_buf,
            caption="\n".join(lines)[:1020],
            parse_mode=ParseMode.HTML,
            reply_markup=_back_to_menu_keyboard(
                [[InlineKeyboardButton("🥧 Try Another Split", callback_data="prompt:allocate")]]
            ),
        )
    except ValueError as exc:
        await target_msg.reply_text(
            f"⚠️ {_esc(exc)}\n\nExample: <code>/allocate 100000 moderate</code>",
            parse_mode=ParseMode.HTML,
            reply_markup=_allocate_help_markup(),
        )
    except Exception as exc:
        logger.exception("/allocate failed")
        await target_msg.reply_text(
            f"❌ Allocation error: {_esc(exc)}",
            parse_mode=ParseMode.HTML,
            reply_markup=_allocate_help_markup(),
        )


def _allocate_usage_text() -> str:
    return (
        "<b>🥧 Capital Allocation &amp; Donut Chart</b>\n\n"
        "<b>Format:</b> <code>/allocate &lt;amount&gt; &lt;risk&gt;</code>\n"
        "<b>Risk options:</b> <code>low</code>, <code>moderate</code>, <code>high</code>\n\n"
        "<b>Examples:</b>\n"
        "• <code>/allocate 100000 moderate</code>\n"
        "• <code>/allocate 500000 high</code>\n"
        "• <code>/allocate 50000 low</code>\n\n"
        "<i>Tap a preset below or reply with amount &amp; risk (e.g.</i> <code>150000 moderate</code><i>):</i>"
    )


@authorized_only
async def allocate_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /allocate <amount> <risk>: split capital and attach dark-mode Donut PNG chart."""
    if len(context.args) < 2:
        _set_awaiting(context, "allocate")
        await update.effective_message.reply_text(
            _allocate_usage_text(),
            parse_mode=ParseMode.HTML,
            reply_markup=_allocate_help_markup(),
        )
        return

    _set_awaiting(context, None)
    await _execute_allocate(update.effective_message, context.args[0], context.args[1])


async def _execute_buy(target_msg: Message, args: list[str], user_id: Optional[int] = None) -> None:
    raw_symbol = args[0].strip()
    try:
        qty = float(args[1].replace(",", ""))
        buy_price = float(args[2].replace(",", ""))
        if qty <= 0 or buy_price <= 0:
            raise ValueError("Quantity and buy price must be greater than 0.")

        if len(args) >= 4:
            buy_date = date.fromisoformat(args[3].strip())
        else:
            buy_date = datetime.now(ZoneInfo(config.settings.TIMEZONE)).date()

        resolved_sym = await asyncio.to_thread(resolve_ticker, raw_symbol)
        asset_type = infer_asset_type(resolved_sym)

        holding = await asyncio.to_thread(
            add_holding,
            symbol=resolved_sym,
            asset_type=asset_type,
            buy_price=buy_price,
            quantity=qty,
            buy_date=buy_date,
            telegram_user_id=user_id,
        )

        cur = _esc(currency_symbol_for_ticker(resolved_sym))
        invested = qty * buy_price
        await target_msg.reply_text(
            f"✅ <b>Trade Logged (#{holding.id})</b>\n"
            f"• <b>Symbol:</b> {_esc(holding.symbol)} ({_esc(holding.asset_type)})\n"
            f"• <b>Quantity:</b> {holding.quantity:g} @ {cur} {holding.buy_price:,.2f}\n"
            f"• <b>Invested:</b> {cur} {invested:,.2f}\n"
            f"• <b>Buy Date:</b> {holding.buy_date.isoformat()}",
            parse_mode=ParseMode.HTML,
            reply_markup=_back_to_menu_keyboard(
                [
                    [
                        InlineKeyboardButton("💼 View Portfolio", callback_data="cmd:portfolio"),
                        InlineKeyboardButton("➕ Log Another", callback_data="prompt:buy"),
                    ]
                ]
            ),
        )
    except ValueError as exc:
        await target_msg.reply_text(
            f"⚠️ Invalid input: {_esc(exc)}\n\nExample: <code>/buy INFY.NS 20 1520 2024-06-10</code>",
            parse_mode=ParseMode.HTML,
            reply_markup=_back_to_menu_keyboard(),
        )
    except Exception as exc:
        logger.exception("/buy failed")
        await target_msg.reply_text(
            f"❌ Could not save trade: {_esc(exc)}",
            parse_mode=ParseMode.HTML,
            reply_markup=_back_to_menu_keyboard(),
        )


def _buy_usage_text() -> str:
    return (
        "<b>➕ Log a Trade to Your Portfolio</b>\n\n"
        "<b>Format:</b> <code>/buy &lt;symbol&gt; &lt;qty&gt; &lt;buy_price&gt; [YYYY-MM-DD]</code>\n"
        "<i>(Date is optional and defaults to today IST.)</i>\n\n"
        "<b>Examples:</b>\n"
        "• <code>/buy INFY.NS 20 1520 2024-06-10</code>\n"
        "• <code>/buy TCS 5 4100</code>\n"
        "• <code>/buy GOLDBEES.NS 100 60.50 2025-01-15</code>\n\n"
        "<i>Reply directly with:</i> <code>TCS 10 4000</code> <i>(or tap /buy example above):</i>"
    )


@authorized_only
async def buy_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /buy <symbol> <qty> <buy_price> [YYYY-MM-DD]: log purchase to portfolio_holdings."""
    if len(context.args) < 3:
        _set_awaiting(context, "buy")
        await update.effective_message.reply_text(
            _buy_usage_text(),
            parse_mode=ParseMode.HTML,
            reply_markup=_back_to_menu_keyboard(),
        )
        return

    _set_awaiting(context, None)
    user_id = getattr(update.effective_user, "id", None)
    await _execute_buy(update.effective_message, list(context.args), user_id=user_id)


async def _execute_portfolio(target_msg: Message, user_id: Optional[int] = None) -> None:
    try:
        holdings = await asyncio.to_thread(get_active_holdings, None, user_id)
        if not holdings:
            await target_msg.reply_text(
                "📭 Your portfolio is empty right now.\n\n"
                "<b>Log your first trade like this:</b>\n"
                "• <code>/buy INFY.NS 20 1520 2024-06-10</code>\n"
                "• <code>/buy TCS 5 4100</code>",
                parse_mode=ParseMode.HTML,
                reply_markup=_back_to_menu_keyboard(
                    [[InlineKeyboardButton("➕ Log a Trade", callback_data="prompt:buy")]]
                ),
            )
            return

        status_msg = await target_msg.reply_text("💼 Fetching live market valuations...")
        today_ist = datetime.now(ZoneInfo(config.settings.TIMEZONE)).date()

        unique_symbols = sorted({h.symbol for h in holdings})
        price_results = await asyncio.gather(
            *[asyncio.to_thread(fetch_live_price, sym) for sym in unique_symbols]
        )
        live_prices = {sym: res[0] for sym, res in zip(unique_symbols, price_results)}

        lines = ["<b>Active Portfolio Holdings</b>\n"]
        total_invested_inr = 0.0
        total_current_inr = 0.0
        has_inr = False

        for h in holdings:
            cmp_val = live_prices.get(h.symbol)
            cur = _esc(currency_symbol_for_ticker(h.symbol))
            invested = h.buy_price * h.quantity
            days_held = max(0, (today_ist - h.buy_date).days)

            if cmp_val is not None:
                curr_val = cmp_val * h.quantity
                pnl = curr_val - invested
                pnl_pct = (pnl / invested * 100.0) if invested else 0.0
                icon = "🟢" if pnl >= 0 else "🔴"
                cmp_str = f"{cur} {cmp_val:,.2f}"
                pnl_str = f"{cur} {pnl:+,.2f} ({pnl_pct:+.2f}%)"
                if cur == "Rs":
                    has_inr = True
                    total_invested_inr += invested
                    total_current_inr += curr_val
            else:
                icon = "⚪"
                cmp_str = "N/A"
                pnl_str = "CMP unavailable"

            lines.append(
                f"{icon} <b>{_esc(h.symbol)}</b> × {h.quantity:g} ({days_held}d)\n"
                f"   Buy: {cur} {h.buy_price:,.2f}  |  CMP: {cmp_str}  |  P&amp;L: <b>{pnl_str}</b>"
            )

        if has_inr and total_invested_inr > 0:
            net_pnl = total_current_inr - total_invested_inr
            net_pct = (net_pnl / total_invested_inr) * 100.0
            lines.append(
                f"\n<b>INR Portfolio Summary:</b>\n"
                f"Invested: Rs {total_invested_inr:,.2f}  →  Current: <b>Rs {total_current_inr:,.2f}</b>\n"
                f"Unrealized P&amp;L: <b>Rs {net_pnl:+,.2f} ({net_pct:+.2f}%)</b>"
            )

        tax_buttons = [
            [
                InlineKeyboardButton("🔄 Refresh", callback_data="cmd:portfolio"),
                InlineKeyboardButton("➕ Log Trade", callback_data="prompt:buy"),
            ]
        ]
        if unique_symbols:
            first_sym = unique_symbols[0][:24]
            tax_buttons.append(
                [InlineKeyboardButton(f"🧾 Tax for {first_sym}", callback_data=f"run:tax:sym:{first_sym}")]
            )

        await status_msg.edit_text(
            "\n".join(lines),
            parse_mode=ParseMode.HTML,
            reply_markup=_back_to_menu_keyboard(tax_buttons),
        )
    except Exception as exc:
        logger.exception("/portfolio failed")
        await target_msg.reply_text(
            f"❌ Portfolio lookup failed: {_esc(exc)}",
            parse_mode=ParseMode.HTML,
            reply_markup=_back_to_menu_keyboard(),
        )


@authorized_only
async def portfolio_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /portfolio: display all active holdings with live CMP, unrealized P&L, and holding days."""
    _set_awaiting(context, None)
    user_id = getattr(update.effective_user, "id", None)
    await _execute_portfolio(update.effective_message, user_id=user_id)


async def _execute_tax(target_msg: Message, args: list[str], user_id: Optional[int] = None) -> None:
    if len(args) == 1:
        raw_symbol = args[0].strip()
        try:
            resolved_sym = await asyncio.to_thread(resolve_ticker, raw_symbol)
            holdings = await asyncio.to_thread(get_active_holdings, raw_symbol, user_id)
            if not holdings and resolved_sym != raw_symbol.upper():
                holdings = await asyncio.to_thread(get_active_holdings, resolved_sym, user_id)
            if not holdings:
                await target_msg.reply_text(
                    f"No active holdings found for <b>{_esc(raw_symbol.upper())}</b>.\n\n"
                    f"Log one with <code>/buy {_esc(resolved_sym)} 10 1500</code> or calculate directly:\n"
                    f"• <code>/tax 1500 2100 50 400 equity</code>",
                    parse_mode=ParseMode.HTML,
                    reply_markup=_tax_help_markup(),
                )
                return

            cmp_val, _, _ = await asyncio.to_thread(fetch_live_price, holdings[0].symbol)
            if cmp_val is None:
                await target_msg.reply_text(
                    f"❌ Live CMP unavailable for {_esc(holdings[0].symbol)}. Pass prices explicitly via "
                    f"<code>/tax 1500 2100 50 400 equity</code>.",
                    parse_mode=ParseMode.HTML,
                    reply_markup=_tax_help_markup(),
                )
                return

            summary = calculate_portfolio_symbol_tax(holdings, current_price=cmp_val)
            cur = _esc(currency_symbol_for_ticker(holdings[0].symbol))
            lines = [
                f"<b>Liquidation Tax Estimate — {_esc(holdings[0].symbol)} @ {cur} {cmp_val:,.2f}</b>\n"
            ]
            for idx, lot in enumerate(summary["lots"], start=1):
                res = lot["result"]
                lines.append(
                    f"• Lot #{idx} ({lot['buy_date']}, {lot['holding_days']}d, {res.gain_type}): "
                    f"P&amp;L {cur} {res.gross_profit:+,.2f} | Tax {cur} {res.tax_amount:,.2f} ({res.tax_rate_pct:.1f}%)"
                )

            lines.append(
                f"\n<b>Total Invested:</b> {cur} {summary['total_invested']:,.2f}\n"
                f"<b>Gross Profit:</b> {cur} {summary['total_gross_profit']:+,.2f}\n"
                f"<b>LTCG Exemption Applied:</b> {cur} {summary['total_exemption_used']:,.2f}\n"
                f"<b>Estimated Tax:</b> {cur} {summary['total_tax']:,.2f}\n"
                f"<b>Net Take-Home Profit:</b> {cur} {summary['total_net_profit']:+,.2f}\n"
                f"<b>Net Take-Home Value:</b> {cur} {summary['net_take_home_value']:,.2f}"
            )
            for warn in summary["tds_warnings"]:
                lines.append(f"\n⚠️ <b>{_esc(warn)}</b>")

            await target_msg.reply_text(
                "\n".join(lines),
                parse_mode=ParseMode.HTML,
                reply_markup=_back_to_menu_keyboard(
                    [[InlineKeyboardButton("🧾 New Tax Calc", callback_data="prompt:tax")]]
                ),
            )
            return
        except Exception as exc:
            logger.exception("/tax symbol mode failed")
            await target_msg.reply_text(
                f"❌ Tax calculation failed: {_esc(exc)}",
                parse_mode=ParseMode.HTML,
                reply_markup=_tax_help_markup(),
            )
            return

    if len(args) in (4, 5):
        try:
            buy_price = float(args[0].replace(",", ""))
            sell_price = float(args[1].replace(",", ""))
            qty = float(args[2].replace(",", ""))
            days = int(args[3])
            asset_type = args[4] if len(args) == 5 else "equity"

            res = calculate_tax(
                buy_price=buy_price,
                sell_price=sell_price,
                quantity=qty,
                holding_days=days,
                asset_type=asset_type,
            )

            lines = [
                f"<b>Indian Liquidation Tax Calculator ({_esc(res.asset_type.upper())} — {_esc(res.gain_type)})</b>\n",
                f"• <b>Invested:</b> Rs {res.invested_amount:,.2f}",
                f"• <b>Sale Value:</b> Rs {res.sale_value:,.2f}",
                f"• <b>Gross Profit:</b> Rs {res.gross_profit:+,.2f} ({res.holding_days} days)",
                f"• <b>Exemption Applied:</b> Rs {res.exemption_applied:,.2f}",
                f"• <b>Taxable Gain:</b> Rs {res.taxable_gain:,.2f}",
                f"• <b>Tax ({res.tax_rate_pct:.1f}%):</b> <b>Rs {res.tax_amount:,.2f}</b>",
                f"• <b>Net Take-Home Profit:</b> <b>Rs {res.net_profit:+,.2f}</b>",
                f"• <b>Net Take-Home Value:</b> Rs {res.net_take_home_value:,.2f}",
                f"\n<i>{_esc(res.notes)}</i>",
            ]
            if res.tds_warning and res.tds_message:
                lines.append(f"\n⚠️ <b>{_esc(res.tds_message)}</b>")

            await target_msg.reply_text(
                "\n".join(lines),
                parse_mode=ParseMode.HTML,
                reply_markup=_back_to_menu_keyboard(
                    [[InlineKeyboardButton("🧾 Try Another", callback_data="prompt:tax")]]
                ),
            )
            return
        except ValueError as exc:
            await target_msg.reply_text(
                f"⚠️ Invalid tax input: {_esc(exc)}\n\nExample: <code>/tax 1500 2100 50 400 equity</code>",
                parse_mode=ParseMode.HTML,
                reply_markup=_tax_help_markup(),
            )
            return

    await target_msg.reply_text(
        _tax_usage_text(),
        parse_mode=ParseMode.HTML,
        reply_markup=_tax_help_markup(),
    )


def _tax_usage_text() -> str:
    return (
        "<b>🧾 Post-Budget 2024 Indian Tax Calculator</b>\n\n"
        "<b>Mode 1 — From Saved Portfolio:</b>\n"
        "• <code>/tax INFY.NS</code>\n\n"
        "<b>Mode 2 — Manual Calculation:</b>\n"
        "<code>/tax &lt;buy&gt; &lt;sell&gt; &lt;qty&gt; &lt;days&gt; [equity|gold|fd]</code>\n"
        "• Equity LTCG (&gt;365d): <code>/tax 1500 2100 500 400 equity</code>\n"
        "• Equity STCG (&lt;=365d): <code>/tax 1500 2100 50 200 equity</code>\n"
        "• Gold ETF: <code>/tax 60 85 200 180 gold</code>\n"
        "• FD / RD + TDS: <code>/tax 100 115 4000 365 fd</code>\n\n"
        "<i>Tap a sample calculation below or reply with parameters:</i>"
    )


@authorized_only
async def tax_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /tax <symbol> OR /tax <buy_price> <sell_price> <qty> <days> [equity|gold|fd]."""
    args = list(context.args or [])
    if not args:
        _set_awaiting(context, "tax")
        await update.effective_message.reply_text(
            _tax_usage_text(),
            parse_mode=ParseMode.HTML,
            reply_markup=_tax_help_markup(),
        )
        return

    _set_awaiting(context, None)
    user_id = getattr(update.effective_user, "id", None)
    await _execute_tax(update.effective_message, args, user_id=user_id)


@owner_only
async def allow_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /allow <telegram_user_id> [label]: authorize a family member."""
    args = list(context.args or [])
    if not args:
        await update.effective_message.reply_text(
            "<b>👥 Authorize a Family Member</b>\n\n"
            "<b>Usage:</b> <code>/allow &lt;telegram_user_id&gt; [label]</code>\n"
            "<b>Examples:</b>\n"
            "• <code>/allow 123456789 Father</code>\n"
            "• <code>/allow 987654321 Sister</code>\n\n"
            "<i>Tip: Ask them to open @Arthik_Financial_Bot and tap Start — the bot will show them their exact ID to share with you.</i>",
            parse_mode=ParseMode.HTML,
        )
        return

    try:
        target_id = int(args[0].strip())
    except ValueError:
        await update.effective_message.reply_text(
            "⚠️ User ID must be a number, e.g. <code>/allow 123456789 Father</code>",
            parse_mode=ParseMode.HTML,
        )
        return

    label = " ".join(args[1:]).strip() or "Family"
    entry = await asyncio.to_thread(add_authorized_user, target_id, label)
    await update.effective_message.reply_text(
        f"✅ <b>Authorized!</b>\n"
        f"• <b>User ID:</b> <code>{entry.user_id}</code>\n"
        f"• <b>Label:</b> {_esc(entry.label)}\n\n"
        f"They can now open the bot and tap /start with their own private portfolio.",
        parse_mode=ParseMode.HTML,
    )


@owner_only
async def revoke_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /revoke <telegram_user_id>: remove an authorized family member."""
    args = list(context.args or [])
    if not args:
        await update.effective_message.reply_text(
            "Usage: <code>/revoke &lt;telegram_user_id&gt;</code>",
            parse_mode=ParseMode.HTML,
        )
        return

    try:
        target_id = int(args[0].strip())
    except ValueError:
        await update.effective_message.reply_text("⚠️ User ID must be a number.")
        return

    if is_owner_user(target_id):
        await update.effective_message.reply_text("⛔ Cannot revoke the primary owner.")
        return
    if target_id in config.settings.get_env_allowed_user_ids():
        await update.effective_message.reply_text(
            "⚠️ That ID is configured in Render environment variables — remove it from Render to revoke.",
        )
        return

    removed = await asyncio.to_thread(remove_authorized_user, target_id)
    if removed:
        await update.effective_message.reply_text(
            f"🗑️ Removed access for <code>{target_id}</code>.",
            parse_mode=ParseMode.HTML,
        )
    else:
        await update.effective_message.reply_text(
            f"No database authorization entry found for <code>{target_id}</code>.",
            parse_mode=ParseMode.HTML,
        )


@owner_only
async def users_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /users: list all authorized Telegram users."""
    users = await asyncio.to_thread(get_all_authorized_users)
    lines = ["<b>👥 Authorized Family Users</b>\n"]
    for u in users:
        role = "👑 " if u["is_owner"] else "👤 "
        lines.append(f"{role}<b>{_esc(u['label'])}</b>: <code>{u['user_id']}</code>")
    lines.append(
        "\n<b>To add your Father or Sister:</b>\n"
        "• Ask them to send /start to this bot (it prints their ID)\n"
        "• Then run: <code>/allow &lt;id&gt; Father</code> or <code>/allow &lt;id&gt; Sister</code>\n"
        "• Remove anytime with: <code>/revoke &lt;id&gt;</code>"
    )
    await update.effective_message.reply_text(
        "\n".join(lines),
        parse_mode=ParseMode.HTML,
        reply_markup=_back_to_menu_keyboard(),
    )


def _search_usage_text() -> str:
    return (
        "<b>🔎 Company Search &amp; Past Day vs Today Comparison</b>\n\n"
        "<b>How to use:</b>\n"
        "• By company name (shows <b>both NSE &amp; BSE</b>): <code>/search Reliance</code> or <code>/search Tata</code>\n"
        "• By ticker or index: <code>/search INFY.NS</code>, <code>/search BSE Sensex</code>, <code>/search Nasdaq</code>\n\n"
        "<i>Shows exact points in Growth/Loss, NSE vs BSE prices, and Today vs Past Day rise/fall.\n"
        "Tap a popular company below or reply directly with any company name:</i>"
    )


def _format_exchange_line(entry: dict[str, Any]) -> str:
    esym = entry["symbol"]
    exch_tag = "NSE" if esym.endswith(".NS") else ("BSE" if esym.endswith(".BO") else "Quote")
    pts = entry["points_change"]
    pct = entry["pct_change"]
    icon = "🟢" if pts > 0 else ("🔴" if pts < 0 else "⚪")
    return (
        f"• <b>{exch_tag} (<code>{_esc(esym)}</code>):</b> {_esc(format_price(entry['today_close'], esym))} "
        f"({icon} {pts:+,.2f} pts / {pct:+.2f}% | Prev: {_esc(format_price(entry['prev_close'], esym))})"
    )


def _format_company_comparison_message(
    comp: dict[str, Any],
    other_matches: Optional[list[dict[str, Any]]] = None,
    exchange_twin: Optional[dict[str, Any]] = None,
) -> tuple[str, InlineKeyboardMarkup]:
    sym = comp["symbol"]
    pts = comp["points_change"]
    pct = comp["pct_change"]
    status_icon = "🟢" if pts > 0 else ("🔴" if pts < 0 else "⚪")
    status_label = "Growth" if pts > 0 else ("Loss" if pts < 0 else "Flat")

    lines = [
        f"<b>{_esc(comp['name'])} ({_esc(sym)})</b>",
        f"{status_icon} <b>{status_label}: {pts:+,.2f} pts ({pct:+.2f}%)</b> vs Past Day Close\n",
        f"<b>Today ({_esc(comp['today_date'])}):</b>",
        f"• Price (CMP): <b>{_esc(format_price(comp['today_close'], sym))}</b>  |  Open: {_esc(format_price(comp['today_open'], sym))}",
        f"• Day Range: {_esc(format_price(comp['today_low'], sym))} – {_esc(format_price(comp['today_high'], sym))}",
        f"• Gap Open: {comp['gap_points']:+,.2f} pts ({comp['gap_pct']:+.2f}%)  |  Intraday: {comp['intraday_points']:+,.2f} pts ({comp['intraday_pct']:+.2f}%)\n",
        f"<b>Past Day ({_esc(comp['prev_date'])}):</b>",
    ]
    if comp.get("prev_has_ohlc", comp.get("prev_date") != comp.get("today_date")):
        lines.extend(
            [
                f"• Prev Close: {_esc(format_price(comp['prev_close'], sym))}  |  Open: {_esc(format_price(comp['prev_open'], sym))}",
                f"• Prev Range: {_esc(format_price(comp['prev_low'], sym))} – {_esc(format_price(comp['prev_high'], sym))}",
            ]
        )
    else:
        lines.append(f"• Prev Close: <b>{_esc(format_price(comp['prev_close'], sym))}</b>")
    if comp.get("prev_points_change") is not None:
        p_pts = comp["prev_points_change"]
        p_pct = comp["prev_pct_change"]
        p_icon = "🟢" if p_pts > 0 else ("🔴" if p_pts < 0 else "⚪")
        lines.append(f"• Past Day Move: {p_icon} {p_pts:+,.2f} pts ({p_pct:+.2f}%)")

    if comp.get("week_points_change") is not None:
        w_pts = comp["week_points_change"]
        w_pct = comp["week_pct_change"]
        lines.append(f"• 5-Day Move: {w_pts:+,.2f} pts ({w_pct:+.2f}%)")

    lines.append(f"\n<b>Past Day vs Today:</b> {_esc(comp['comparison_summary'])}")

    extra_buttons: list[list[InlineKeyboardButton]] = []
    if exchange_twin is not None:
        lines.append("\n<b>NSE vs BSE Comparison:</b>")
        pair = [comp, exchange_twin] if sym.endswith(".NS") else [exchange_twin, comp]
        for entry in pair:
            lines.append(_format_exchange_line(entry))
        twin_sym = exchange_twin["symbol"]
        twin_exch = "BSE" if twin_sym.endswith(".BO") else "NSE"
        extra_buttons.append(
            [
                InlineKeyboardButton(
                    f"📊 Full {twin_exch} Details ({twin_sym[:14]})",
                    callback_data=f"view:search:{twin_sym[:24]}",
                )
            ]
        )

    if other_matches:
        lines.append("\n<b>Other Matching Companies (tap below to compare):</b>")
        match_row: list[InlineKeyboardButton] = []
        for m in other_matches[:3]:
            m_sym = m["symbol"]
            m_pts = m["points_change"]
            m_pct = m["pct_change"]
            m_icon = "🟢" if m_pts > 0 else ("🔴" if m_pts < 0 else "⚪")
            m_twin = m.get("exchange_twin")
            if m_twin is not None:
                first_e, second_e = (m, m_twin) if m_sym.endswith(".NS") else (m_twin, m)
                first_tag = "NSE" if first_e["symbol"].endswith(".NS") else ("BSE" if first_e["symbol"].endswith(".BO") else "Quote")
                second_tag = "BSE" if second_e["symbol"].endswith(".BO") else ("NSE" if second_e["symbol"].endswith(".NS") else "Quote")
                lines.append(
                    f"• {m_icon} <b>{_esc(m['name'][:28])}</b>\n"
                    f"   {first_tag} <code>{_esc(first_e['symbol'])}</code>: {_esc(format_price(first_e['today_close'], first_e['symbol']))} ({first_e['points_change']:+,.2f} pts / {first_e['pct_change']:+.2f}%)\n"
                    f"   {second_tag} <code>{_esc(second_e['symbol'])}</code>: {_esc(format_price(second_e['today_close'], second_e['symbol']))} ({second_e['points_change']:+,.2f} pts / {second_e['pct_change']:+.2f}%)"
                )
            else:
                lines.append(
                    f"• {m_icon} <b>{_esc(m_sym)}</b> ({_esc(m['name'][:24])}): "
                    f"{_esc(format_price(m['today_close'], m_sym))} ({m_pts:+,.2f} pts / {m_pct:+.2f}%)"
                )
            match_row.append(
                InlineKeyboardButton(
                    f"{m_sym[:16]} ({m_pts:+.1f})",
                    callback_data=f"view:search:{m_sym[:24]}",
                )
            )
        if match_row:
            extra_buttons.append(match_row)

    safe_sym = sym[:24]
    extra_buttons.append(
        [
            InlineKeyboardButton(f"🔮 Forecast {safe_sym[:14]}", callback_data=f"run:predict:{safe_sym}"),
            InlineKeyboardButton("🔄 Refresh", callback_data=f"view:search:{safe_sym}"),
        ]
    )
    extra_buttons.append([InlineKeyboardButton("🔎 Search Another", callback_data="prompt:search")])

    return "\n".join(lines), _back_to_menu_keyboard(extra_buttons)


async def _execute_indices(target_msg: Message) -> None:
    status_msg = await target_msg.reply_text("📊 Fetching BSE Sensex, Nifty 50 &amp; Nasdaq data...", parse_mode=ParseMode.HTML)
    try:
        indices = await asyncio.to_thread(fetch_major_indices)
        if not indices:
            await status_msg.edit_text(
                "❌ Unable to fetch market indices right now.",
                reply_markup=_back_to_menu_keyboard(),
            )
            return

        lines = ["<b>📊 Major Indices — BSE Sensex &amp; Nasdaq</b>\n"]
        for item in indices:
            pts = item["points_change"]
            pct = item["pct_change"]
            icon = "🟢" if pts > 0 else ("🔴" if pts < 0 else "⚪")
            p_pts = item.get("prev_points_change")
            p_str = f"  |  Past Day: {p_pts:+,.2f} ({item['prev_pct_change']:+.2f}%)" if p_pts is not None else ""
            w_pts = item.get("week_points_change")
            w_str = f"  |  5D: {w_pts:+,.2f} ({item['week_pct_change']:+.2f}%)" if w_pts is not None else ""
            lines.append(
                f"{icon} <b>{_esc(item['name'])}</b> (<code>{_esc(item['symbol'])}</code>)\n"
                f"   Latest ({_esc(item['today_date'])}): <b>{item['today_close']:,.2f} pts</b>  |  "
                f"<b>{pts:+,.2f} pts ({pct:+.2f}%)</b>\n"
                f"   Prev Close: {item['prev_close']:,.2f}{p_str}{w_str}\n"
                f"   <i>{_esc(item['comparison_summary'])}</i>"
            )

        buttons = [
            [
                InlineKeyboardButton("📊 Sensex Detail", callback_data="view:search:^BSESN"),
                InlineKeyboardButton("📊 Nasdaq Detail", callback_data="view:search:^IXIC"),
            ],
            [
                InlineKeyboardButton("🔮 Predict Sensex", callback_data="run:predict:^BSESN"),
                InlineKeyboardButton("🔮 Predict Nasdaq", callback_data="run:predict:^IXIC"),
            ],
            [InlineKeyboardButton("🔄 Refresh Indices", callback_data="cmd:indices")],
        ]
        await status_msg.edit_text(
            "\n".join(lines),
            parse_mode=ParseMode.HTML,
            reply_markup=_back_to_menu_keyboard(buttons),
        )
    except Exception as exc:
        logger.exception("/indices failed")
        await status_msg.edit_text(
            f"❌ Failed to load indices: {_esc(exc)}",
            parse_mode=ParseMode.HTML,
            reply_markup=_back_to_menu_keyboard(),
        )


@authorized_only
async def indices_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /indices, /sensex, /nasdaq: live BSE Sensex, Nifty 50, Nasdaq & S&P 500 comparison."""
    _set_awaiting(context, None)
    await _execute_indices(update.effective_message)


async def _execute_search(target_msg: Message, query: str) -> None:
    status_msg = await target_msg.reply_text(
        f"🔎 Searching NSE &amp; BSE quotes matching <b>{_esc(query)}</b>...",
        parse_mode=ParseMode.HTML,
    )
    try:
        data = await asyncio.to_thread(search_and_compare_companies, query, 3)
        primary = data["primary"]
        exchange_twin = data.get("exchange_twin")
        others = data["matches"][1:]
        text, markup = _format_company_comparison_message(primary, others, exchange_twin=exchange_twin)
        await status_msg.edit_text(text, parse_mode=ParseMode.HTML, reply_markup=markup)
    except Exception as exc:
        logger.exception("/search failed for %s", query)
        await status_msg.edit_text(
            f"❌ Could not find quotes for <b>{_esc(query)}</b>: {_esc(exc)}\n\n"
            "Try e.g. <code>/search Reliance</code>, <code>/search Tata</code>, or <code>/search BSE Sensex</code>",
            parse_mode=ParseMode.HTML,
            reply_markup=_search_help_markup(),
        )


async def _execute_view_symbol(target_msg: Message, symbol: str) -> None:
    status_msg = await target_msg.reply_text(
        f"📊 Loading NSE &amp; BSE comparison for <b>{_esc(symbol.upper())}</b>...",
        parse_mode=ParseMode.HTML,
    )
    try:
        bundle = await asyncio.to_thread(fetch_company_with_exchange_twin, symbol)
        text, markup = _format_company_comparison_message(
            bundle["primary"],
            None,
            exchange_twin=bundle.get("exchange_twin"),
        )
        await status_msg.edit_text(text, parse_mode=ParseMode.HTML, reply_markup=markup)
    except Exception as exc:
        logger.exception("view:search failed for %s", symbol)
        await status_msg.edit_text(
            f"❌ Could not fetch data for <b>{_esc(symbol.upper())}</b>: {_esc(exc)}",
            parse_mode=ParseMode.HTML,
            reply_markup=_search_help_markup(),
        )


@authorized_only
async def search_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /search <company_or_ticker>: find companies and show points growth/loss & past day vs today."""
    if not context.args:
        _set_awaiting(context, "search")
        await update.effective_message.reply_text(
            _search_usage_text(),
            parse_mode=ParseMode.HTML,
            reply_markup=_search_help_markup(),
        )
        return

    _set_awaiting(context, None)
    await _execute_search(update.effective_message, " ".join(context.args))


@authorized_only
async def button_callback_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle interactive inline keyboard callbacks."""
    query = update.callback_query
    if query is None:
        return
    await query.answer()

    data = query.data or ""
    target_msg = query.message
    user_id = getattr(update.effective_user, "id", None)
    if target_msg is None:
        return

    if data == "menu:home":
        _set_awaiting(context, None)
        db_ok, _, db_err = await asyncio.to_thread(check_db_health)
        holdings = await asyncio.to_thread(get_active_holdings, None, user_id) if db_ok else []
        await target_msg.reply_text(
            _build_start_text(len(holdings), db_ok, db_err, is_owner=is_owner_user(user_id)),
            parse_mode=ParseMode.HTML,
            reply_markup=_main_menu_keyboard(),
        )
        return

    if data == "cmd:indices":
        _set_awaiting(context, None)
        await _execute_indices(target_msg)
        return

    if data == "cmd:trends":
        _set_awaiting(context, None)
        await _execute_trends(target_msg)
        return

    if data == "cmd:ipo":
        _set_awaiting(context, None)
        await _execute_ipo(target_msg)
        return

    if data == "cmd:rates":
        _set_awaiting(context, None)
        await _execute_rates(target_msg)
        return

    if data == "cmd:portfolio":
        _set_awaiting(context, None)
        await _execute_portfolio(target_msg, user_id=user_id)
        return

    if data == "prompt:search":
        _set_awaiting(context, "search")
        await target_msg.reply_text(
            _search_usage_text(),
            parse_mode=ParseMode.HTML,
            reply_markup=_search_help_markup(),
        )
        return

    if data == "prompt:predict":
        _set_awaiting(context, "predict")
        await target_msg.reply_text(
            _predict_usage_text(),
            parse_mode=ParseMode.HTML,
            reply_markup=_predict_help_markup(),
        )
        return

    if data == "prompt:screen":
        _set_awaiting(context, "screen")
        await target_msg.reply_text(
            _screen_usage_text(),
            parse_mode=ParseMode.HTML,
            reply_markup=_screen_help_markup(),
        )
        return

    if data == "prompt:allocate":
        _set_awaiting(context, "allocate")
        await target_msg.reply_text(
            _allocate_usage_text(),
            parse_mode=ParseMode.HTML,
            reply_markup=_allocate_help_markup(),
        )
        return

    if data == "prompt:buy":
        _set_awaiting(context, "buy")
        await target_msg.reply_text(
            _buy_usage_text(),
            parse_mode=ParseMode.HTML,
            reply_markup=_back_to_menu_keyboard(),
        )
        return

    if data == "prompt:tax":
        _set_awaiting(context, "tax")
        await target_msg.reply_text(
            _tax_usage_text(),
            parse_mode=ParseMode.HTML,
            reply_markup=_tax_help_markup(),
        )
        return

    if data.startswith("run:search:"):
        _set_awaiting(context, None)
        q_str = data.split(":", 2)[2]
        await _execute_search(target_msg, q_str)
        return

    if data.startswith("view:search:"):
        _set_awaiting(context, None)
        sym = data.split(":", 2)[2]
        await _execute_view_symbol(target_msg, sym)
        return

    if data.startswith("run:predict:"):
        _set_awaiting(context, None)
        ticker = data.split(":", 2)[2]
        await _execute_predict(target_msg, ticker)
        return

    if data.startswith("run:screen:"):
        _set_awaiting(context, None)
        sector = data.split(":", 2)[2]
        await _execute_screen(target_msg, sector)
        return

    if data.startswith("run:allocate:"):
        _set_awaiting(context, None)
        _, _, amt, risk = data.split(":", 3)
        await _execute_allocate(target_msg, amt, risk)
        return

    if data.startswith("run:tax:sym:"):
        _set_awaiting(context, None)
        sym = data.split(":", 3)[3]
        await _execute_tax(target_msg, [sym], user_id=user_id)
        return

    if data.startswith("run:tax:"):
        _set_awaiting(context, None)
        preset = data.split(":", 2)[2]
        presets = {
            "eq_ltcg": ["1500", "2100", "500", "400", "equity"],
            "eq_stcg": ["1500", "2100", "50", "200", "equity"],
            "gold_stcg": ["60", "85", "200", "180", "gold"],
            "fd_tds": ["100", "115", "4000", "365", "fd"],
        }
        if preset in presets:
            await _execute_tax(target_msg, presets[preset], user_id=user_id)
        return


@authorized_only
async def guided_text_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle plain-text follow-up replies or direct company name searches."""
    text = (update.effective_message.text or "").strip() if update.effective_message else ""
    if not text:
        return

    user_id = getattr(update.effective_user, "id", None)
    awaiting = _get_awaiting(context)
    if not awaiting:
        if text.lower() in {"hi", "hello", "hey", "menu", "help", "start"}:
            await start_command(update, context)
            return
        await _execute_search(update.effective_message, text)
        return

    parts = text.split()
    _set_awaiting(context, None)

    if awaiting == "search":
        await _execute_search(update.effective_message, text)
    elif awaiting == "predict":
        await _execute_predict(update.effective_message, parts[0])
    elif awaiting == "screen":
        await _execute_screen(update.effective_message, "_".join(parts))
    elif awaiting == "allocate":
        if len(parts) < 2:
            _set_awaiting(context, "allocate")
            await update.effective_message.reply_text(
                "Please enter both amount &amp; risk, e.g. <code>100000 moderate</code>",
                parse_mode=ParseMode.HTML,
                reply_markup=_allocate_help_markup(),
            )
            return
        await _execute_allocate(update.effective_message, parts[0], parts[1])
    elif awaiting == "buy":
        if len(parts) < 3:
            _set_awaiting(context, "buy")
            await update.effective_message.reply_text(
                "Please enter <code>symbol qty price [YYYY-MM-DD]</code>, e.g. <code>INFY.NS 20 1520 2024-06-10</code>",
                parse_mode=ParseMode.HTML,
                reply_markup=_back_to_menu_keyboard(),
            )
            return
        await _execute_buy(update.effective_message, parts, user_id=user_id)
    elif awaiting == "tax":
        await _execute_tax(update.effective_message, parts, user_id=user_id)


def register_handlers(application: Application) -> None:
    """Attach all CommandHandlers, inline button CallbackQueryHandler, and guided text handler."""
    application.add_handler(CommandHandler("start", start_command))
    application.add_handler(CommandHandler("help", start_command))
    application.add_handler(CommandHandler("indices", indices_command))
    application.add_handler(CommandHandler("sensex", indices_command))
    application.add_handler(CommandHandler("nasdaq", indices_command))
    application.add_handler(CommandHandler("search", search_command))
    application.add_handler(CommandHandler("find", search_command))
    application.add_handler(CommandHandler("predict", predict_command))
    application.add_handler(CommandHandler("screen", screen_command))
    application.add_handler(CommandHandler("trends", trends_command))
    application.add_handler(CommandHandler("ipo", ipo_command))
    application.add_handler(CommandHandler("rates", rates_command))
    application.add_handler(CommandHandler("allocate", allocate_command))
    application.add_handler(CommandHandler("buy", buy_command))
    application.add_handler(CommandHandler("portfolio", portfolio_command))
    application.add_handler(CommandHandler("tax", tax_command))
    application.add_handler(CommandHandler("allow", allow_command))
    application.add_handler(CommandHandler("revoke", revoke_command))
    application.add_handler(CommandHandler("users", users_command))
    application.add_handler(CallbackQueryHandler(button_callback_handler))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, guided_text_handler))
