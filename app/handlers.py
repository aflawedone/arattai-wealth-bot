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
    add_paper_order,
    add_price_alert,
    check_db_health,
    clear_user_price_alerts,
    deactivate_price_alert,
    get_active_holdings,
    get_active_price_alerts,
    get_all_authorized_users,
    get_latest_trader_plan,
    get_or_create_trader_config,
    get_paper_orders,
    get_user_experience_mode,
    is_owner_user,
    is_user_authorized,
    remove_authorized_user,
    save_plan_timemachine,
    save_trader_plan,
    set_user_experience_mode,
    update_trader_config,
)
from app.services.charts import (
    generate_allocation_donut_chart,
    generate_daytrade_plan_animation_gif,
    generate_growth_fall_animation_gif,
    generate_growth_fall_chart,
    generate_predict_animation_gif,
    generate_price_forecast_chart,
    generate_scanner_green_red_animation_gif,
    generate_timemachine_animation_gif,
    generate_timemachine_fan_chart,
)
from app.services.day_trader import (
    analyze_entry_and_build_plan,
    fetch_congress_ptr_filings,
    fetch_sec_earnings_summary,
    fetch_symbol_news_headlines,
    market_clock_summary,
    market_spec,
    run_time_machine,
    scan_day_trade_setups,
    size_and_check_risk,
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


async def _send_animation_safe(
    target_msg: Message,
    anim_buf: Any,
    caption: str,
    reply_markup: Optional[InlineKeyboardMarkup] = None,
) -> bool:
    """Send an in-memory GIF animation if the Message implementation supports reply_animation."""
    reply_anim = getattr(target_msg, "reply_animation", None)
    if not callable(reply_anim):
        return False
    await reply_anim(
        animation=anim_buf,
        caption=caption[:1020],
        parse_mode=ParseMode.HTML,
        reply_markup=reply_markup,
    )
    return True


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


def _main_menu_keyboard(mode: str = "beginner") -> InlineKeyboardMarkup:
    """Adaptive main dashboard: Guided Beginner view vs Pro Modular Workstation (tutorial always at top)."""
    top_tutorial_row = [
        InlineKeyboardButton(
            "🎓 Basics",
            callback_data="menu:tutorial",
        )
    ]
    if (mode or "beginner").strip().lower() == "pro":
        return InlineKeyboardMarkup(
            [
                top_tutorial_row,
                [
                    InlineKeyboardButton("📊 Live Indices", callback_data="run:indices"),
                    InlineKeyboardButton("🔎 Quick Search", callback_data="pro:search"),
                ],
                [
                    InlineKeyboardButton("🔍 Scan Module", callback_data="mod:scan"),
                    InlineKeyboardButton("⚡ Trade Cockpit", callback_data="cmd:daytrade"),
                ],
                [
                    InlineKeyboardButton("⚖️ Risk & Rules Module", callback_data="mod:risk"),
                    InlineKeyboardButton("🔮 Quant Forecast", callback_data="pro:predict"),
                ],
                [
                    InlineKeyboardButton("🏛 Research & SEC", callback_data="mod:research"),
                    InlineKeyboardButton("💼 Portfolio & Tax", callback_data="mod:portfolio"),
                ],
                [
                    InlineKeyboardButton("🔔 Alerts Module", callback_data="mod:alerts"),
                    InlineKeyboardButton("⚡ Pro • Switch to Beginner 🌱", callback_data="mode:beginner"),
                ],
            ]
        )

    return InlineKeyboardMarkup(
        [
            top_tutorial_row,
            [
                InlineKeyboardButton("🔍 Search & Markets", callback_data="menu:markets"),
                InlineKeyboardButton("📈 Predict & Wealth", callback_data="menu:invest"),
            ],
            [
                InlineKeyboardButton("⚡ Day-Trading Studio", callback_data="cmd:daytrade"),
                InlineKeyboardButton("💼 Portfolio & Tax", callback_data="menu:portfolio"),
            ],
            [
                InlineKeyboardButton("🔔 Price Alerts", callback_data="guide:alert"),
                InlineKeyboardButton("📖 How Everything Works", callback_data="menu:guide"),
            ],
            [
                InlineKeyboardButton("🌱 Mode: Beginner  •  Switch to Pro ⚡", callback_data="mode:pro"),
            ],
        ]
    )


def _mode_selector_keyboard(current_mode: str = "beginner") -> InlineKeyboardMarkup:
    b_tag = "✅ " if current_mode != "pro" else ""
    p_tag = "✅ " if current_mode == "pro" else ""
    return _back_to_menu_keyboard(
        [
            [
                InlineKeyboardButton(f"{b_tag}🌱 Beginner Mode (Guided Manuals)", callback_data="mode:beginner"),
            ],
            [
                InlineKeyboardButton(f"{p_tag}⚡ Pro Mode (Modular Cockpit)", callback_data="mode:pro"),
            ],
            [
                InlineKeyboardButton("🎓 Open Beginner Tutorial", callback_data="menu:tutorial"),
            ],
        ]
    )


def _pro_scan_module_keyboard() -> InlineKeyboardMarkup:
    return _back_to_menu_keyboard(
        [
            [
                InlineKeyboardButton("🇮🇳 India Daily", callback_data="run:scan:india"),
                InlineKeyboardButton("🇺🇸 US Nasdaq Daily", callback_data="run:scan:us"),
            ],
            [
                InlineKeyboardButton("⚡ Intraday ORB", callback_data="run:scan:orb"),
                InlineKeyboardButton("🌐 India + US All", callback_data="run:scan:all"),
            ],
            [
                InlineKeyboardButton("📐 Build ORB/ATR Plan", callback_data="pro:tradeplan"),
                InlineKeyboardButton("⚡ Trade Cockpit", callback_data="cmd:daytrade"),
            ],
        ]
    )


def _pro_risk_module_keyboard() -> InlineKeyboardMarkup:
    return _back_to_menu_keyboard(
        [
            [
                InlineKeyboardButton("▶️ Check Active Plan Risk", callback_data="run:risk:"),
                InlineKeyboardButton("📝 Paper Book", callback_data="run:paper"),
            ],
            [
                InlineKeyboardButton("🛡 IN Conservative (₹50K/₹500)", callback_data="setrules:IN:50000:500"),
                InlineKeyboardButton("⚖️ IN Standard (₹1L/₹1.5K)", callback_data="setrules:IN:100000:1500"),
            ],
            [
                InlineKeyboardButton("🔥 IN Pro (₹5L/₹5K)", callback_data="setrules:IN:500000:5000"),
                InlineKeyboardButton("🇺🇸 US Pro ($10K/$100)", callback_data="setrules:US:10000:100"),
            ],
            [InlineKeyboardButton("⚡ Trade Cockpit", callback_data="cmd:daytrade")],
        ]
    )


def _pro_research_module_keyboard() -> InlineKeyboardMarkup:
    return _back_to_menu_keyboard(
        [
            [
                InlineKeyboardButton("📊 Live Indices", callback_data="run:indices"),
                InlineKeyboardButton("🚀 Macro & ETF Trends", callback_data="run:trends"),
            ],
            [
                InlineKeyboardButton("🏦 Active IPOs", callback_data="run:ipo"),
                InlineKeyboardButton("📰 Ticker News", callback_data="pro:daynews"),
            ],
            [
                InlineKeyboardButton("🏆 IT Screen", callback_data="run:screen:IT"),
                InlineKeyboardButton("🏆 US Tech Screen", callback_data="run:screen:US_TECH"),
                InlineKeyboardButton("🏆 Bank Screen", callback_data="run:screen:BANKING"),
            ],
            [
                InlineKeyboardButton("🏛 TSLA SEC", callback_data="run:earnings:TSLA"),
                InlineKeyboardButton("🏛 NVDA SEC", callback_data="run:earnings:NVDA"),
                InlineKeyboardButton("🦅 Pelosi PTRs", callback_data="run:pelosi"),
            ],
        ]
    )


def _pro_portfolio_module_keyboard(is_owner: bool = False) -> InlineKeyboardMarkup:
    rows = [
        [
            InlineKeyboardButton("💼 Live Portfolio P&L", callback_data="run:portfolio"),
            InlineKeyboardButton("🪙 Gold / FD / RD", callback_data="run:rates"),
        ],
        [
            InlineKeyboardButton("➕ Log Buy Trade", callback_data="pro:buy"),
            InlineKeyboardButton("🧾 Tax Calc / Presets", callback_data="pro:tax"),
        ],
        [
            InlineKeyboardButton("🥧 ₹1L Mod Split", callback_data="run:allocate:100000:moderate"),
            InlineKeyboardButton("🥧 ₹5L High Risk", callback_data="run:allocate:500000:high"),
        ],
    ]
    if is_owner:
        rows.append([InlineKeyboardButton("👥 Authorized Family Users", callback_data="run:users")])
    return _back_to_menu_keyboard(rows)


def _markets_menu_keyboard() -> InlineKeyboardMarkup:
    return _back_to_menu_keyboard(
        [
            [InlineKeyboardButton("🔍 Search Any Stock (NSE + BSE)", callback_data="guide:search")],
            [InlineKeyboardButton("📊 Live Sensex, Nifty & Nasdaq", callback_data="guide:indices")],
            [InlineKeyboardButton("📰 Company News & Today's Move", callback_data="guide:daynews")],
        ]
    )


def _invest_menu_keyboard() -> InlineKeyboardMarkup:
    return _back_to_menu_keyboard(
        [
            [
                InlineKeyboardButton("🔮 15-Day Stock Forecast", callback_data="guide:predict"),
                InlineKeyboardButton("🏆 Best Stocks by Sector", callback_data="guide:screen"),
            ],
            [
                InlineKeyboardButton("🚀 Hot Sector Trends", callback_data="guide:trends"),
                InlineKeyboardButton("🏦 Active IPOs", callback_data="guide:ipo"),
            ],
            [
                InlineKeyboardButton("🪙 Gold, FD & RD Rates", callback_data="guide:rates"),
                InlineKeyboardButton("🥧 Money Split Planner", callback_data="guide:allocate"),
            ],
        ]
    )


def _portfolio_menu_keyboard(is_owner: bool = False) -> InlineKeyboardMarkup:
    rows = [
        [
            InlineKeyboardButton("➕ Log a Buy Trade", callback_data="guide:buy"),
            InlineKeyboardButton("💼 View My Portfolio", callback_data="guide:portfolio"),
        ],
        [
            InlineKeyboardButton("🧾 Tax Calculator", callback_data="guide:tax"),
        ],
    ]
    if is_owner:
        rows[1].append(InlineKeyboardButton("👥 Family Access", callback_data="guide:users"))
    return _back_to_menu_keyboard(rows)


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


def _build_start_text(
    holdings_count: int,
    db_ok: bool,
    db_err: Optional[str],
    is_owner: bool = False,
    mode: str = "beginner",
) -> str:
    """Build clean mode-aware /start dashboard: Guided Beginner vs Modular Pro Workstation."""
    norm_mode = "pro" if (mode or "").strip().lower() == "pro" else "beginner"
    mode_badge = "⚡ <b>Pro Modular Cockpit</b>" if norm_mode == "pro" else "🌱 <b>Beginner Guided Mode</b>"
    lines = [
        f"<b>Arth-AI — {mode_badge}</b>",
        f"💼 <b>Holdings:</b> {holdings_count}  |  ⏰ <b>Briefing:</b> Daily 9:00 AM IST  |  🔄 Switch: <code>/mode</code>",
    ]
    if not db_ok:
        lines.append(f"⚠️ <i>Storage temporarily unavailable ({_esc(db_err or 'retrying')})</i>")

    if norm_mode == "pro":
        lines.extend(
            [
                "",
                "🎓 <b>Top Tutorial:</b> Always available at the top or via <code>/tutorial</code>.",
                "⚡ <b>Direct Modular Access</b> — no step-by-step manuals blocking execution. Type any ticker for instant NSE+BSE chart &amp; GIF, or launch any module:",
                "• 🔍 <b>Scan Module:</b> 20D Breakout / Bull Flag / RSI / Intraday ORB",
                "• ⚡ <b>Trade Cockpit:</b> <code>/tradeplan RELIANCE atr:1.5 2R</code> • <code>/timemachine</code> • <code>/predict TCS</code>",
                "• ⚖️ <b>Risk &amp; Rules:</b> 1-tap budget caps, max-loss sizer, PASS/BLOCK &amp; paper ledger",
                "• 🏛 <b>Research &amp; Portfolio:</b> Live Indices, SEC EDGAR, Pelosi PTRs, FD/RD &amp; tax",
            ]
        )
    else:
        lines.extend(
            [
                "",
                "🎓 <b>New to Investing?</b> Tap the top <b>Basics</b> button (or type <code>/tutorial</code>) to learn Stocks, Trading, ETFs, FD &amp; RD step-by-step.",
                "👇 <b>Tap any button below</b> — every function shows a quick <b>How-To Manual</b> first before running!",
                "<i>Or just type any company name (like</i> <code>Reliance</code> <i>or</i> <code>Tesla</code><i>) for instant NSE + BSE prices &amp; animation.</i>",
                "",
                "• 🔍 <b>Search &amp; Markets</b> — NSE + BSE prices, Sensex, Nasdaq &amp; news",
                "• 📈 <b>Predict &amp; Wealth</b> — Stock forecast (<code>/predict TCS</code>), top picks, IPOs, Gold/FD &amp; split",
                "• ⚡ <b>Day-Trading Studio</b> — Find breakouts, plan Stop/Target, 10k Time Machine &amp; risk check",
                "• 💼 <b>Portfolio &amp; Tax</b> — Log trades, profit/loss &amp; Indian tax calculator",
            ]
        )
    if is_owner:
        lines.append("• 👥 <b>Family Access</b> — Each Telegram ID keeps its own mode &amp; data (<code>/allow &lt;id&gt; Name</code>)")
    return "\n".join(lines)


async def _send_home_dashboard(
    target_msg: Message,
    user_id: Optional[int],
    mode_override: Optional[str] = None,
) -> None:
    db_ok, _, db_err = await asyncio.to_thread(check_db_health)
    holdings = await asyncio.to_thread(get_active_holdings, None, user_id) if db_ok else []
    mode = mode_override or (await asyncio.to_thread(get_user_experience_mode, user_id) if db_ok else "beginner")
    msg = _build_start_text(len(holdings), db_ok, db_err, is_owner=is_owner_user(user_id), mode=mode)
    await target_msg.reply_text(
        msg,
        parse_mode=ParseMode.HTML,
        reply_markup=_main_menu_keyboard(mode=mode),
    )


def _build_mode_picker_text(current_mode: str) -> str:
    cur_label = "⚡ Pro Modular Cockpit" if current_mode == "pro" else "🌱 Beginner Guided Mode"
    return (
        f"<b>🧭 Choose Your Workspace Mode</b>\n"
        f"<b>Current Mode (Saved For Your Account):</b> {cur_label}\n\n"
        "• <b>🌱 Beginner Mode</b> — Shows plain-English <i>What it does + How to use</i> manuals before every function &amp; step-by-step guidance.\n"
        "• <b>⚡ Pro Mode</b> — Direct plug-and-play modules (<i>Scanner, Trade Cockpit, Risk Sizer, SEC Research, Portfolio/Tax</i>) with 1-tap execution &amp; custom syntax.\n\n"
        "<i>Note: Saved separately per family member (you &amp; your father can each keep your preferred mode), and the 🎓 Tutorial button stays at the top in both modes!</i>"
    )


@authorized_only
async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /start and /help: display mode-aware Beginner or Pro interactive menu."""
    _set_awaiting(context, None)
    user_id = getattr(update.effective_user, "id", None)
    await _send_home_dashboard(update.effective_message, user_id)


@authorized_only
async def mode_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /mode [beginner|pro]: choose or switch per-user workspace mode."""
    _set_awaiting(context, None)
    user_id = getattr(update.effective_user, "id", None)
    if context.args:
        arg = context.args[0].strip().lower()
        if arg in {"pro", "expert", "fast", "modular"}:
            await asyncio.to_thread(set_user_experience_mode, user_id, "pro")
            await _send_home_dashboard(update.effective_message, user_id, mode_override="pro")
            return
        if arg in {"beginner", "learn", "guided", "easy"}:
            await asyncio.to_thread(set_user_experience_mode, user_id, "beginner")
            await _send_home_dashboard(update.effective_message, user_id, mode_override="beginner")
            return
    cur_mode = await asyncio.to_thread(get_user_experience_mode, user_id)
    await update.effective_message.reply_text(
        _build_mode_picker_text(cur_mode),
        parse_mode=ParseMode.HTML,
        reply_markup=_mode_selector_keyboard(cur_mode),
    )


@authorized_only
async def pro_mode_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /pro: switch caller into Pro Modular Cockpit."""
    _set_awaiting(context, None)
    user_id = getattr(update.effective_user, "id", None)
    await asyncio.to_thread(set_user_experience_mode, user_id, "pro")
    await _send_home_dashboard(update.effective_message, user_id, mode_override="pro")


@authorized_only
async def beginner_mode_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /beginner: switch caller into Guided Beginner Mode."""
    _set_awaiting(context, None)
    user_id = getattr(update.effective_user, "id", None)
    await asyncio.to_thread(set_user_experience_mode, user_id, "beginner")
    await _send_home_dashboard(update.effective_message, user_id, mode_override="beginner")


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
                    InlineKeyboardButton("🎬 Growth/Fall GIF", callback_data=f"anim:predict:{safe_sym}"),
                    InlineKeyboardButton("🔄 Refresh", callback_data=f"run:predict:{safe_sym}"),
                ],
                [InlineKeyboardButton("🔮 Another Stock", callback_data="prompt:predict")],
            ]
        )

        await target_msg.reply_photo(
            photo=chart_buf,
            caption=caption[:1020],
            parse_mode=ParseMode.HTML,
            reply_markup=markup,
        )
        try:
            if callable(getattr(target_msg, "reply_animation", None)):
                anim_buf = await asyncio.to_thread(
                    generate_predict_animation_gif,
                    symbol=analysis["symbol"],
                    dates=analysis["chart_data"]["dates"],
                    closes=analysis["chart_data"]["closes"],
                    forecast_dates=analysis["chart_data"]["forecast_dates"],
                    forecast_prices=analysis["chart_data"]["forecast_prices"],
                    signal=analysis["signal"],
                    current_price=analysis["current_price"],
                    target_price=analysis["target_15d"],
                    currency=analysis["currency"],
                )
                arrow = "🟢" if analysis["upside_pct"] >= 0 else "🔴"
                anim_caption = (
                    f"🎬 <b>15D Growth/Fall Forecast Animation — {_esc(analysis['symbol'])}</b>\n"
                    f"{arrow} CMP: {cur} {analysis['current_price']:,.2f} → Target: {cur} {analysis['target_15d']:,.2f} ({analysis['upside_pct']:+.2f}%)"
                )
                await _send_animation_safe(target_msg, anim_buf, anim_caption)
        except Exception as anim_exc:
            logger.debug("Predict animation skipped for %s: %s", safe_sym, anim_exc)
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
        "<b>🔮 15-Day Stock Forecast &amp; Chart</b>\n\n"
        "<b>📘 What it does:</b>\n"
        "Checks price momentum (RSI &amp; moving averages), draws a dark-mode chart, and estimates a 15-day trend.\n\n"
        "<b>🛠 How to use:</b>\n"
        "1. Tap any example button below, or type a stock name like <code>TCS</code> or <code>NVDA</code>.\n"
        "2. Indian NSE stocks add <code>.NS</code> automatically.\n"
        "3. In the result: <b>RSI &lt; 30</b> = oversold, <b>RSI &gt; 70</b> = overheated.\n\n"
        "<i>👇 Pick a stock below or reply with any ticker:</i>"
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
        "<b>🏆 Best Stocks by Sector (Screener)</b>\n\n"
        "<b>📘 What it does:</b>\n"
        "Checks top companies in a sector and picks financially strong stocks (ROE &gt; 15% high return, low debt, growing profits).\n\n"
        "<b>🛠 How to use:</b>\n"
        "1. Tap any sector button below (like <code>IT</code> or <code>US_TECH</code>).\n"
        "2. Or type any supported sector name: <code>" + _esc(sectors_list) + "</code>\n\n"
        "<i>👇 Pick a sector below to see top picks:</i>"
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
        "<b>🥧 Money Split Planner (Asset Allocation)</b>\n\n"
        "<b>📘 What it does:</b>\n"
        "Divides your investment money across Stocks, Gold/Silver ETFs, and Safe Bank FDs based on your comfort with risk, and draws a Donut chart.\n\n"
        "<b>🛠 How to use:</b>\n"
        "1. Tap any ready preset below (like <code>₹1L • Moderate</code>).\n"
        "2. Or reply with <code>&lt;amount&gt; &lt;low|moderate|high&gt;</code>, e.g. <code>150000 moderate</code>.\n\n"
        "<i>👇 Pick an option below or type your amount &amp; risk:</i>"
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
        "<b>➕ Log a Buy Trade to Portfolio</b>\n\n"
        "<b>📘 What it does:</b>\n"
        "Saves a stock or ETF you bought into your private family portfolio so the bot tracks live Profit/Loss and holding days for tax.\n\n"
        "<b>🛠 How to use:</b>\n"
        "Reply directly with: <code>SYMBOL QTY PRICE [YYYY-MM-DD]</code>\n"
        "• Example 1: <code>TCS 5 4100</code> (uses today's date)\n"
        "• Example 2: <code>INFY.NS 20 1520 2024-06-10</code>\n"
        "• Example 3: <code>GOLDBEES.NS 100 60.50</code>\n\n"
        "<i>👇 Type your trade details below to save it:</i>"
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
        "<b>🧾 Indian Capital Gains Tax Calculator</b>\n\n"
        "<b>📘 What it does:</b>\n"
        "Calculates post-Budget 2024 tax on selling Stocks, Gold ETFs, or FDs (Short-Term 20% vs Long-Term 12.5% above ₹1.25L exemption) and shows your net profit.\n\n"
        "<b>🛠 How to use:</b>\n"
        "• <b>From Portfolio:</b> Type a saved stock like <code>INFY.NS</code>\n"
        "• <b>Custom Check:</b> Type <code>&lt;buy&gt; &lt;sell&gt; &lt;qty&gt; &lt;days&gt; [equity|gold|fd]</code>\n"
        "   Ex: <code>1500 2100 500 400 equity</code>\n\n"
        "<i>👇 Tap a sample calculation below or reply with your numbers:</i>"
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
        "<b>🔍 Search Any Company (NSE + BSE)</b>\n\n"
        "<b>📘 What it does:</b>\n"
        "Finds live prices on <b>both NSE (.NS) and BSE (.BO)</b> side-by-side (or US stocks), shows points up/down, and compares Today vs Yesterday.\n\n"
        "<b>🛠 How to use:</b>\n"
        "1. Tap any popular stock/index button below.\n"
        "2. Or simply type any name like <code>Reliance</code>, <code>Tata</code>, or <code>BSE Sensex</code>.\n\n"
        "<i>👇 Pick an example below or reply with any company name:</i>"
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
            InlineKeyboardButton("🟢🔴 Green/Red Graph", callback_data=f"chart:search:{safe_sym}"),
            InlineKeyboardButton("🎬 Growth/Fall GIF", callback_data=f"anim:search:{safe_sym}"),
        ]
    )
    extra_buttons.append(
        [
            InlineKeyboardButton(f"📐 Plan {safe_sym[:14]}", callback_data=f"run:tradeplan:{safe_sym}"),
            InlineKeyboardButton("⏳ Time Machine", callback_data=f"run:tm:{safe_sym}"),
        ]
    )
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


async def _send_search_growth_fall_media(
    target_msg: Message,
    primary: dict[str, Any],
    exchange_twin: Optional[dict[str, Any]] = None,
) -> None:
    """Send animated Growth & Fall GIF when comparison history is available."""
    if not primary.get("history") or not callable(getattr(target_msg, "reply_animation", None)):
        return
    try:
        anim_buf = await asyncio.to_thread(generate_growth_fall_animation_gif, primary, exchange_twin)
        pts = float(primary.get("points_change") or 0.0)
        pct = float(primary.get("pct_change") or 0.0)
        dot = "🟢" if pts >= 0 else "🔴"
        caption = (
            f"🎬 <b>Growth &amp; Fall Animation — {_esc(primary['symbol'])}</b>\n"
            f"{dot} Move: <b>{pts:+,.2f} pts ({pct:+.2f}%)</b>  |  <i>{_esc(primary.get('comparison_summary', ''))}</i>"
        )
        await _send_animation_safe(target_msg, anim_buf, caption)
    except Exception as exc:
        logger.debug("Search animation skipped for %s: %s", primary.get("symbol"), exc)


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
        await _send_search_growth_fall_media(target_msg, primary, exchange_twin=exchange_twin)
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
        primary = bundle["primary"]
        exchange_twin = bundle.get("exchange_twin")
        text, markup = _format_company_comparison_message(
            primary,
            None,
            exchange_twin=exchange_twin,
        )
        await status_msg.edit_text(text, parse_mode=ParseMode.HTML, reply_markup=markup)
        await _send_search_growth_fall_media(target_msg, primary, exchange_twin=exchange_twin)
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


async def _send_function_manual(
    target_msg: Message,
    fn_key: str,
    context: ContextTypes.DEFAULT_TYPE,
    user_id: Optional[int] = None,
) -> None:
    """Show a plain-English manual ('What it does' + 'How to use') BEFORE running any function."""
    key = (fn_key or "").strip().lower()

    if key == "search":
        _set_awaiting(context, "search")
        await target_msg.reply_text(_search_usage_text(), parse_mode=ParseMode.HTML, reply_markup=_search_help_markup())
        return
    if key == "predict":
        _set_awaiting(context, "predict")
        await target_msg.reply_text(_predict_usage_text(), parse_mode=ParseMode.HTML, reply_markup=_predict_help_markup())
        return
    if key == "screen":
        _set_awaiting(context, "screen")
        await target_msg.reply_text(_screen_usage_text(), parse_mode=ParseMode.HTML, reply_markup=_screen_help_markup())
        return
    if key == "allocate":
        _set_awaiting(context, "allocate")
        await target_msg.reply_text(_allocate_usage_text(), parse_mode=ParseMode.HTML, reply_markup=_allocate_help_markup())
        return
    if key == "buy":
        _set_awaiting(context, "buy")
        await target_msg.reply_text(
            _buy_usage_text(),
            parse_mode=ParseMode.HTML,
            reply_markup=_back_to_menu_keyboard([[InlineKeyboardButton("⬅️ Portfolio Menu", callback_data="menu:portfolio")]]),
        )
        return
    if key == "tax":
        _set_awaiting(context, "tax")
        await target_msg.reply_text(_tax_usage_text(), parse_mode=ParseMode.HTML, reply_markup=_tax_help_markup())
        return
    if key == "tradeplan":
        _set_awaiting(context, "tradeplan")
        await target_msg.reply_text(_tradeplan_usage_text(), parse_mode=ParseMode.HTML, reply_markup=_tradeplan_help_markup())
        return
    if key == "timemachine":
        _set_awaiting(context, "timemachine")
        await target_msg.reply_text(_timemachine_usage_text(), parse_mode=ParseMode.HTML, reply_markup=_timemachine_help_markup())
        return
    if key == "alert":
        _set_awaiting(context, "alert")
        await target_msg.reply_text(_alert_usage_text(), parse_mode=ParseMode.HTML, reply_markup=_alert_help_markup())
        return
    if key == "daynews":
        _set_awaiting(context, "daynews")
        await target_msg.reply_text(
            "<b>📰 Company News &amp; Today's Move</b>\n\n"
            "<b>📘 What it does:</b>\n"
            "Fetches the latest news headlines for any Indian or US company along with today's price gain/loss so you know why it is moving.\n\n"
            "<b>🛠 How to use:</b>\n"
            "Tap a stock below or reply with any company symbol like <code>RELIANCE</code> or <code>TSLA</code>.\n\n"
            "<i>👇 Pick a stock below or reply with a ticker:</i>",
            parse_mode=ParseMode.HTML,
            reply_markup=_back_to_menu_keyboard(
                [
                    [
                        InlineKeyboardButton("RELIANCE.NS", callback_data="run:daynews:RELIANCE.NS"),
                        InlineKeyboardButton("TCS.NS", callback_data="run:daynews:TCS.NS"),
                        InlineKeyboardButton("TSLA", callback_data="run:daynews:TSLA"),
                    ],
                    [InlineKeyboardButton("⬅️ Markets Menu", callback_data="menu:markets")],
                ]
            ),
        )
        return
    if key in {"earnings", "research", "pelosi"}:
        _set_awaiting(context, "earnings")
        await target_msg.reply_text(
            "<b>🏛️ US Earnings &amp; Congress Trade Tracker</b>\n\n"
            "<b>📘 What it does:</b>\n"
            "• <b>US Earnings:</b> Reads official SEC filings to show quarterly revenue, profit &amp; EPS growth.\n"
            "• <b>Congress Tracker:</b> Shows public stock trades disclosed by US Congress members (e.g. Nancy Pelosi).\n\n"
            "<b>🛠 How to use:</b>\n"
            "Tap any button below, or reply with a US stock ticker like <code>TSLA</code> or <code>NVDA</code>.\n\n"
            "<i>👇 Choose an option below:</i>",
            parse_mode=ParseMode.HTML,
            reply_markup=_back_to_menu_keyboard(
                [
                    [
                        InlineKeyboardButton("▶️ TSLA Earnings", callback_data="run:earnings:TSLA"),
                        InlineKeyboardButton("▶️ NVDA Earnings", callback_data="run:earnings:NVDA"),
                        InlineKeyboardButton("▶️ AAPL Earnings", callback_data="run:earnings:AAPL"),
                    ],
                    [InlineKeyboardButton("▶️ View Pelosi Congress Trades", callback_data="run:pelosi")],
                    [InlineKeyboardButton("⬅️ Day-Trading Studio", callback_data="cmd:daytrade")],
                ]
            ),
        )
        return

    _set_awaiting(context, None)

    manuals: dict[str, tuple[str, list[list[InlineKeyboardButton]]]] = {
        "indices": (
            "<b>📊 Live Sensex, Nifty 50 &amp; Nasdaq</b>\n\n"
            "<b>📘 What it does:</b>\n"
            "Shows live index points for <b>BSE Sensex</b>, <b>Nifty 50</b>, <b>Nasdaq</b> &amp; <b>S&amp;P 500</b>, plus whether each market rose or fell today vs yesterday.\n\n"
            "<b>🛠 How to use:</b>\n"
            "Tap <b>Show Live Results</b> below (or type <code>/indices</code> anytime).\n"
            "• 🟢 Green = up vs yesterday's close  |  🔴 Red = down vs yesterday.",
            [
                [InlineKeyboardButton("▶️ Show Live Market Indices", callback_data="run:indices")],
                [InlineKeyboardButton("⬅️ Markets Menu", callback_data="menu:markets")],
            ],
        ),
        "trends": (
            "<b>🚀 Hot Sector Trends</b>\n\n"
            "<b>📘 What it does:</b>\n"
            "Compares 30-day and 90-day performance across major Indian &amp; global sectors (IT, Pharma, Auto, Banking, US Tech) to show where momentum is strongest.\n\n"
            "<b>🛠 How to use:</b>\n"
            "Tap <b>Show Sector Trends</b> below (or type <code>/trends</code>).\n"
            "• Sectors positive in both 30D &amp; 90D have steady uptrends.",
            [
                [InlineKeyboardButton("▶️ Show Sector Trends Now", callback_data="run:trends")],
                [InlineKeyboardButton("⬅️ Invest Menu", callback_data="menu:invest")],
            ],
        ),
        "ipo": (
            "<b>🏦 Active Indian Mainboard IPOs</b>\n\n"
            "<b>📘 What it does:</b>\n"
            "Lists open or upcoming Indian mainboard IPOs with dates, price band, and an automated quality score (checking institutional demand &amp; fresh issue ratio).\n\n"
            "<b>🛠 How to use:</b>\n"
            "Tap <b>Check Active IPOs</b> below (or type <code>/ipo</code>).",
            [
                [InlineKeyboardButton("▶️ Check Active IPOs Now", callback_data="run:ipo")],
                [InlineKeyboardButton("⬅️ Invest Menu", callback_data="menu:invest")],
            ],
        ),
        "rates": (
            "<b>🪙 Gold, Silver, Bank FD &amp; RD Rates</b>\n\n"
            "<b>📘 What it does:</b>\n"
            "Shows live Indian Gold &amp; Silver ETF prices (<code>GOLDBEES</code>, <code>SILVERBEES</code>), top PSU Bank Fixed Deposit rates, and Recurring Deposit returns.\n\n"
            "<b>🛠 How to use:</b>\n"
            "Tap <b>Show Live Rates</b> below (or type <code>/rates</code>).",
            [
                [InlineKeyboardButton("▶️ Show Gold, FD & RD Rates", callback_data="run:rates")],
                [InlineKeyboardButton("⬅️ Invest Menu", callback_data="menu:invest")],
            ],
        ),
        "portfolio": (
            "<b>💼 My Portfolio Tracker</b>\n\n"
            "<b>📘 What it does:</b>\n"
            "Lists all your logged buy trades, fetches live stock prices, and calculates total Profit/Loss and holding days (for Indian LTCG/STCG tax tracking).\n\n"
            "<b>🛠 How to use:</b>\n"
            "Tap <b>Load My Portfolio</b> below (or use <b>Log a Buy Trade</b> first if your list is empty).",
            [
                [InlineKeyboardButton("▶️ Load My Portfolio Now", callback_data="run:portfolio")],
                [
                    InlineKeyboardButton("➕ Log a Buy Trade", callback_data="guide:buy"),
                    InlineKeyboardButton("⬅️ Portfolio Menu", callback_data="menu:portfolio"),
                ],
            ],
        ),
        "users": (
            "<b>👥 Family Access Manager (Owner Only)</b>\n\n"
            "<b>📘 What it does:</b>\n"
            "Lets you authorize family members (Father, Sister, etc.) so each person gets their own private portfolio, alerts, and trade plans.\n\n"
            "<b>🛠 How to use:</b>\n"
            "1. Ask them to open <code>@Arthik_Financial_Bot</code> and tap Start — the bot displays their User ID.\n"
            "2. Run <code>/allow &lt;user_id&gt; Father</code> to approve (or <code>/revoke &lt;user_id&gt;</code> to remove).",
            [
                [InlineKeyboardButton("▶️ List Authorized Users", callback_data="run:users")],
                [InlineKeyboardButton("⬅️ Portfolio Menu", callback_data="menu:portfolio")],
            ],
        ),
        "scan": (
            "<b>1️⃣ Stock Scanner — Find Moving Stocks</b>\n\n"
            "<b>📘 What it does:</b>\n"
            "Scans top Indian NSE and US stocks to spot simple price setups — saving you from checking charts manually.\n\n"
            "<b>🛠 How to use &amp; what patterns mean:</b>\n"
            "Tap a market below (or type <code>/scan</code>). Signals we spot:\n"
            "• <b>20D Breakout:</b> Today's price beat the highest close of the last 20 days.\n"
            "• <b>Bull Flag:</b> Strong rally followed by a calm pause.\n"
            "• <b>Oversold Bounce:</b> Stock dropped sharply (RSI &lt; 30) and just bounced up.\n"
            "• <b>Opening-Range Breakout:</b> Broke above its first 15-minute high today.\n\n"
            "<i>👇 Choose which market to scan now:</i>",
            [
                [
                    InlineKeyboardButton("🇮🇳 Scan India Stocks", callback_data="run:scan:india"),
                    InlineKeyboardButton("🇺🇸 Scan US Stocks", callback_data="run:scan:us"),
                ],
                [InlineKeyboardButton("⚡ Scan Opening-Range Breakouts", callback_data="run:scan:orb")],
                [InlineKeyboardButton("⬅️ Day-Trading Studio", callback_data="cmd:daytrade")],
            ],
        ),
        "risk": (
            "<b>4️⃣ Share Size &amp; Risk Check</b>\n\n"
            "<b>📘 What it does:</b>\n"
            "Calculates <b>how many shares</b> to buy from your active trade plan so that even if your Stop-Loss hits, you never lose more than your limit (default ₹1,500 India / $50 US).\n\n"
            "<b>🛠 How to use:</b>\n"
            "1. Create a plan first using Step 2 (<code>/tradeplan RELIANCE</code>).\n"
            "2. Tap <b>Check Risk Now</b> to get a <b>PASS</b> or <b>BLOCK</b> safety check.\n"
            "3. Change your limits anytime with <code>/rules IN 100000 1500</code> or <code>/rules US 5000 50</code>.",
            [
                [InlineKeyboardButton("▶️ Check Risk on Active Plan", callback_data="run:risk:")],
                [InlineKeyboardButton("⚙️ View My Current Rules", callback_data="run:rules")],
                [InlineKeyboardButton("⬅️ Day-Trading Studio", callback_data="cmd:daytrade")],
            ],
        ),
        "paper": (
            "<b>📝 Practice (Paper) Trade Log</b>\n\n"
            "<b>📘 What it does:</b>\n"
            "Records simulated day trades you approved after passing Risk Check — so you can test strategies with zero real money.\n\n"
            "<b>🛠 How to use:</b>\n"
            "Tap <b>Open Practice Log</b> below, or approve a trade after running <b>Share Size &amp; Risk Check</b>.",
            [
                [InlineKeyboardButton("▶️ Open Practice Trade Log", callback_data="run:paper")],
                [InlineKeyboardButton("⬅️ Day-Trading Studio", callback_data="cmd:daytrade")],
            ],
        ),
    }

    if key in manuals:
        text, rows = manuals[key]
        await target_msg.reply_text(
            text,
            parse_mode=ParseMode.HTML,
            reply_markup=_back_to_menu_keyboard(rows),
        )


def _tutorial_home_keyboard() -> InlineKeyboardMarkup:
    return _back_to_menu_keyboard(
        [
            [InlineKeyboardButton("1️⃣ Stock & Share Market Basics (NSE, BSE & US)", callback_data="tutorial:stocks")],
            [InlineKeyboardButton("2️⃣ How to Trade Stocks & Day Trading Safely", callback_data="tutorial:trading")],
            [InlineKeyboardButton("3️⃣ ETFs, Index Funds, Gold & Silver Explained", callback_data="tutorial:etfs")],
            [InlineKeyboardButton("4️⃣ Fixed Deposit (FD), Recurring Deposit (RD) & Tax", callback_data="tutorial:fdrd")],
            [InlineKeyboardButton("5️⃣ How to Use Arth-AI Daily (Full Routine)", callback_data="tutorial:bot")],
        ]
    )


async def _send_tutorial_home(target_msg: Message) -> None:
    await target_msg.reply_text(
        "<b>🎓 Beginner Tutorial — Markets, ETFs, FD/RD &amp; How to Use Arth-AI</b>\n\n"
        "Learn everything step by step in plain English — from buying your first share, "
        "to safe day-trading, ETFs, Fixed Deposits (FD) &amp; Recurring Deposits (RD), "
        "plus the exact bot buttons to use for each step.\n\n"
        "<i>👇 Pick a lesson below (start at 1️⃣ or jump to any topic):</i>",
        parse_mode=ParseMode.HTML,
        reply_markup=_tutorial_home_keyboard(),
    )


async def _send_tutorial_lesson(target_msg: Message, topic: str) -> None:
    key = (topic or "stocks").strip().lower()
    alias_map = {
        "1": "stocks",
        "stock": "stocks",
        "share": "stocks",
        "shares": "stocks",
        "2": "trading",
        "trade": "trading",
        "daytrade": "trading",
        "3": "etfs",
        "etf": "etfs",
        "gold": "etfs",
        "4": "fdrd",
        "fd": "fdrd",
        "rd": "fdrd",
        "5": "bot",
        "routine": "bot",
    }
    key = alias_map.get(key, key)

    lessons: dict[str, tuple[str, list[list[InlineKeyboardButton]]]] = {
        "stocks": (
            "<b>🎓 Lesson 1/5: Stock &amp; Share Market Basics</b>\n\n"
            "<b>📘 What is a Stock / Share?</b>\n"
            "Buying 1 share makes you a tiny part-owner of a real business (like Reliance, TCS, or Apple).\n"
            "• <b>Stock Exchanges:</b> India has <b>NSE</b> (<code>.NS</code>) &amp; <b>BSE</b> (<code>.BO</code>); the US has <b>Nasdaq</b> &amp; NYSE.\n"
            "• <b>Market Indices:</b> Scoreboards like <b>BSE Sensex</b> (top 30 Indian companies), <b>Nifty 50</b> (top 50 NSE), &amp; <b>Nasdaq</b> track overall market mood.\n"
            "• <b>Investing vs Trading:</b> <i>Investing</i> = holding strong businesses for months/years to compound wealth. <i>Trading</i> = capturing shorter price moves over days or the same day.\n"
            "• <b>Key Terms:</b> <i>P/E Ratio</i> (price vs profit), <i>Market Cap</i> (company size), <i>52W High/Low</i> (1-year range).\n\n"
            "<b>🤖 How to use Arth-AI for Lesson 1:</b>\n"
            "1. Type any company name (e.g. <code>Reliance</code> or <code>Tata</code>) or run <code>/search reliance</code> to see <b>NSE + BSE prices side-by-side</b> and today vs yesterday move.\n"
            "2. Check market mood with <b>Live Sensex/Nifty/Nasdaq</b> (<code>/indices</code>).\n"
            "3. Find top quality stocks in a sector using <b>Best Stocks</b> (<code>/screen IT</code>).",
            [
                [
                    InlineKeyboardButton("🔍 Try Stock Search", callback_data="guide:search"),
                    InlineKeyboardButton("📊 Check Live Indices", callback_data="guide:indices"),
                ],
                [InlineKeyboardButton("🏆 Best Stocks by Sector", callback_data="guide:screen")],
                [
                    InlineKeyboardButton("📚 All Lessons", callback_data="menu:tutorial"),
                    InlineKeyboardButton("➡️ Next: Stock Trading", callback_data="tutorial:trading"),
                ],
            ],
        ),
        "trading": (
            "<b>🎓 Lesson 2/5: How to Do Stock &amp; Day Trading Safely</b>\n\n"
            "<b>📘 Two Golden Rules Before You Buy:</b>\n"
            "1. <b>Set a Stop-Loss (SL) First:</b> Your safety exit price if the trade goes wrong — so a small loss never wipes out your savings.\n"
            "2. <b>Aim for 2R Target (2× Reward vs Risk):</b> Risk ₹10 per share to target ₹20 gain. Even winning 45% of trades makes profit!\n"
            "• <b>Swing Trading (Days–Weeks):</b> Follow 20-day / 50-day moving averages &amp; RSI trend.\n"
            "• <b>Day Trading (Same Day):</b> Trade clean breakouts above the first 15-min high (<i>Opening Range Breakout</i>) and close by 3:20 PM IST.\n"
            "• <b>Position Sizing:</b> Max loss per trade ÷ (Entry − Stop-Loss) = exact safe shares to buy.\n\n"
            "<b>🤖 How to use Arth-AI for Lesson 2:</b>\n"
            "• <b>15-Day Swing Forecast:</b> Run <code>/predict TCS</code> for price targets &amp; chart.\n"
            "• <b>5-Step Day-Trading Studio (<code>/daytrade</code>):</b>\n"
            "  1️⃣ <code>/scan</code> — Find moving setups automatically\n"
            "  2️⃣ <code>/tradeplan RELIANCE</code> — Get exact Entry, Stop &amp; 2R Target\n"
            "  3️⃣ <code>/timemachine</code> — Test 10,000 simulated outcomes first\n"
            "  4️⃣ <code>/risk</code> — Check max-loss PASS/BLOCK &amp; share count\n"
            "  5️⃣ <code>/alert plan</code> &amp; <code>/paper</code> — Live alerts &amp; practice log",
            [
                [
                    InlineKeyboardButton("⚡ Open Day-Trading Studio", callback_data="cmd:daytrade"),
                    InlineKeyboardButton("🔮 Try 15D Forecast", callback_data="guide:predict"),
                ],
                [
                    InlineKeyboardButton("⬅️ Market Basics", callback_data="tutorial:stocks"),
                    InlineKeyboardButton("📚 All Lessons", callback_data="menu:tutorial"),
                    InlineKeyboardButton("➡️ Next: ETFs", callback_data="tutorial:etfs"),
                ],
            ],
        ),
        "etfs": (
            "<b>🎓 Lesson 3/5: ETFs, Index Funds, Gold &amp; Silver</b>\n\n"
            "<b>📘 What is an ETF (Exchange Traded Fund)?</b>\n"
            "An ETF bundles dozens of shares or commodities into <b>1 single unit</b> you buy/sell on NSE/BSE just like a stock — lowering risk while keeping fees tiny.\n"
            "• <b>Index ETFs (e.g. <code>NIFTYBEES</code>, <code>QQQ</code>):</b> Buying <code>NIFTYBEES</code> owns India's top 50 Nifty companies in one click.\n"
            "• <b>Gold &amp; Silver ETFs (<code>GOLDBEES</code>, <code>SILVERBEES</code>):</b> Digital gold/silver that tracks pure market prices with zero making charges or storage worry.\n"
            "• <b>Why Hold ETFs?</b> Great long-term core wealth (Equity ETF) + crash protection (Gold ETF).\n\n"
            "<b>🤖 How to use Arth-AI for Lesson 3:</b>\n"
            "1. Check live <code>GOLDBEES</code> &amp; <code>SILVERBEES</code> rates in <b>Gold, FD &amp; RD Rates</b> (<code>/rates</code>).\n"
            "2. Check 30-day &amp; 90-day momentum across Indian/US ETFs in <b>Sector Trends</b> (<code>/trends</code>).\n"
            "3. Plan how much to put in Equity vs Gold vs Safe Debt with <b>Money Split</b> (<code>/allocate 100000 moderate</code>).",
            [
                [
                    InlineKeyboardButton("🪙 Live Gold & Silver ETFs", callback_data="guide:rates"),
                    InlineKeyboardButton("🚀 Check Market Trends", callback_data="guide:trends"),
                ],
                [InlineKeyboardButton("🥧 Open Money Split Planner", callback_data="guide:allocate")],
                [
                    InlineKeyboardButton("⬅️ Trading", callback_data="tutorial:trading"),
                    InlineKeyboardButton("📚 All Lessons", callback_data="menu:tutorial"),
                    InlineKeyboardButton("➡️ Next: FD & RD", callback_data="tutorial:fdrd"),
                ],
            ],
        ),
        "fdrd": (
            "<b>🎓 Lesson 4/5: Fixed Deposit (FD), Recurring Deposit (RD) &amp; Tax</b>\n\n"
            "<b>📘 Safe Savings Before Market Risk:</b>\n"
            "• <b>Fixed Deposit (FD):</b> Lock a lump sum (e.g. ₹1,00,000) in a bank for fixed guaranteed interest (~6.5%–7.5% p.a.). Best for your <b>emergency fund</b> &amp; goals under 2 years (DICGC insures up to ₹5L per bank).\n"
            "• <b>Recurring Deposit (RD):</b> Deposit a fixed amount every month (e.g. ₹5,000/month) with quarterly compounding — perfect for turning monthly salary savings into safe capital.\n"
            "• <b>Smart Indian Tax Rules:</b>\n"
            "  – <b>Stocks / Equity ETFs:</b> Held &lt;1 yr = 20% STCG; &gt;1 yr = ₹1.25L tax-free/yr, 12.5% above.\n"
            "  – <b>FD / RD Interest:</b> Taxed at your income slab (banks cut TDS if annual interest crosses limit).\n\n"
            "<b>🤖 How to use Arth-AI for Lesson 4:</b>\n"
            "1. Run <code>/rates</code> to compare PSU Bank FD rates, RD maturity amounts &amp; Gold ETFs.\n"
            "2. Run <code>/allocate 100000 low</code> to build a conservative FD + Gold + Equity plan.\n"
            "3. Track buys with <code>/buy</code> and verify exact STCG/LTCG/FD tax via <code>/tax</code>.",
            [
                [
                    InlineKeyboardButton("🪙 Compare FD, RD & Gold", callback_data="guide:rates"),
                    InlineKeyboardButton("🧾 Try Tax Calculator", callback_data="guide:tax"),
                ],
                [
                    InlineKeyboardButton("💼 Log Portfolio Buy", callback_data="guide:buy"),
                    InlineKeyboardButton("🥧 Low-Risk Split", callback_data="guide:allocate"),
                ],
                [
                    InlineKeyboardButton("⬅️ ETFs & Gold", callback_data="tutorial:etfs"),
                    InlineKeyboardButton("📚 All Lessons", callback_data="menu:tutorial"),
                    InlineKeyboardButton("➡️ Next: Bot Routine", callback_data="tutorial:bot"),
                ],
            ],
        ),
        "bot": (
            "<b>🎓 Lesson 5/5: Complete Arth-AI Daily Routine</b>\n\n"
            "<b>🤖 How to use Arth-AI daily (Beginner → Pro):</b>\n"
            "• <b>🌅 Morning Check (9:00–9:15 AM IST):</b>\n"
            "  Read the auto 9:00 AM briefing or tap <b>Live Indices</b> (<code>/indices</code>) + <b>Company News</b> (<code>/daynews</code>).\n"
            "• <b>🔍 Checking Any Stock or ETF:</b>\n"
            "  Just type a company name (<code>Reliance</code>, <code>Nvidia</code>) → tap <b>15-Day Forecast</b> (<code>/predict</code>) → check <b>Best Stocks</b> (<code>/screen</code>).\n"
            "• <b>🛡 Building Safe Long-Term Wealth:</b>\n"
            "  Keep emergency funds in <b>FD/RD</b> (<code>/rates</code>), build core wealth in <b>ETFs/Stocks</b> (<code>/allocate</code>, <code>/ipo</code>), log trades in <code>/buy</code>, and check tax with <code>/tax</code>.\n"
            "• <b>⚡ Practice Day Trading Safely:</b>\n"
            "  Always follow <b>1→5 Day-Trading Studio</b> (<code>/daytrade</code>) &amp; run <code>/timemachine</code> + <code>/risk</code> before risking real money.\n"
            "• <b>🔔 Set Alerts &amp; Relax:</b>\n"
            "  Use <code>/alert RELIANCE 1320 above</code> so the bot notifies you automatically.",
            [
                [
                    InlineKeyboardButton("🔍 Search & Markets", callback_data="menu:markets"),
                    InlineKeyboardButton("📈 Predict & Wealth", callback_data="menu:invest"),
                ],
                [
                    InlineKeyboardButton("⚡ Day-Trading Studio", callback_data="cmd:daytrade"),
                    InlineKeyboardButton("💼 Portfolio & Tax", callback_data="menu:portfolio"),
                ],
                [
                    InlineKeyboardButton("⬅️ FD, RD & Tax", callback_data="tutorial:fdrd"),
                    InlineKeyboardButton("📚 All Lessons", callback_data="menu:tutorial"),
                ],
            ],
        ),
    }

    lesson = lessons.get(key)
    if lesson is None:
        await _send_tutorial_home(target_msg)
        return
    text, rows = lesson
    await target_msg.reply_text(
        text,
        parse_mode=ParseMode.HTML,
        reply_markup=_back_to_menu_keyboard(rows),
    )


@authorized_only
async def tutorial_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /tutorial [topic]: show interactive investing, trading, ETF, FD/RD & bot tutorial."""
    _set_awaiting(context, None)
    if context.args:
        await _send_tutorial_lesson(update.effective_message, context.args[0])
        return
    await _send_tutorial_home(update.effective_message)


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
        await _send_home_dashboard(target_msg, user_id)
        return

    if data == "mode:picker":
        _set_awaiting(context, None)
        cur_mode = await asyncio.to_thread(get_user_experience_mode, user_id)
        await target_msg.reply_text(
            _build_mode_picker_text(cur_mode),
            parse_mode=ParseMode.HTML,
            reply_markup=_mode_selector_keyboard(cur_mode),
        )
        return

    if data in {"mode:pro", "mode:beginner"}:
        _set_awaiting(context, None)
        target_mode = "pro" if data == "mode:pro" else "beginner"
        await asyncio.to_thread(set_user_experience_mode, user_id, target_mode)
        await _send_home_dashboard(target_msg, user_id, mode_override=target_mode)
        return

    if data == "mod:scan":
        _set_awaiting(context, "scan")
        await target_msg.reply_text(
            "<b>🔍 Module: Market &amp; ORB Scanner</b>\n\n"
            "Launch an instant scan below or reply with a custom watchlist (e.g. <code>RELIANCE,TCS,NVDA</code> or <code>TSLA orb</code>):",
            parse_mode=ParseMode.HTML,
            reply_markup=_pro_scan_module_keyboard(),
        )
        return

    if data == "mod:risk":
        _set_awaiting(context, None)
        cfg = await asyncio.to_thread(get_or_create_trader_config, user_id)
        await target_msg.reply_text(
            "<b>⚖️ Module: Position Sizing &amp; Risk Rules</b>\n\n"
            f"• <b>India:</b> Budget ₹{cfg.budget_inr:,.0f} | Max Loss/Trade ₹{cfg.max_loss_inr:,.0f}\n"
            f"• <b>US:</b> Budget ${cfg.budget_usd:,.0f} | Max Loss/Trade ${cfg.max_loss_usd:,.0f}\n"
            f"• <b>Guardrails:</b> Max Pos {cfg.max_position_pct:.0f}% | Cash Buffer {cfg.cash_buffer_pct:.0f}% | Min R:R {cfg.min_reward_risk:.1f} | Trades/Day {cfg.max_trades_per_day}\n\n"
            "<i>Tap a 1-click preset below or send custom limits:</i> <code>/rules IN 200000 2500</code>",
            parse_mode=ParseMode.HTML,
            reply_markup=_pro_risk_module_keyboard(),
        )
        return

    if data.startswith("setrules:"):
        _set_awaiting(context, None)
        _, mkt, raw_b, raw_l = data.split(":", 3)
        b_val, l_val = float(raw_b), float(raw_l)
        if mkt == "IN":
            cfg = await asyncio.to_thread(update_trader_config, user_id, budget_inr=b_val, max_loss_inr=l_val)
            summary = f"India Budget ₹{cfg.budget_inr:,.0f} | Max Loss/Trade ₹{cfg.max_loss_inr:,.0f}"
        else:
            cfg = await asyncio.to_thread(update_trader_config, user_id, budget_usd=b_val, max_loss_usd=l_val)
            summary = f"US Budget ${cfg.budget_usd:,.0f} | Max Loss/Trade ${cfg.max_loss_usd:,.0f}"
        await target_msg.reply_text(
            f"✅ <b>Risk Preset Saved:</b> {_esc(summary)}",
            parse_mode=ParseMode.HTML,
            reply_markup=_pro_risk_module_keyboard(),
        )
        return

    if data == "mod:research":
        _set_awaiting(context, None)
        await target_msg.reply_text(
            "<b>🏛 Module: Macro, Sector Alpha, SEC EDGAR &amp; Congress PTRs</b>\n\n"
            "Select any data feed directly — instant execution:",
            parse_mode=ParseMode.HTML,
            reply_markup=_pro_research_module_keyboard(),
        )
        return

    if data == "mod:portfolio":
        _set_awaiting(context, None)
        await target_msg.reply_text(
            "<b>💼 Module: Portfolio P&amp;L, Gold/FD/RD &amp; Liquidation Tax</b>\n\n"
            "Direct access to holdings valuation, bank/ETF benchmarks, allocation split &amp; tax calculations:",
            parse_mode=ParseMode.HTML,
            reply_markup=_pro_portfolio_module_keyboard(is_owner=is_owner_user(user_id)),
        )
        return

    if data == "mod:alerts":
        _set_awaiting(context, "alert")
        await target_msg.reply_text(
            "<b>🔔 Module: Live Price, Stop &amp; Target Alerts</b>\n\n"
            "Reply with rule: <code>SYMBOL PRICE</code> • <code>TSLA stop 355</code> • <code>NVDA pct:3</code>",
            parse_mode=ParseMode.HTML,
            reply_markup=_alert_help_markup(),
        )
        return

    if data.startswith("pro:"):
        fn_key = data.split(":", 1)[1].strip().lower()
        if fn_key == "search":
            _set_awaiting(context, "search")
            await target_msg.reply_text(
                "<b>🔎 Pro Quick Search</b> — Reply with ticker/company (NSE+BSE+GIF), or tap preset:",
                parse_mode=ParseMode.HTML,
                reply_markup=_search_help_markup(),
            )
            return
        if fn_key == "predict":
            _set_awaiting(context, "predict")
            await target_msg.reply_text(
                "<b>🔮 Pro Quant Forecast</b> — Reply with ticker (e.g. <code>TCS.NS</code>, <code>NVDA</code>) for 15D Ridge + Green/Red GIF:",
                parse_mode=ParseMode.HTML,
                reply_markup=_predict_help_markup(),
            )
            return
        if fn_key == "tradeplan":
            _set_awaiting(context, "tradeplan")
            await target_msg.reply_text(
                "<b>📐 Pro Trade Plan</b> — Reply <code>SYMBOL [or-mid|or-low|pct:1.5|atr:1.5] [1R|2R|3R|price:X]</code> (includes 5m Candle GIF):",
                parse_mode=ParseMode.HTML,
                reply_markup=_tradeplan_help_markup(),
            )
            return
        if fn_key == "timemachine":
            _set_awaiting(context, "timemachine")
            await target_msg.reply_text(
                "<b>⏳ Pro 10,000-Replay Time Machine</b> — Reply with ticker or run active plan:",
                parse_mode=ParseMode.HTML,
                reply_markup=_timemachine_help_markup(),
            )
            return
        if fn_key == "daynews":
            _set_awaiting(context, "daynews")
            await target_msg.reply_text(
                "<b>📰 Pro Ticker News</b> — Reply with ticker (e.g. <code>RELIANCE</code>, <code>TSLA</code>):",
                parse_mode=ParseMode.HTML,
                reply_markup=_back_to_menu_keyboard(
                    [[InlineKeyboardButton("RELIANCE.NS", callback_data="run:daynews:RELIANCE.NS"), InlineKeyboardButton("TSLA", callback_data="run:daynews:TSLA")]]
                ),
            )
            return
        if fn_key == "buy":
            _set_awaiting(context, "buy")
            await target_msg.reply_text(
                "<b>➕ Log Buy Trade</b> — Reply <code>SYMBOL QTY PRICE [YYYY-MM-DD]</code> (e.g. <code>INFY.NS 20 1520 2024-06-10</code>):",
                parse_mode=ParseMode.HTML,
                reply_markup=_back_to_menu_keyboard(),
            )
            return
        if fn_key == "tax":
            _set_awaiting(context, "tax")
            await target_msg.reply_text(
                "<b>🧾 Pro Liquidation Tax</b> — Reply <code>SYMBOL</code> or <code>buy sell qty days [equity|gold|fd]</code>:",
                parse_mode=ParseMode.HTML,
                reply_markup=_tax_help_markup(),
            )
            return

    if data == "menu:tutorial":
        _set_awaiting(context, None)
        await _send_tutorial_home(target_msg)
        return

    if data.startswith("tutorial:"):
        _set_awaiting(context, None)
        topic = data.split(":", 1)[1]
        await _send_tutorial_lesson(target_msg, topic)
        return

    if data == "menu:markets":
        _set_awaiting(context, None)
        await target_msg.reply_text(
            "<b>🔍 Search &amp; Markets</b>\n\n"
            "Check live NSE + BSE prices, Compare Today vs Yesterday, or read company news.\n"
            "<i>Every button shows a quick how-to guide first before running:</i>",
            parse_mode=ParseMode.HTML,
            reply_markup=_markets_menu_keyboard(),
        )
        return

    if data == "menu:invest":
        _set_awaiting(context, None)
        await target_msg.reply_text(
            "<b>📈 Predict &amp; Wealth Tools</b>\n\n"
            "Forecast stock trends, pick strong sector stocks, check active IPOs, Gold/FD rates, and plan your money split.\n"
            "<i>Tap any tool below to see its manual and run it:</i>",
            parse_mode=ParseMode.HTML,
            reply_markup=_invest_menu_keyboard(),
        )
        return

    if data == "menu:portfolio":
        _set_awaiting(context, None)
        await target_msg.reply_text(
            "<b>💼 Portfolio &amp; Tax Tools</b>\n\n"
            "Log your purchases, check live Profit/Loss, and calculate Indian capital gains tax.\n"
            "<i>Tap any tool below to see its guide first:</i>",
            parse_mode=ParseMode.HTML,
            reply_markup=_portfolio_menu_keyboard(is_owner=is_owner_user(user_id)),
        )
        return

    if data == "menu:guide":
        _set_awaiting(context, None)
        cur_mode = await asyncio.to_thread(get_user_experience_mode, user_id)
        await target_msg.reply_text(
            "<b>📖 Quick Guide — How Arth-AI Works</b>\n\n"
            "1️⃣ <b>Instant Price Check:</b> Just type any company name (like <code>Reliance</code> or <code>Tesla</code>) in chat to get NSE + BSE live prices + Growth/Fall GIF.\n"
            "2️⃣ <b>Two Saved Modes per Family Member:</b>\n"
            "   • <b>🌱 Beginner Mode</b> shows <i>What it does + How to use</i> manuals before running tools.\n"
            "   • <b>⚡ Pro Mode</b> unlocks fast direct modules (<i>Scanner, Trade Cockpit, Risk Sizer, SEC Research</i>).\n"
            "   Switch anytime with <code>/mode</code>, <code>/pro</code>, or <code>/beginner</code>.\n"
            "3️⃣ <b>Top Tutorial Always Available:</b> Tap the top <b>Beginner Tutorial</b> button (or send <code>/tutorial</code>) anytime.\n"
            "4️⃣ <b>Private Family Accounts:</b> Portfolios, modes, alerts, and plans stay isolated per Telegram user.",
            parse_mode=ParseMode.HTML,
            reply_markup=_main_menu_keyboard(mode=cur_mode),
        )
        return

    if data.startswith("guide:"):
        fn_key = data.split(":", 1)[1]
        await _send_function_manual(target_msg, fn_key, context, user_id=user_id)
        return

    if data in {"cmd:indices", "run:indices"}:
        _set_awaiting(context, None)
        await _execute_indices(target_msg)
        return

    if data in {"cmd:trends", "run:trends"}:
        _set_awaiting(context, None)
        await _execute_trends(target_msg)
        return

    if data in {"cmd:ipo", "run:ipo"}:
        _set_awaiting(context, None)
        await _execute_ipo(target_msg)
        return

    if data in {"cmd:rates", "run:rates"}:
        _set_awaiting(context, None)
        await _execute_rates(target_msg)
        return

    if data in {"cmd:portfolio", "run:portfolio"}:
        _set_awaiting(context, None)
        await _execute_portfolio(target_msg, user_id=user_id)
        return

    if data == "run:users":
        _set_awaiting(context, None)
        if not is_owner_user(user_id):
            await target_msg.reply_text("⛔ Only the bot owner can view authorized family users.")
            return
        users = await asyncio.to_thread(get_all_authorized_users)
        lines = [f"<b>👥 Authorized Family Users ({len(users)})</b>\n"]
        for u in users:
            tag = "👑 Owner" if u["is_owner"] else _esc(u["label"])
            lines.append(f"• <b>{tag}</b> — ID: <code>{u['user_id']}</code>")
        lines.append("\n• Add: <code>/allow &lt;id&gt; Father</code>\n• Remove: <code>/revoke &lt;id&gt;</code>")
        await target_msg.reply_text("\n".join(lines), parse_mode=ParseMode.HTML, reply_markup=_portfolio_menu_keyboard(is_owner=True))
        return

    if data == "run:rules":
        _set_awaiting(context, None)
        cfg = await asyncio.to_thread(get_or_create_trader_config, user_id)
        await target_msg.reply_text(
            "<b>⚙️ Your Day-Trader Risk Rules</b>\n\n"
            f"• <b>India:</b> Budget ₹{cfg.budget_inr:,.0f} | Max Loss/Trade ₹{cfg.max_loss_inr:,.0f}\n"
            f"• <b>US:</b> Budget ${cfg.budget_usd:,.0f} | Max Loss/Trade ${cfg.max_loss_usd:,.0f}\n"
            f"• Cash Buffer: {cfg.cash_buffer_pct:.0f}% | Max Position: {cfg.max_position_pct:.0f}% | Min R:R: {cfg.min_reward_risk:.1f}\n\n"
            "<b>Change limits anytime:</b>\n"
            "• <code>/rules IN 100000 1500</code>\n"
            "• <code>/rules US 5000 50</code>",
            parse_mode=ParseMode.HTML,
            reply_markup=_daytrade_hub_keyboard(),
        )
        return

    if data.startswith("prompt:"):
        fn_key = data.split(":", 1)[1]
        await _send_function_manual(target_msg, fn_key, context, user_id=user_id)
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

    if data.startswith("chart:search:"):
        _set_awaiting(context, None)
        sym = data.split(":", 2)[2]
        wait_msg = await target_msg.reply_text(
            f"📊 Rendering Green/Red Growth &amp; Fall graph for <b>{_esc(sym)}</b>...",
            parse_mode=ParseMode.HTML,
        )
        try:
            bundle = await asyncio.to_thread(fetch_company_with_exchange_twin, sym)
            primary = bundle["primary"]
            twin = bundle.get("exchange_twin")
            chart_buf = await asyncio.to_thread(generate_growth_fall_chart, primary, twin)
            pts = float(primary.get("points_change") or 0.0)
            pct = float(primary.get("pct_change") or 0.0)
            dot = "🟢" if pts >= 0 else "🔴"
            safe_s = primary["symbol"][:24]
            await target_msg.reply_photo(
                photo=chart_buf,
                caption=(
                    f"{dot} <b>Green/Red Growth &amp; Fall Graph — {_esc(primary['symbol'])}</b>\n"
                    f"Latest: <b>{_esc(format_price(primary['today_close'], primary['symbol']))}</b> "
                    f"({pts:+,.2f} pts / {pct:+.2f}%)"
                ),
                parse_mode=ParseMode.HTML,
                reply_markup=_back_to_menu_keyboard(
                    [[InlineKeyboardButton("🎬 Watch Growth/Fall GIF", callback_data=f"anim:search:{safe_s}")]]
                ),
            )
            await wait_msg.delete()
        except Exception as exc:
            await wait_msg.edit_text(f"❌ Could not draw graph: {_esc(exc)}", parse_mode=ParseMode.HTML)
        return

    if data.startswith("anim:search:"):
        _set_awaiting(context, None)
        sym = data.split(":", 2)[2]
        wait_msg = await target_msg.reply_text(
            f"🎬 Generating Growth/Fall animation for <b>{_esc(sym)}</b>...",
            parse_mode=ParseMode.HTML,
        )
        try:
            bundle = await asyncio.to_thread(fetch_company_with_exchange_twin, sym)
            primary = bundle["primary"]
            twin = bundle.get("exchange_twin")
            anim_buf = await asyncio.to_thread(generate_growth_fall_animation_gif, primary, twin)
            pts = float(primary.get("points_change") or 0.0)
            pct = float(primary.get("pct_change") or 0.0)
            dot = "🟢" if pts >= 0 else "🔴"
            safe_s = primary["symbol"][:24]
            sent = await _send_animation_safe(
                target_msg,
                anim_buf,
                f"🎬 <b>Growth &amp; Fall Animation — {_esc(primary['symbol'])}</b>\n"
                f"{dot} {pts:+,.2f} pts ({pct:+.2f}%) | {_esc(primary.get('comparison_summary', ''))}",
                reply_markup=_back_to_menu_keyboard(
                    [[InlineKeyboardButton("🟢🔴 Static Green/Red Graph", callback_data=f"chart:search:{safe_s}")]]
                ),
            )
            if not sent:
                chart_buf = await asyncio.to_thread(generate_growth_fall_chart, primary, twin)
                await target_msg.reply_photo(photo=chart_buf, caption=f"{dot} {_esc(primary['symbol'])}", parse_mode=ParseMode.HTML)
            await wait_msg.delete()
        except Exception as exc:
            await wait_msg.edit_text(f"❌ Could not render animation: {_esc(exc)}", parse_mode=ParseMode.HTML)
        return

    if data.startswith("anim:predict:"):
        _set_awaiting(context, None)
        ticker = data.split(":", 2)[2]
        wait_msg = await target_msg.reply_text(
            f"🎬 Generating 15D Growth/Fall animation for <b>{_esc(ticker)}</b>...",
            parse_mode=ParseMode.HTML,
        )
        try:
            analysis = await asyncio.to_thread(analyze_stock, ticker)
            anim_buf = await asyncio.to_thread(
                generate_predict_animation_gif,
                symbol=analysis["symbol"],
                dates=analysis["chart_data"]["dates"],
                closes=analysis["chart_data"]["closes"],
                forecast_dates=analysis["chart_data"]["forecast_dates"],
                forecast_prices=analysis["chart_data"]["forecast_prices"],
                signal=analysis["signal"],
                current_price=analysis["current_price"],
                target_price=analysis["target_15d"],
                currency=analysis["currency"],
            )
            cur = _esc(analysis["currency"])
            dot = "🟢" if analysis["upside_pct"] >= 0 else "🔴"
            await _send_animation_safe(
                target_msg,
                anim_buf,
                f"🎬 <b>15D Growth/Fall Forecast — {_esc(analysis['symbol'])}</b>\n"
                f"{dot} CMP: {cur} {analysis['current_price']:,.2f} → Target: {cur} {analysis['target_15d']:,.2f} ({analysis['upside_pct']:+.2f}%)",
                reply_markup=_back_to_menu_keyboard(),
            )
            await wait_msg.delete()
        except Exception as exc:
            await wait_msg.edit_text(f"❌ Forecast animation failed: {_esc(exc)}", parse_mode=ParseMode.HTML)
        return

    if data.startswith("anim:plan:"):
        _set_awaiting(context, None)
        sym = data.split(":", 2)[2]
        wait_msg = await target_msg.reply_text(
            f"🎬 Generating Day-Trade Green/Red Candle animation for <b>{_esc(sym)}</b>...",
            parse_mode=ParseMode.HTML,
        )
        try:
            plan = await asyncio.to_thread(analyze_entry_and_build_plan, sym)
            anim_buf = await asyncio.to_thread(generate_daytrade_plan_animation_gif, plan)
            c = _esc(plan["currency"])
            await _send_animation_safe(
                target_msg,
                anim_buf,
                f"🎬 <b>Day-Trade Candles — {_esc(plan['symbol'])}</b>\n"
                f"Entry {c} {plan['entry_price']:,.2f} | 🛑 Stop {c} {plan['stop_price']:,.2f} | 🎯 Target {c} {plan['target_price']:,.2f}",
                reply_markup=_back_to_menu_keyboard(),
            )
            await wait_msg.delete()
        except Exception as exc:
            await wait_msg.edit_text(f"❌ Day-Trade animation failed: {_esc(exc)}", parse_mode=ParseMode.HTML)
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

    if data == "cmd:daytrade":
        _set_awaiting(context, None)
        await _execute_daytrade_hub(target_msg, user_id=user_id)
        return

    if data == "cmd:risk":
        _set_awaiting(context, None)
        await _execute_risk_check(target_msg, [], user_id=user_id)
        return

    if data in {"cmd:paper", "run:paper"}:
        _set_awaiting(context, None)
        await _execute_paper_ledger(target_msg, user_id=user_id)
        return

    if data.startswith("run:scan:"):
        _set_awaiting(context, None)
        mode = data.split(":", 2)[2]
        await _execute_scan(target_msg, [mode])
        return

    if data.startswith("run:tradeplan:"):
        _set_awaiting(context, None)
        sym = data.split(":", 2)[2]
        await _execute_tradeplan(target_msg, [sym], user_id=user_id)
        return

    if data.startswith("run:tm:"):
        _set_awaiting(context, None)
        sym = data.split(":", 2)[2]
        await _execute_timemachine(target_msg, [sym] if sym else [], user_id=user_id)
        return

    if data.startswith("run:risk:"):
        _set_awaiting(context, None)
        sym = data.split(":", 2)[2]
        await _execute_risk_check(target_msg, [sym] if sym else [], user_id=user_id)
        return

    if data.startswith("run:alertplan:"):
        _set_awaiting(context, None)
        sym = data.split(":", 2)[2]
        await _execute_alert_from_plan(target_msg, sym, user_id=user_id)
        return

    if data == "run:alertlist":
        _set_awaiting(context, None)
        await _execute_alert_command(target_msg, ["list"], user_id=user_id)
        return

    if data == "run:alertclear":
        _set_awaiting(context, None)
        await _execute_alert_command(target_msg, ["clear"], user_id=user_id)
        return

    if data.startswith("run:paperbuy:"):
        _set_awaiting(context, None)
        sym = data.split(":", 2)[2]
        await _execute_paper_buy(target_msg, sym, user_id=user_id)
        return

    if data == "run:pelosi":
        _set_awaiting(context, None)
        await _execute_pelosi(target_msg, "Pelosi")
        return

    if data.startswith("run:earnings:"):
        _set_awaiting(context, None)
        sym = data.split(":", 2)[2]
        await _execute_earnings(target_msg, sym)
        return

    if data.startswith("run:daynews:"):
        _set_awaiting(context, None)
        sym = data.split(":", 2)[2]
        await _execute_daynews(target_msg, sym)
        return


# ---------------------------------------------------------------------------
# Day-Trader Workflow Handlers (from Jakeschincariol/day-trader-skill)
# ---------------------------------------------------------------------------

def _daytrade_hub_keyboard(active_sym: Optional[str] = None, mode: str = "beginner") -> InlineKeyboardMarkup:
    is_pro = (mode or "beginner").strip().lower() == "pro"
    if is_pro:
        rows: list[list[InlineKeyboardButton]] = [
            [
                InlineKeyboardButton("🇮🇳 Scan IN", callback_data="run:scan:india"),
                InlineKeyboardButton("🇺🇸 Scan US", callback_data="run:scan:us"),
                InlineKeyboardButton("⚡ ORB", callback_data="run:scan:orb"),
            ],
            [
                InlineKeyboardButton("📐 ORB / ATR Plan", callback_data="pro:tradeplan"),
                InlineKeyboardButton("⏳ 10K Time Machine", callback_data="pro:timemachine"),
            ],
            [
                InlineKeyboardButton("⚖️ Risk Check", callback_data="cmd:risk"),
                InlineKeyboardButton("⚙️ Risk Module", callback_data="mod:risk"),
            ],
            [
                InlineKeyboardButton("🔔 Alerts Module", callback_data="mod:alerts"),
                InlineKeyboardButton("📝 Paper Book", callback_data="run:paper"),
            ],
            [
                InlineKeyboardButton("📰 News", callback_data="pro:daynews"),
                InlineKeyboardButton("🏛 Research Module", callback_data="mod:research"),
            ],
            [
                InlineKeyboardButton("🌱 Switch to Beginner Guided", callback_data="mode:beginner"),
            ],
        ]
    else:
        rows = [
            [
                InlineKeyboardButton("1️⃣ Scan Moving Stocks", callback_data="guide:scan"),
                InlineKeyboardButton("2️⃣ Plan Entry & Stop", callback_data="guide:tradeplan"),
            ],
            [
                InlineKeyboardButton("3️⃣ Test Odds (10K)", callback_data="guide:timemachine"),
                InlineKeyboardButton("4️⃣ Size & Risk Check", callback_data="guide:risk"),
            ],
            [
                InlineKeyboardButton("5️⃣ Price Alerts", callback_data="guide:alert"),
                InlineKeyboardButton("📝 Practice Trade Log", callback_data="guide:paper"),
            ],
            [
                InlineKeyboardButton("📰 Ticker News", callback_data="guide:daynews"),
                InlineKeyboardButton("🏛️ Earnings & Pelosi", callback_data="guide:research"),
            ],
            [
                InlineKeyboardButton("⚡ Switch to Pro Cockpit", callback_data="mode:pro"),
            ],
        ]
    if active_sym:
        safe = active_sym[:16]
        rows.insert(
            0,
            [
                InlineKeyboardButton(f"▶️ Test {safe} (Time Machine)", callback_data=f"run:tm:{active_sym[:24]}"),
                InlineKeyboardButton(f"▶️ Check {safe} Risk", callback_data=f"run:risk:{active_sym[:24]}"),
            ],
        )
    return _back_to_menu_keyboard(rows)


def _tradeplan_usage_text() -> str:
    return (
        "<b>2️⃣ Plan Entry, Stop-Loss &amp; Target</b>\n\n"
        "<b>📘 What it does:</b>\n"
        "Checks the stock's first 15 minutes of trading (Opening Range) and automatically picks:\n"
        "• <b>Entry Price:</b> Where momentum confirms\n"
        "• <b>Stop-Loss:</b> Price to exit if trade goes wrong (protects your money)\n"
        "• <b>Target (2R):</b> Profit target equal to 2× your stop-loss distance\n\n"
        "<b>🛠 How to use:</b>\n"
        "Tap a stock below, or type <code>SYMBOL [stop_rule] [target]</code>\n"
        "• <code>RELIANCE</code> (safe default: midpoint stop, 2× target)\n"
        "• <code>TSLA pct:1.5 2R</code> (1.5% stop below entry)\n\n"
        "<i>👇 Pick a stock below or reply with a ticker:</i>"
    )


def _tradeplan_help_markup() -> InlineKeyboardMarkup:
    return _back_to_menu_keyboard(
        [
            [
                InlineKeyboardButton("RELIANCE.NS", callback_data="run:tradeplan:RELIANCE.NS"),
                InlineKeyboardButton("TCS.NS", callback_data="run:tradeplan:TCS.NS"),
                InlineKeyboardButton("INFY.NS", callback_data="run:tradeplan:INFY.NS"),
            ],
            [
                InlineKeyboardButton("TSLA", callback_data="run:tradeplan:TSLA"),
                InlineKeyboardButton("NVDA", callback_data="run:tradeplan:NVDA"),
                InlineKeyboardButton("AAPL", callback_data="run:tradeplan:AAPL"),
            ],
            [InlineKeyboardButton("⬅️ Day-Trading Studio", callback_data="cmd:daytrade")],
        ]
    )


def _timemachine_usage_text() -> str:
    return (
        "<b>3️⃣ Time Machine — Test Your Trade Odds</b>\n\n"
        "<b>📘 What it does:</b>\n"
        "Replays your trade plan <b>10,000 times</b> using the stock's actual last 60 days of 5-minute moves, then sends a fan chart showing:\n"
        "• <b>Target First %:</b> How often profit target hit before stop-loss\n"
        "• <b>Stop First %:</b> How often stop-loss hit first\n"
        "• <b>Real History:</b> What happened on actual past breakouts\n\n"
        "<b>🛠 How to use:</b>\n"
        "Tap <b>Test Active Plan</b> or any stock below, or type <code>RELIANCE</code> / <code>TSLA</code>.\n\n"
        "<i>👇 Choose a stock below to run 10,000 replays:</i>"
    )


def _timemachine_help_markup() -> InlineKeyboardMarkup:
    return _back_to_menu_keyboard(
        [
            [InlineKeyboardButton("▶️ Test My Saved Active Plan", callback_data="run:tm:")],
            [
                InlineKeyboardButton("⏳ RELIANCE.NS", callback_data="run:tm:RELIANCE.NS"),
                InlineKeyboardButton("⏳ TCS.NS", callback_data="run:tm:TCS.NS"),
            ],
            [
                InlineKeyboardButton("⏳ TSLA", callback_data="run:tm:TSLA"),
                InlineKeyboardButton("⏳ NVDA", callback_data="run:tm:NVDA"),
            ],
            [InlineKeyboardButton("⬅️ Day-Trading Studio", callback_data="cmd:daytrade")],
        ]
    )


def _alert_usage_text() -> str:
    return (
        "<b>5️⃣ Live Price, Stop &amp; Target Alerts</b>\n\n"
        "<b>📘 What it does:</b>\n"
        "Watches live prices automatically during India &amp; US market hours and sends you a message once when your price, stop-loss, or target is reached.\n\n"
        "<b>🛠 How to use:</b>\n"
        "• <code>RELIANCE 1250</code> — Alert when Reliance hits ₹1,250\n"
        "• <code>TSLA stop 355</code> or <code>NVDA target 150</code>\n"
        "• <code>INFY pct:3</code> — Alert on ±3% move\n"
        "• Or tap <b>Alert Active Plan</b> to auto-watch your Stop &amp; Target\n\n"
        "<i>👇 Tap an option below or reply with an alert rule:</i>"
    )


def _alert_help_markup() -> InlineKeyboardMarkup:
    return _back_to_menu_keyboard(
        [
            [
                InlineKeyboardButton("📌 Alert Active Plan", callback_data="run:alertplan:"),
                InlineKeyboardButton("📋 View My Alerts", callback_data="run:alertlist"),
            ],
            [
                InlineKeyboardButton("🧹 Clear All Alerts", callback_data="run:alertclear"),
            ],
        ]
    )


async def _execute_daytrade_hub(target_msg: Message, user_id: Optional[int] = None) -> None:
    clock = await asyncio.to_thread(market_clock_summary)
    cfg = await asyncio.to_thread(get_or_create_trader_config, user_id)
    mode = (getattr(cfg, "experience_mode", None) or "beginner").strip().lower()
    plan = await asyncio.to_thread(get_latest_trader_plan, user_id)
    alerts = await asyncio.to_thread(get_active_price_alerts, user_id)
    in_icon = "🟢" if clock["india_open"] else "🔴"
    us_icon = "🟢" if clock["us_open"] else "🔴"

    if mode == "pro":
        lines = [
            "<b>⚡ Arth-AI Day-Trader Hub — Pro Cockpit</b>",
            "<i>Direct modular execution (stop syntax: or-mid / or-low / pct:1.5 / atr:1.5 • target: 1.5R / 2R / price:X)</i>\n",
            f"{in_icon} <b>IN:</b> {_esc(clock['india_status'])}  |  {us_icon} <b>US:</b> {_esc(clock['us_status'])}",
            f"💼 <b>Risk Caps:</b> IN ₹{cfg.max_loss_inr:,.0f} / ₹{cfg.budget_inr:,.0f}  |  "
            f"US ${cfg.max_loss_usd:,.0f} / ${cfg.budget_usd:,.0f}  |  Min R:R {cfg.min_reward_risk:.1f}  |  🔔 Alerts: {len(alerts)}",
        ]
    else:
        lines = [
            "<b>⚡ Arth-AI Day-Trader Hub</b>",
            "<i>Follow Steps 1→5 below. Every button explains how it works before running!</i>\n",
            f"{in_icon} <b>India Market:</b> {_esc(clock['india_status'])}",
            f"{us_icon} <b>US Market:</b> {_esc(clock['us_status'])}\n",
            "<b>Simple 5-Step Flow:</b>",
            "1️⃣ <b>Scan Stocks</b> — Spot stocks moving or breaking out today",
            "2️⃣ <b>Plan Trade</b> — Auto-calculate Entry, Stop-Loss &amp; Profit Target",
            "3️⃣ <b>Test Odds</b> — Run 10,000 Time Machine simulations before risking money",
            "4️⃣ <b>Check Risk</b> — Compute safe share quantity within your budget",
            "5️⃣ <b>Price Alerts</b> — Get notified here when Stop or Target hits\n",
            f"💼 <b>Limits:</b> India Max Loss ₹{cfg.max_loss_inr:,.0f} (Budget ₹{cfg.budget_inr:,.0f}) | "
            f"US Max Loss ${cfg.max_loss_usd:,.0f} (Budget ${cfg.budget_usd:,.0f}) | 🔔 Alerts: {len(alerts)}",
        ]
    active_sym: Optional[str] = None
    if plan is not None:
        active_sym = plan.symbol
        cur = currency_symbol_for_ticker(plan.symbol)
        lines.append(
            f"📌 <b>Active Plan:</b> <code>{_esc(plan.symbol)}</code> Entry {cur} {plan.entry_price:,.2f} | "
            f"Stop {cur} {plan.stop_price:,.2f} | Target {cur} {plan.target_price:,.2f} ({plan.reward_risk:.2f}×)"
        )
    lines.append("\n<i>Not financial advice. Simulation &amp; practice trading workflow only.</i>")
    await target_msg.reply_text(
        "\n".join(lines),
        parse_mode=ParseMode.HTML,
        reply_markup=_daytrade_hub_keyboard(active_sym=active_sym, mode=mode),
    )


async def _execute_scan(target_msg: Message, args: list[str]) -> None:
    raw_mode = (args[0] if args else "india").strip().lower()
    orb = raw_mode == "orb" or (len(args) > 1 and args[1].lower() == "orb")
    scope_arg = "all" if raw_mode == "orb" and len(args) == 1 else raw_mode
    custom_syms: Optional[list[str]] = None
    if scope_arg not in {"india", "us", "usa", "nasdaq", "all", "both", "global", "orb"}:
        custom_syms = [s.strip() for s in ",".join(args).split(",") if s.strip()]
        scope_arg = "custom"

    scan_label = "Intraday ORB" if orb else f"Daily Setups ({scope_arg.upper()})"
    status_msg = await target_msg.reply_text(
        f"🔎 Scanning <b>{_esc(scan_label)}</b>...",
        parse_mode=ParseMode.HTML,
    )
    try:
        res = await asyncio.to_thread(scan_day_trade_setups, scope_arg, custom_syms, orb)
        lines = [
            f"<b>📊 Chart Scanner — {_esc(res['scope'])}</b>",
            f"<i>Scanned {res['scanned_count']}/{res['universe_count']} charts ({'Opening-Range Breakout' if orb else '20D Breakout / Bull Flag / MA20 / RSI'})</i>\n",
        ]
        hits = res.get("hits") or []
        plan_buttons: list[InlineKeyboardButton] = []
        if orb:
            if not hits:
                lines.append("⚪ No completed Opening-Range Breakouts matched in the latest session.")
            else:
                lines.append(f"<b>🔥 {len(hits)} Opening-Range Breakouts:</b>")
                for h in hits[:8]:
                    c = h["currency"]
                    lines.append(
                        f"• <b>{_esc(h['symbol'])}</b> @ {c} {h['trigger_price']:,.2f} (+{h['pct_over']:.2f}% over OR {c} {h['or_high']:,.2f}) — <i>{_esc(h['trigger_time'])}</i>"
                    )
                    if len(plan_buttons) < 3:
                        plan_buttons.append(InlineKeyboardButton(f"📐 {h['symbol'][:12]}", callback_data=f"run:tradeplan:{h['symbol'][:24]}"))
        else:
            if hits:
                lines.append(f"<b>🎯 {len(hits)} Rule Matches:</b>")
                for h in hits[:8]:
                    c = h["currency"]
                    tags = ", ".join(h["setups"])
                    rsi_s = f" | RSI {h['rsi']}" if h.get("rsi") is not None else ""
                    lines.append(
                        f"• <b>{_esc(h['symbol'])}</b>: {c} {h['price']:,.2f} ({h['chg_pct']:+.2f}%{rsi_s}) → <code>{_esc(tags)}</code>"
                    )
                    if len(plan_buttons) < 3:
                        plan_buttons.append(InlineKeyboardButton(f"📐 {h['symbol'][:12]}", callback_data=f"run:tradeplan:{h['symbol'][:24]}"))
            else:
                lines.append("⚪ No strict 20D/Bull-Flag/Oversold rule setups triggered today.")
            movers = res.get("top_movers") or []
            if movers:
                lines.append("\n<b>⚡ Top Active Movers:</b>")
                for m in movers[:4]:
                    c = m["currency"]
                    lines.append(f"• <b>{_esc(m['symbol'])}</b>: {c} {m['price']:,.2f} ({m['chg_pct']:+.2f}%)")
                    if len(plan_buttons) < 3:
                        plan_buttons.append(InlineKeyboardButton(f"📐 {m['symbol'][:12]}", callback_data=f"run:tradeplan:{m['symbol'][:24]}"))

        extra_rows: list[list[InlineKeyboardButton]] = []
        if plan_buttons:
            extra_rows.append(plan_buttons)
        extra_rows.append(
            [
                InlineKeyboardButton("🇮🇳 India Daily", callback_data="run:scan:india"),
                InlineKeyboardButton("🇺🇸 US Daily", callback_data="run:scan:us"),
                InlineKeyboardButton("⚡ ORB Scan", callback_data="run:scan:orb"),
            ]
        )
        await status_msg.edit_text(
            "\n".join(lines),
            parse_mode=ParseMode.HTML,
            reply_markup=_back_to_menu_keyboard(extra_rows),
        )
        try:
            if (res.get("hits") or res.get("top_movers")) and callable(getattr(target_msg, "reply_animation", None)):
                scan_gif = await asyncio.to_thread(generate_scanner_green_red_animation_gif, res)
                await _send_animation_safe(
                    target_msg,
                    scan_gif,
                    f"🎬 <b>Day-Trade Green vs Red Movers — {_esc(res['scope'])}</b>",
                )
        except Exception as anim_exc:
            logger.debug("Scanner animation skipped: %s", anim_exc)
    except Exception as exc:
        logger.exception("/scan failed")
        await status_msg.edit_text(
            f"❌ Scan failed: {_esc(exc)}",
            parse_mode=ParseMode.HTML,
            reply_markup=_daytrade_hub_keyboard(),
        )


def _format_tradeplan_message(plan: dict[str, Any]) -> tuple[str, InlineKeyboardMarkup]:
    sym = plan["symbol"]
    c = plan["currency"]
    st = plan["entry_status"]
    st_icon = "🟢" if st == "TRIGGERED" else ("🟡" if st in {"WAITING", "RANGE_FORMING"} else "⚪")
    lines = [
        f"<b>📐 Trade Plan — {_esc(sym)}</b> ({_esc(plan['session_date'])})",
        f"{st_icon} <b>Entry Status:</b> {_esc(st)}  |  <i>{_esc(plan['market_status'])}</i>\n",
        f"<b>Opening Range (15m):</b> {c} {plan['or_low']:,.2f} – {c} {plan['or_high']:,.2f} (Mid: {c} {plan['or_mid']:,.2f})",
        f"• <b>Planned Entry:</b> <b>{c} {plan['entry_price']:,.2f}</b> <i>({_esc(plan['entry_time'])})</i>",
        f"• <b>Stop Loss ({_esc(plan['stop_rule'])}):</b> <b>{c} {plan['stop_price']:,.2f}</b> (-{c} {plan['risk_per_share']:,.2f}/sh)",
        f"• <b>Target ({plan['target_r']:g}R):</b> <b>{c} {plan['target_price']:,.2f}</b> (+{c} {(plan['target_price'] - plan['entry_price']):,.2f}/sh)",
        f"• <b>Reward : Risk:</b> <b>{plan['reward_risk']:.2f} : 1</b>  |  <b>Flat By:</b> {_esc(plan['flat_by'])}",
        "\n<i>Saved to your active Day-Trader Plan. A stop is a plan, not a guarantee.</i>",
    ]
    safe = sym[:24]
    buttons = [
        [
            InlineKeyboardButton("🎬 Green/Red Candles GIF", callback_data=f"anim:plan:{safe}"),
            InlineKeyboardButton("⏳ Run Time Machine (10K)", callback_data=f"run:tm:{safe}"),
        ],
        [
            InlineKeyboardButton("⚖️ Size & Risk Check", callback_data=f"run:risk:{safe}"),
            InlineKeyboardButton("🔔 Set Stop & Target Alerts", callback_data=f"run:alertplan:{safe}"),
        ],
        [
            InlineKeyboardButton("📰 Ticker News", callback_data=f"run:daynews:{safe}"),
        ],
    ]
    return "\n".join(lines), _back_to_menu_keyboard(buttons)


async def _execute_tradeplan(target_msg: Message, args: list[str], user_id: Optional[int] = None) -> None:
    if not args:
        await target_msg.reply_text(
            _tradeplan_usage_text(),
            parse_mode=ParseMode.HTML,
            reply_markup=_tradeplan_help_markup(),
        )
        return
    raw_sym = args[0]
    stop_rule = args[1] if len(args) >= 2 else "or-mid"
    target_spec = args[2] if len(args) >= 3 else "2R"
    status_msg = await target_msg.reply_text(
        f"📐 Building Entry &amp; Exit Plan for <b>{_esc(raw_sym.upper())}</b>...",
        parse_mode=ParseMode.HTML,
    )
    try:
        plan = await asyncio.to_thread(
            analyze_entry_and_build_plan,
            raw_sym,
            stop_rule=stop_rule,
            target_spec=target_spec,
        )
        await asyncio.to_thread(
            save_trader_plan,
            telegram_user_id=user_id,
            symbol=plan["symbol"],
            market=plan["market"],
            session_date=plan["session_date"],
            setup_type=plan["setup_type"],
            entry_price=plan["entry_price"],
            stop_price=plan["stop_price"],
            stop_rule=plan["stop_rule"],
            target_price=plan["target_price"],
            target_r=plan["target_r"],
            risk_per_share=plan["risk_per_share"],
            reward_risk=plan["reward_risk"],
            or_high=plan["or_high"],
            or_low=plan["or_low"],
            flat_by=plan["flat_by"],
        )
        text, markup = _format_tradeplan_message(plan)
        await status_msg.edit_text(text, parse_mode=ParseMode.HTML, reply_markup=markup)
        try:
            if plan.get("session_bars") and callable(getattr(target_msg, "reply_animation", None)):
                dt_gif = await asyncio.to_thread(generate_daytrade_plan_animation_gif, plan)
                c = _esc(plan["currency"])
                await _send_animation_safe(
                    target_msg,
                    dt_gif,
                    f"🎬 <b>Day-Trade Candles (Green/Red) — {_esc(plan['symbol'])}</b>\n"
                    f"Entry {c} {plan['entry_price']:,.2f} | 🛑 Stop {c} {plan['stop_price']:,.2f} | 🎯 Target {c} {plan['target_price']:,.2f}",
                )
        except Exception as anim_exc:
            logger.debug("Tradeplan animation skipped for %s: %s", plan.get("symbol"), anim_exc)
    except Exception as exc:
        logger.exception("/tradeplan failed for %s", raw_sym)
        await status_msg.edit_text(
            f"❌ Could not build trade plan for <b>{_esc(raw_sym.upper())}</b>: {_esc(exc)}\n\n"
            "Example: <code>/tradeplan RELIANCE</code> or <code>/tradeplan TSLA pct:1.5 2R</code>",
            parse_mode=ParseMode.HTML,
            reply_markup=_tradeplan_help_markup(),
        )


async def _execute_timemachine(target_msg: Message, args: list[str], user_id: Optional[int] = None) -> None:
    sym_arg = args[0] if args else None
    status_msg = await target_msg.reply_text(
        f"⏳ Running <b>Time Machine</b> (10,000 intraday replays + 60D history)...",
        parse_mode=ParseMode.HTML,
    )
    try:
        resolved = resolve_ticker(sym_arg) if sym_arg else None
        saved_plan = await asyncio.to_thread(get_latest_trader_plan, user_id, resolved)
        if saved_plan is None:
            if not sym_arg:
                await status_msg.edit_text(
                    "No saved active trade plan found yet.\n\n"
                    "Try <code>/timemachine RELIANCE</code> or <code>/tradeplan TSLA</code> first.",
                    parse_mode=ParseMode.HTML,
                    reply_markup=_timemachine_help_markup(),
                )
                return
            plan_dict = await asyncio.to_thread(analyze_entry_and_build_plan, sym_arg)
            saved_plan = await asyncio.to_thread(
                save_trader_plan,
                telegram_user_id=user_id,
                symbol=plan_dict["symbol"],
                market=plan_dict["market"],
                session_date=plan_dict["session_date"],
                setup_type=plan_dict["setup_type"],
                entry_price=plan_dict["entry_price"],
                stop_price=plan_dict["stop_price"],
                stop_rule=plan_dict["stop_rule"],
                target_price=plan_dict["target_price"],
                target_r=plan_dict["target_r"],
                risk_per_share=plan_dict["risk_per_share"],
                reward_risk=plan_dict["reward_risk"],
                or_high=plan_dict["or_high"],
                or_low=plan_dict["or_low"],
                flat_by=plan_dict["flat_by"],
            )

        tm = await asyncio.to_thread(
            run_time_machine,
            symbol=saved_plan.symbol,
            entry=saved_plan.entry_price,
            stop=saved_plan.stop_price,
            target=saved_plan.target_price,
            stop_rule=saved_plan.stop_rule,
            target_r=saved_plan.target_r,
            replays=10000,
        )
        await asyncio.to_thread(save_plan_timemachine, saved_plan.id, {
            "target_first_pct": tm["target_first_pct"],
            "stop_first_pct": tm["stop_first_pct"],
            "neither_pct": tm["neither_pct"],
            "avg_r": tm["avg_r"],
            "verdict": tm["verdict"],
        })

        chart_buf = await asyncio.to_thread(generate_timemachine_fan_chart, tm)
        c = tm["currency"]
        caption = (
            f"<b>⏳ Time Machine — {_esc(tm['symbol'])}</b>\n"
            f"Entry {c} {tm['entry']:,.2f} | Stop {c} {tm['stop']:,.2f} | Target {c} {tm['target']:,.2f} ({tm['target_r']:g}R)\n\n"
            f"<b>10,000 Replays ({tm['sessions_used']} full sessions):</b>\n"
            f"• 🎯 Target First: <b>{tm['target_first_pct']:.1f}%</b>  |  🛑 Stop First: <b>{tm['stop_first_pct']:.1f}%</b>\n"
            f"• ⏳ Open at Close: {tm['neither_pct']:.1f}%  |  Green at Close: {tm['green_pct']:.1f}%\n"
            f"• Avg R: <b>{tm['avg_r']:+.2f}R</b>  |  Close 5–95%: {c} {tm['close_p5']:,.2f} – {c} {tm['close_p95']:,.2f}\n\n"
            f"<b>60D Real History ({tm['hist_fired']}/{tm['hist_sessions']} ORB triggers):</b>\n"
            f"• Targets: {tm['hist_target']}  |  Stops: {tm['hist_stop']}  |  Neither: {tm['hist_neither']}  |  Avg: {tm['hist_avg_r']:+.2f}R\n\n"
            f"<b>Verdict:</b> {_esc(tm['verdict'])} (Break-even at {tm['target_r']:g}R = {tm['breakeven_win_pct']:.1f}%)"
        )
        if tm.get("proxy_note"):
            caption += f"\n<i>{_esc(tm['proxy_note'])}</i>"
        if len(caption) > 1020:
            caption = caption[:1015] + "..."

        safe = tm["symbol"][:24]
        buttons = _back_to_menu_keyboard(
            [
                [
                    InlineKeyboardButton("⚖️ Size & Risk Check", callback_data=f"run:risk:{safe}"),
                    InlineKeyboardButton("🔔 Set Plan Alerts", callback_data=f"run:alertplan:{safe}"),
                ]
            ]
        )
        await target_msg.reply_photo(
            photo=chart_buf,
            caption=caption,
            parse_mode=ParseMode.HTML,
            reply_markup=buttons,
        )
        try:
            if callable(getattr(target_msg, "reply_animation", None)):
                tm_gif = await asyncio.to_thread(generate_timemachine_animation_gif, tm)
                await _send_animation_safe(
                    target_msg,
                    tm_gif,
                    f"🎬 <b>Time Machine Replay Race — {_esc(tm['symbol'])}</b>\n"
                    f"🟢 Target First: {tm['target_first_pct']:.1f}%  |  🔴 Stop First: {tm['stop_first_pct']:.1f}%",
                )
        except Exception as anim_exc:
            logger.debug("Time Machine animation skipped for %s: %s", safe, anim_exc)
        try:
            await status_msg.delete()
        except Exception:
            pass
    except Exception as exc:
        logger.exception("/timemachine failed")
        await status_msg.edit_text(
            f"❌ Time Machine error: {_esc(exc)}",
            parse_mode=ParseMode.HTML,
            reply_markup=_timemachine_help_markup(),
        )


async def _execute_risk_check(
    target_msg: Message,
    args: list[str],
    user_id: Optional[int] = None,
) -> None:
    try:
        sym_filter = resolve_ticker(args[0]) if (args and not args[0].replace(".", "").isdigit()) else None
        plan = await asyncio.to_thread(get_latest_trader_plan, user_id, sym_filter)
        if plan is None:
            if sym_filter:
                plan_dict = await asyncio.to_thread(analyze_entry_and_build_plan, sym_filter)
                plan = await asyncio.to_thread(
                    save_trader_plan,
                    telegram_user_id=user_id,
                    symbol=plan_dict["symbol"],
                    market=plan_dict["market"],
                    session_date=plan_dict["session_date"],
                    setup_type=plan_dict["setup_type"],
                    entry_price=plan_dict["entry_price"],
                    stop_price=plan_dict["stop_price"],
                    stop_rule=plan_dict["stop_rule"],
                    target_price=plan_dict["target_price"],
                    target_r=plan_dict["target_r"],
                    risk_per_share=plan_dict["risk_per_share"],
                    reward_risk=plan_dict["reward_risk"],
                    or_high=plan_dict["or_high"],
                    or_low=plan_dict["or_low"],
                    flat_by=plan_dict["flat_by"],
                )
            else:
                await target_msg.reply_text(
                    "No active trade plan found. Run <code>/tradeplan RELIANCE</code> or <code>/risk RELIANCE</code> first.",
                    parse_mode=ParseMode.HTML,
                    reply_markup=_tradeplan_help_markup(),
                )
                return

        cfg = await asyncio.to_thread(get_or_create_trader_config, user_id)
        today_str = datetime.now(market_spec(plan.market).tz).date().isoformat()
        today_orders = await asyncio.to_thread(get_paper_orders, user_id, today_str)
        fresh_cmp, _, _ = await asyncio.to_thread(fetch_live_price, plan.symbol)
        res = await asyncio.to_thread(
            size_and_check_risk,
            plan=plan,
            cfg=cfg,
            today_orders=today_orders,
            fresh_price=fresh_cmp,
            enforce_market_window=False,
        )

        c = res["currency"]
        v_icon = "✅" if res["verdict"] == "PASS" else "⛔"
        lines = [
            f"<b>⚖️ Position Size &amp; Risk Check — {_esc(res['symbol'])}</b>",
            f"{v_icon} <b>Verdict: {_esc(res['verdict'])}</b>\n",
            f"• <b>Suggested Size:</b> <b>{res['qty']} shares</b> (Order Value: {c} {res['order_value']:,.2f})",
            f"• <b>Entry Basis:</b> {c} {res['entry_price']:,.2f}  |  Stop: {c} {res['stop_loss']:,.2f}  |  Target: {c} {res['take_profit']:,.2f}",
            f"• <b>Max Loss at Stop:</b> {c} {res['max_loss_at_stop']:,.2f} (Limit: {c} {res['max_loss_limit']:,.2f})",
            f"• <b>Potential Profit:</b> +{c} {res['potential_profit']:,.2f} ({res['reward_risk']:.2f}:1 R:R)",
            f"• <b>Capped By:</b> <code>{_esc(res['limiting_factor'])}</code>  |  Today's Trades: {res['trades_today']}/{res['max_trades_per_day']}",
            f"• <b>Daily Risk Used:</b> {c} {res['daily_loss_used']:,.2f} / {c} {res['daily_loss_limit']:,.2f}",
        ]
        if res["blocks"]:
            lines.append("\n<b>⛔ Blocked Reasons:</b>")
            for b in res["blocks"]:
                lines.append(f"• {_esc(b)}")
        if res["warnings"]:
            lines.append("\n<b>⚠️ Notes:</b>")
            for w in res["warnings"]:
                lines.append(f"• {_esc(w)}")
        lines.append("\n<i>Customize rules: <code>/rules IN 100000 1500</code> or <code>/rules US 5000 50</code></i>")

        buttons: list[list[InlineKeyboardButton]] = []
        safe = res["symbol"][:24]
        if res["verdict"] == "PASS":
            buttons.append([InlineKeyboardButton(f"📝 Log Paper Bracket ({res['qty']} sh)", callback_data=f"run:paperbuy:{safe}")])
        buttons.append([InlineKeyboardButton("🔔 Set Plan Stop/Target Alerts", callback_data=f"run:alertplan:{safe}")])
        await target_msg.reply_text("\n".join(lines), parse_mode=ParseMode.HTML, reply_markup=_back_to_menu_keyboard(buttons))
    except Exception as exc:
        logger.exception("/risk failed")
        await target_msg.reply_text(
            f"❌ Risk check error: {_esc(exc)}",
            parse_mode=ParseMode.HTML,
            reply_markup=_daytrade_hub_keyboard(),
        )


async def _execute_paper_buy(target_msg: Message, symbol: str, user_id: Optional[int] = None) -> None:
    try:
        plan = await asyncio.to_thread(get_latest_trader_plan, user_id, symbol)
        if plan is None:
            await target_msg.reply_text("❌ No active trade plan for that symbol.", reply_markup=_daytrade_hub_keyboard())
            return
        cfg = await asyncio.to_thread(get_or_create_trader_config, user_id)
        today_str = datetime.now(market_spec(plan.market).tz).date().isoformat()
        today_orders = await asyncio.to_thread(get_paper_orders, user_id, today_str)
        fresh_cmp, _, _ = await asyncio.to_thread(fetch_live_price, plan.symbol)
        res = await asyncio.to_thread(
            size_and_check_risk,
            plan=plan,
            cfg=cfg,
            today_orders=today_orders,
            fresh_price=fresh_cmp,
            enforce_market_window=False,
        )
        if res["verdict"] != "PASS":
            await target_msg.reply_text(
                f"⛔ Order blocked by Risk Manager: {_esc('; '.join(res['blocks']))}",
                parse_mode=ParseMode.HTML,
                reply_markup=_daytrade_hub_keyboard(),
            )
            return

        order = await asyncio.to_thread(
            add_paper_order,
            telegram_user_id=user_id,
            symbol=res["symbol"],
            market=res["market"],
            qty=res["qty"],
            entry_price=res["entry_price"],
            stop_loss=res["stop_loss"],
            take_profit=res["take_profit"],
            max_loss_amount=res["max_loss_at_stop"],
            reward_risk=res["reward_risk"],
            trade_date=today_str,
            notes="Paper bracket via Arth-AI Day-Trader",
        )
        c = res["currency"]
        await target_msg.reply_text(
            f"✅ <b>Paper Bracket Order Logged (#{order.id})</b>\n\n"
            f"• <b>BUY {order.qty} {_esc(order.symbol)}</b> @ {c} {order.entry_price:,.2f}\n"
            f"• <b>Stop-Loss:</b> {c} {order.stop_loss:,.2f} (Max Loss: {c} {order.max_loss_amount:,.2f})\n"
            f"• <b>Take-Profit:</b> {c} {order.take_profit:,.2f} ({order.reward_risk:.2f}:1 R:R)\n"
            f"• <i>Paper ledger updated — no live brokerage order sent.</i>",
            parse_mode=ParseMode.HTML,
            reply_markup=_back_to_menu_keyboard(
                [
                    [
                        InlineKeyboardButton("🔔 Alert Stop & Target", callback_data=f"run:alertplan:{order.symbol[:24]}"),
                        InlineKeyboardButton("📝 Paper Ledger", callback_data="cmd:paper"),
                    ]
                ]
            ),
        )
    except Exception as exc:
        logger.exception("Paper buy failed")
        await target_msg.reply_text(f"❌ Could not log paper order: {_esc(exc)}", parse_mode=ParseMode.HTML)


async def _execute_paper_ledger(target_msg: Message, user_id: Optional[int] = None) -> None:
    orders = await asyncio.to_thread(get_paper_orders, user_id, None, 10)
    if not orders:
        await target_msg.reply_text(
            "📭 No paper day-trade orders logged yet.\n\nRun <code>/tradeplan RELIANCE</code> → <code>/risk</code> to log your first paper bracket.",
            parse_mode=ParseMode.HTML,
            reply_markup=_daytrade_hub_keyboard(),
        )
        return
    lines = ["<b>📝 Paper Bracket Order Ledger (Latest 10)</b>\n"]
    for o in orders:
        c = currency_symbol_for_ticker(o.symbol)
        lines.append(
            f"• <b>#{o.id} BUY {o.qty} {_esc(o.symbol)}</b> ({_esc(o.trade_date)})\n"
            f"   Entry {c} {o.entry_price:,.2f} | SL {c} {o.stop_loss:,.2f} | TP {c} {o.take_profit:,.2f} (Max Risk {c} {o.max_loss_amount:,.2f})"
        )
    await target_msg.reply_text("\n".join(lines), parse_mode=ParseMode.HTML, reply_markup=_daytrade_hub_keyboard())


async def _execute_alert_from_plan(target_msg: Message, raw_sym: str, user_id: Optional[int] = None) -> None:
    sym = resolve_ticker(raw_sym) if raw_sym else None
    plan = await asyncio.to_thread(get_latest_trader_plan, user_id, sym)
    if plan is None:
        await target_msg.reply_text(
            "No active trade plan found to create alerts from. Run <code>/tradeplan RELIANCE</code> first.",
            parse_mode=ParseMode.HTML,
            reply_markup=_alert_help_markup(),
        )
        return
    await asyncio.to_thread(
        add_price_alert,
        telegram_user_id=user_id,
        symbol=plan.symbol,
        rule_type="stop",
        target_value=plan.stop_price,
        label=f"Plan Stop ({plan.stop_rule})",
    )
    await asyncio.to_thread(
        add_price_alert,
        telegram_user_id=user_id,
        symbol=plan.symbol,
        rule_type="target",
        target_value=plan.target_price,
        label=f"Plan Target ({plan.target_r:g}R)",
    )
    c = currency_symbol_for_ticker(plan.symbol)
    await target_msg.reply_text(
        f"🔔 <b>Plan Alerts Armed for {_esc(plan.symbol)}</b>\n\n"
        f"• 🛑 Stop Alert: ≤ {c} {plan.stop_price:,.2f}\n"
        f"• 🎯 Target Alert: ≥ {c} {plan.target_price:,.2f}\n\n"
        "<i>You'll receive a Telegram push here as soon as either hits during market hours.</i>",
        parse_mode=ParseMode.HTML,
        reply_markup=_alert_help_markup(),
    )


async def _execute_alert_command(target_msg: Message, args: list[str], user_id: Optional[int] = None) -> None:
    if not args:
        await target_msg.reply_text(_alert_usage_text(), parse_mode=ParseMode.HTML, reply_markup=_alert_help_markup())
        return
    head = args[0].strip().lower()
    if head == "list":
        alerts = await asyncio.to_thread(get_active_price_alerts, user_id)
        if not alerts:
            await target_msg.reply_text("🔕 No active price alerts set.", reply_markup=_alert_help_markup())
            return
        lines = [f"<b>🔔 Active Price Alerts ({len(alerts)})</b>\n"]
        for a in alerts[:20]:
            c = currency_symbol_for_ticker(a.symbol)
            if a.rule_type == "pct_move":
                cond = f"±{a.target_value:.1f}% move"
            elif a.rule_type in {"stop", "below"}:
                cond = f"≤ {c} {a.target_value:,.2f} (stop)"
            else:
                cond = f"≥ {c} {a.target_value:,.2f} (target)"
            lbl = f" — <i>{_esc(a.label)}</i>" if a.label else ""
            lines.append(f"• <b>{_esc(a.symbol)}</b>: {cond}{lbl}")
        await target_msg.reply_text("\n".join(lines), parse_mode=ParseMode.HTML, reply_markup=_alert_help_markup())
        return

    if head == "clear":
        sym_target = resolve_ticker(args[1]) if len(args) > 1 else None
        cleared = await asyncio.to_thread(clear_user_price_alerts, user_id, sym_target)
        await target_msg.reply_text(f"🧹 Cleared {cleared} active alert(s).", reply_markup=_alert_help_markup())
        return

    if head == "plan":
        await _execute_alert_from_plan(target_msg, args[1] if len(args) > 1 else "", user_id=user_id)
        return

    # /alert <SYMBOL> [stop|target|above|below|pct:X] <VALUE>
    sym = resolve_ticker(args[0])
    if len(args) < 2:
        await target_msg.reply_text(
            "Provide a target price or percentage, e.g. <code>/alert RELIANCE 1250</code> or <code>/alert TSLA pct:3</code>",
            parse_mode=ParseMode.HTML,
            reply_markup=_alert_help_markup(),
        )
        return

    c = currency_symbol_for_ticker(sym)
    cmp_val, prev_val, _ = await asyncio.to_thread(fetch_live_price, sym)
    second = args[1].strip().lower()
    if second.startswith("pct:"):
        pct = abs(float(second.split(":", 1)[1]))
        await asyncio.to_thread(
            add_price_alert,
            telegram_user_id=user_id,
            symbol=sym,
            rule_type="pct_move",
            target_value=pct,
            reference_price=prev_val or cmp_val,
            label=f"±{pct:.1f}% move",
        )
        await target_msg.reply_text(
            f"🔔 Armed ±{pct:.1f}% move alert on <b>{_esc(sym)}</b>.",
            parse_mode=ParseMode.HTML,
            reply_markup=_alert_help_markup(),
        )
        return

    if second in {"stop", "below", "target", "above"}:
        if len(args) < 3:
            raise ValueError("Missing price value.")
        rule_type = second
        price_val = float(args[2])
    else:
        price_val = float(args[1])
        if cmp_val is not None and price_val < cmp_val:
            rule_type = "stop"
        else:
            rule_type = "target"

    await asyncio.to_thread(
        add_price_alert,
        telegram_user_id=user_id,
        symbol=sym,
        rule_type=rule_type,
        target_value=price_val,
        reference_price=cmp_val,
    )
    cmp_str = f" (Current CMP: {c} {cmp_val:,.2f})" if cmp_val else ""
    dir_str = "≤ Stop/Below" if rule_type in {"stop", "below"} else "≥ Target/Above"
    await target_msg.reply_text(
        f"🔔 Armed <b>{_esc(sym)}</b> {dir_str} <b>{c} {price_val:,.2f}</b>{cmp_str}.",
        parse_mode=ParseMode.HTML,
        reply_markup=_alert_help_markup(),
    )


async def _execute_daynews(target_msg: Message, raw_symbol: str) -> None:
    status_msg = await target_msg.reply_text(
        f"📰 Fetching headlines for <b>{_esc(raw_symbol.upper())}</b>...",
        parse_mode=ParseMode.HTML,
    )
    try:
        data = await asyncio.to_thread(fetch_symbol_news_headlines, raw_symbol, 5)
        c = data["currency"]
        p_str = f"{c} {data['price']:,.2f} ({data['chg_pct']:+.2f}%)" if data.get("price") else "N/A"
        lines = [f"<b>📰 News — {_esc(data['symbol'])}</b> ({p_str})\n"]
        if data["headlines"]:
            for h in data["headlines"]:
                lines.append(f"• <b>{_esc(h['title'])}</b>\n   <i>{_esc(h['published'])}</i>")
        else:
            lines.append("⚪ No recent headlines returned from feed.")
        await status_msg.edit_text("\n".join(lines), parse_mode=ParseMode.HTML, reply_markup=_daytrade_hub_keyboard(data["symbol"]))
    except Exception as exc:
        await status_msg.edit_text(f"❌ News lookup failed: {_esc(exc)}", parse_mode=ParseMode.HTML)


async def _execute_earnings(target_msg: Message, raw_ticker: str) -> None:
    status_msg = await target_msg.reply_text(
        f"🏛️ Querying SEC EDGAR financials for <b>{_esc(raw_ticker.upper())}</b>...",
        parse_mode=ParseMode.HTML,
    )
    try:
        res = await asyncio.to_thread(fetch_sec_earnings_summary, raw_ticker)
        lines = [f"<b>🏛️ SEC EDGAR Earnings — {_esc(res['company_name'])} ({_esc(res['symbol'])})</b>\n"]
        for q in res["quarters"]:
            rev = f"${q['revenue_m']:,.1f}M" if q["revenue_m"] is not None else "N/A"
            net = f"${q['net_income_m']:,.1f}M" if q["net_income_m"] is not None else "N/A"
            mar = f" ({q['net_margin_pct']:.1f}% margin)" if q["net_margin_pct"] is not None else ""
            eps = f" | EPS ${q['eps_diluted']:.2f}" if q["eps_diluted"] is not None else ""
            lines.append(f"• <b>{_esc(q['period'])}:</b> Rev {rev} | Net {net}{mar}{eps}")
        await status_msg.edit_text("\n".join(lines), parse_mode=ParseMode.HTML, reply_markup=_daytrade_hub_keyboard(res["symbol"]))
    except Exception as exc:
        await status_msg.edit_text(f"❌ Earnings lookup failed: {_esc(exc)}", parse_mode=ParseMode.HTML)


async def _execute_pelosi(target_msg: Message, member: str = "Pelosi") -> None:
    status_msg = await target_msg.reply_text(
        f"🏛️ Checking House Clerk STOCK Act PTR filings for <b>{_esc(member)}</b>...",
        parse_mode=ParseMode.HTML,
    )
    try:
        rows = await asyncio.to_thread(fetch_congress_ptr_filings, member, 8)
        if not rows:
            await status_msg.edit_text(f"No recent PTR filings matched '{_esc(member)}'.", reply_markup=_daytrade_hub_keyboard())
            return
        lines = [f"<b>🏛️ Congress STOCK Act PTR Filings ({_esc(member.title())})</b>\n"]
        for r in rows:
            lines.append(
                f"• <b>{_esc(r['name'])}</b> ({_esc(r['district'])}) — Filed <b>{_esc(r['filing_date'])}</b>\n"
                f"   <a href=\"{_esc(r['pdf_url'])}\">📄 PTR Doc #{_esc(r['doc_id'])}</a>"
            )
        await status_msg.edit_text("\n".join(lines), parse_mode=ParseMode.HTML, disable_web_page_preview=True, reply_markup=_daytrade_hub_keyboard())
    except Exception as exc:
        await status_msg.edit_text(f"❌ Pelosi tracker error: {_esc(exc)}", parse_mode=ParseMode.HTML)


@authorized_only
async def daytrade_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    _set_awaiting(context, None)
    await _execute_daytrade_hub(update.effective_message, user_id=getattr(update.effective_user, "id", None))


@authorized_only
async def scan_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    _set_awaiting(context, None)
    await _execute_scan(update.effective_message, list(context.args or []))


@authorized_only
async def tradeplan_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    args = list(context.args or [])
    if not args:
        _set_awaiting(context, "tradeplan")
        await update.effective_message.reply_text(_tradeplan_usage_text(), parse_mode=ParseMode.HTML, reply_markup=_tradeplan_help_markup())
        return
    _set_awaiting(context, None)
    await _execute_tradeplan(update.effective_message, args, user_id=getattr(update.effective_user, "id", None))


@authorized_only
async def timemachine_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    _set_awaiting(context, None)
    await _execute_timemachine(update.effective_message, list(context.args or []), user_id=getattr(update.effective_user, "id", None))


@authorized_only
async def risk_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    _set_awaiting(context, None)
    await _execute_risk_check(update.effective_message, list(context.args or []), user_id=getattr(update.effective_user, "id", None))


@authorized_only
async def rules_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Configure day-trading budget and max risk per trade: /rules IN 100000 1500 or /rules US 5000 50."""
    _set_awaiting(context, None)
    uid = getattr(update.effective_user, "id", None)
    args = list(context.args or [])
    if len(args) < 3:
        cfg = await asyncio.to_thread(get_or_create_trader_config, uid)
        await update.effective_message.reply_text(
            "<b>⚙️ Day-Trader Budget &amp; Risk Rules</b>\n\n"
            f"• India: Budget ₹{cfg.budget_inr:,.0f} | Max Loss/Trade ₹{cfg.max_loss_inr:,.0f}\n"
            f"• US: Budget ${cfg.budget_usd:,.0f} | Max Loss/Trade ${cfg.max_loss_usd:,.0f}\n"
            f"• Cash Buffer: {cfg.cash_buffer_pct:.0f}% | Max Position: {cfg.max_position_pct:.0f}% | Min R:R: {cfg.min_reward_risk:.1f}\n\n"
            "<b>Update like this:</b>\n"
            "• <code>/rules IN 100000 1500</code>\n"
            "• <code>/rules US 5000 50</code>",
            parse_mode=ParseMode.HTML,
            reply_markup=_daytrade_hub_keyboard(),
        )
        return
    mkt = args[0].strip().upper()
    budget_val = float(args[1])
    max_loss_val = float(args[2])
    if mkt in {"IN", "INR", "INDIA"}:
        await asyncio.to_thread(update_trader_config, uid, budget_inr=budget_val, max_loss_inr=max_loss_val)
        label = f"India: Budget ₹{budget_val:,.0f}, Max Loss ₹{max_loss_val:,.0f}"
    else:
        await asyncio.to_thread(update_trader_config, uid, budget_usd=budget_val, max_loss_usd=max_loss_val)
        label = f"US: Budget ${budget_val:,.0f}, Max Loss ${max_loss_val:,.0f}"
    await update.effective_message.reply_text(f"✅ Updated {_esc(label)}", parse_mode=ParseMode.HTML, reply_markup=_daytrade_hub_keyboard())


@authorized_only
async def alert_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    args = list(context.args or [])
    if not args:
        _set_awaiting(context, "alert")
        await update.effective_message.reply_text(_alert_usage_text(), parse_mode=ParseMode.HTML, reply_markup=_alert_help_markup())
        return
    _set_awaiting(context, None)
    try:
        await _execute_alert_command(update.effective_message, args, user_id=getattr(update.effective_user, "id", None))
    except Exception as exc:
        await update.effective_message.reply_text(f"⚠️ Invalid alert input: {_esc(exc)}", parse_mode=ParseMode.HTML, reply_markup=_alert_help_markup())


@authorized_only
async def paper_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    _set_awaiting(context, None)
    await _execute_paper_ledger(update.effective_message, user_id=getattr(update.effective_user, "id", None))


@authorized_only
async def daynews_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    args = list(context.args or [])
    if not args:
        _set_awaiting(context, "daynews")
        await update.effective_message.reply_text("Reply with a ticker symbol for news, e.g. <code>RELIANCE</code> or <code>TSLA</code>.", parse_mode=ParseMode.HTML)
        return
    _set_awaiting(context, None)
    await _execute_daynews(update.effective_message, args[0])


@authorized_only
async def earnings_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    args = list(context.args or [])
    if not args:
        _set_awaiting(context, "earnings")
        await update.effective_message.reply_text("Reply with a US ticker symbol, e.g. <code>TSLA</code> or <code>NVDA</code>.", parse_mode=ParseMode.HTML)
        return
    _set_awaiting(context, None)
    await _execute_earnings(update.effective_message, args[0])


@authorized_only
async def pelosi_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    _set_awaiting(context, None)
    await _execute_pelosi(update.effective_message, " ".join(context.args or []) or "Pelosi")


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
    elif awaiting == "tradeplan":
        await _execute_tradeplan(update.effective_message, parts, user_id=user_id)
    elif awaiting == "scan":
        await _execute_scan(update.effective_message, parts)
    elif awaiting == "timemachine":
        await _execute_timemachine(update.effective_message, parts, user_id=user_id)
    elif awaiting == "alert":
        try:
            await _execute_alert_command(update.effective_message, parts, user_id=user_id)
        except Exception as exc:
            await update.effective_message.reply_text(f"⚠️ Invalid alert input: {_esc(exc)}", parse_mode=ParseMode.HTML, reply_markup=_alert_help_markup())
    elif awaiting == "daynews":
        await _execute_daynews(update.effective_message, parts[0])
    elif awaiting == "earnings":
        await _execute_earnings(update.effective_message, parts[0])


@authorized_only
async def briefing_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /briefing and /morning: generate and send today's 9:00 AM market & portfolio briefing on demand."""
    _set_awaiting(context, None)
    user_id = getattr(update.effective_user, "id", None)
    status_msg = await update.effective_message.reply_text("☀️ Compiling today's market &amp; portfolio briefing...", parse_mode=ParseMode.HTML)
    try:
        from app.main import build_morning_briefing_text

        text = await asyncio.to_thread(build_morning_briefing_text, user_id)
        await status_msg.edit_text(text, parse_mode=ParseMode.HTML, reply_markup=_back_to_menu_keyboard())
    except Exception as exc:
        logger.exception("/briefing failed")
        await status_msg.edit_text(f"❌ Briefing unavailable right now: {_esc(exc)}", parse_mode=ParseMode.HTML)


def register_handlers(application: Application) -> None:
    """Attach all CommandHandlers, inline button CallbackQueryHandler, and guided text handler."""
    application.add_handler(CommandHandler("start", start_command))
    application.add_handler(CommandHandler("help", start_command))
    application.add_handler(CommandHandler("tutorial", tutorial_command))
    application.add_handler(CommandHandler("learn", tutorial_command))
    application.add_handler(CommandHandler("mode", mode_command))
    application.add_handler(CommandHandler("pro", pro_mode_command))
    application.add_handler(CommandHandler("beginner", beginner_mode_command))
    application.add_handler(CommandHandler("briefing", briefing_command))
    application.add_handler(CommandHandler("morning", briefing_command))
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
    application.add_handler(CommandHandler("daytrade", daytrade_command))
    application.add_handler(CommandHandler("scan", scan_command))
    application.add_handler(CommandHandler("tradeplan", tradeplan_command))
    application.add_handler(CommandHandler("entry", tradeplan_command))
    application.add_handler(CommandHandler("exit", tradeplan_command))
    application.add_handler(CommandHandler("timemachine", timemachine_command))
    application.add_handler(CommandHandler("size", risk_command))
    application.add_handler(CommandHandler("risk", risk_command))
    application.add_handler(CommandHandler("rules", rules_command))
    application.add_handler(CommandHandler("alert", alert_command))
    application.add_handler(CommandHandler("alerts", alert_command))
    application.add_handler(CommandHandler("paper", paper_command))
    application.add_handler(CommandHandler("daynews", daynews_command))
    application.add_handler(CommandHandler("earnings", earnings_command))
    application.add_handler(CommandHandler("pelosi", pelosi_command))
    application.add_handler(CommandHandler("allow", allow_command))
    application.add_handler(CommandHandler("revoke", revoke_command))
    application.add_handler(CommandHandler("users", users_command))
    application.add_handler(CallbackQueryHandler(button_callback_handler))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, guided_text_handler))

