"""Telegram Bot CommandHandlers with strict single-user authorization middleware."""

from __future__ import annotations

import asyncio
import html
import logging
from datetime import date, datetime
from functools import wraps
from typing import Any, Callable, Coroutine
from zoneinfo import ZoneInfo

from telegram import Update
from telegram.constants import ParseMode
from telegram.ext import Application, CommandHandler, ContextTypes

from app import config
from app.database import add_holding, check_db_health, get_active_holdings
from app.services.charts import (
    generate_allocation_donut_chart,
    generate_price_forecast_chart,
)
from app.services.ipo_service import fetch_active_ipos
from app.services.market_data import (
    calculate_rd_maturity,
    currency_symbol_for_ticker,
    fetch_gold_silver_rates,
    fetch_live_price,
    fetch_psu_fd_rates,
    resolve_ticker,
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


def authorized_only(
    func: Callable[[Update, ContextTypes.DEFAULT_TYPE], Coroutine[Any, Any, Any]],
) -> Callable[[Update, ContextTypes.DEFAULT_TYPE], Coroutine[Any, Any, Any]]:
    """Decorator enforcing single-user Telegram access via ALLOWED_TELEGRAM_USER_ID."""

    @wraps(func)
    async def wrapper(update: Update, context: ContextTypes.DEFAULT_TYPE, *args: Any, **kwargs: Any) -> Any:
        user = update.effective_user
        allowed_id = config.settings.ALLOWED_TELEGRAM_USER_ID
        if allowed_id is None or user is None or user.id != allowed_id:
            logger.warning("Unauthorized Telegram request blocked (user_id=%s)", getattr(user, "id", None))
            if update.effective_message:
                await update.effective_message.reply_text(
                    "⛔ Unauthorized access. This Arth-AI instance is locked to its configured owner."
                )
            return None
        return await func(update, context, *args, **kwargs)

    return wrapper


@authorized_only
async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /start and /help: display command menu and verify 24/7 DB connection."""
    db_ok, backend, db_err = await asyncio.to_thread(check_db_health)
    holdings = await asyncio.to_thread(get_active_holdings) if db_ok else []
    db_status = f"🟢 Connected ({_esc(backend)})" if db_ok else f"🔴 Disconnected ({_esc(db_err or 'error')})"

    msg = (
        "<b>Arth-AI — 24/7 Personal Wealth, Stock &amp; Tax Bot</b>\n\n"
        f"<b>Database:</b> {db_status}\n"
        f"<b>Tracked Holdings:</b> {len(holdings)} active\n"
        f"<b>Daily Briefing:</b> Mon–Fri @ 09:00 AM IST\n\n"
        "<b>Available Commands:</b>\n"
        "• <code>/predict &lt;ticker&gt;</code> — Technicals, Ridge 15D forecast &amp; dark-mode chart\n"
        "• <code>/screen &lt;sector&gt;</code> — Top 3 stocks (ROE &gt;15%, D/E &lt;1, EPS+ )\n"
        "• <code>/trends</code> — 30D/90D momentum across global &amp; Indian ETFs\n"
        "• <code>/ipo</code> — Active NSE Mainboard IPOs &amp; QIB/OFS scoring\n"
        "• <code>/rates</code> — Live GOLDBEES/SILVERBEES, PSU FD &amp; RD returns\n"
        "• <code>/allocate &lt;amount&gt; &lt;risk&gt;</code> — Portfolio split + Donut chart\n"
        "• <code>/buy &lt;sym&gt; &lt;qty&gt; &lt;price&gt; [YYYY-MM-DD]</code> — Log holding to DB\n"
        "• <code>/portfolio</code> — Live CMP, unrealized P&amp;L &amp; holding days\n"
        "• <code>/tax &lt;sym&gt;</code> or <code>/tax &lt;buy&gt; &lt;sell&gt; &lt;qty&gt; &lt;days&gt; [equity|gold|fd]</code>"
    )
    await update.effective_message.reply_text(msg, parse_mode=ParseMode.HTML)


@authorized_only
async def predict_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /predict <ticker>: send technical/ML analysis and dark-mode price+forecast PNG."""
    if not context.args:
        await update.effective_message.reply_text(
            "Usage: <code>/predict TCS.NS</code> or <code>/predict NVDA</code>",
            parse_mode=ParseMode.HTML,
        )
        return

    raw_ticker = context.args[0].strip()
    status_msg = await update.effective_message.reply_text(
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

        await update.effective_message.reply_photo(
            photo=chart_buf,
            caption=caption[:1020],
            parse_mode=ParseMode.HTML,
        )
        await status_msg.delete()
    except Exception as exc:
        logger.exception("/predict failed for %s", raw_ticker)
        await status_msg.edit_text(
            f"❌ Could not analyze <b>{_esc(raw_ticker.upper())}</b>: {_esc(exc)}",
            parse_mode=ParseMode.HTML,
        )


@authorized_only
async def screen_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /screen <sector>: filter sector stocks by ROE > 15%, D/E < 1.0, EPS growth > 0."""
    sectors_list = ", ".join(sorted(SECTOR_UNIVERSES.keys()))
    if not context.args:
        await update.effective_message.reply_text(
            f"Usage: <code>/screen IT</code> or <code>/screen US_TECH</code>\n"
            f"<b>Sectors:</b> {_esc(sectors_list)}",
            parse_mode=ParseMode.HTML,
        )
        return

    sector_input = "_".join(context.args)
    status_msg = await update.effective_message.reply_text(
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

        await status_msg.edit_text("\n".join(lines), parse_mode=ParseMode.HTML)
    except Exception as exc:
        logger.exception("/screen failed for %s", sector_input)
        await status_msg.edit_text(
            f"❌ Screening failed: {_esc(exc)}",
            parse_mode=ParseMode.HTML,
        )


@authorized_only
async def trends_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /trends: compare 30D/90D momentum across global and Indian sector ETFs."""
    status_msg = await update.effective_message.reply_text(
        "📈 Analyzing 30D &amp; 90D momentum across global &amp; Indian sectors...",
        parse_mode=ParseMode.HTML,
    )
    try:
        data = await asyncio.to_thread(analyze_macro_trends)
        ranked = data.get("ranked_sectors", [])
        if not ranked:
            await status_msg.edit_text("❌ Unable to fetch sector ETF momentum right now.")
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

        await status_msg.edit_text("\n".join(lines), parse_mode=ParseMode.HTML)
    except Exception as exc:
        logger.exception("/trends failed")
        await status_msg.edit_text(f"❌ Trends analysis failed: {_esc(exc)}", parse_mode=ParseMode.HTML)


@authorized_only
async def ipo_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /ipo: evaluate active NSE Mainboard IPOs on QIB, Fresh/OFS & P/E."""
    status_msg = await update.effective_message.reply_text("🏦 Checking NSE Mainboard IPO feeds...")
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

        await status_msg.edit_text("\n".join(lines), parse_mode=ParseMode.HTML)
    except Exception as exc:
        logger.exception("/ipo failed")
        await status_msg.edit_text(f"❌ IPO lookup failed: {_esc(exc)}", parse_mode=ParseMode.HTML)


@authorized_only
async def rates_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /rates: Gold/Silver ETFs, top PSU Bank FD rates, and quarterly-compounded RD returns."""
    status_msg = await update.effective_message.reply_text("🪙 Fetching Gold/Silver ETFs &amp; PSU FD rates...", parse_mode=ParseMode.HTML)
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

        await status_msg.edit_text("\n".join(lines), parse_mode=ParseMode.HTML)
    except Exception as exc:
        logger.exception("/rates failed")
        await status_msg.edit_text(f"❌ Rates lookup failed: {_esc(exc)}", parse_mode=ParseMode.HTML)


@authorized_only
async def allocate_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /allocate <amount> <risk>: split capital and attach dark-mode Donut PNG chart."""
    if len(context.args) < 2:
        await update.effective_message.reply_text(
            "Usage: <code>/allocate 100000 moderate</code>\nRisk options: <code>low</code>, <code>moderate</code>, <code>high</code>",
            parse_mode=ParseMode.HTML,
        )
        return

    raw_amount = context.args[0].replace(",", "").strip()
    raw_risk = context.args[1].strip().lower()

    try:
        amount = float(raw_amount)
        plan = build_allocation_plan(amount, raw_risk)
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

        await update.effective_message.reply_photo(
            photo=chart_buf,
            caption="\n".join(lines)[:1020],
            parse_mode=ParseMode.HTML,
        )
    except ValueError as exc:
        await update.effective_message.reply_text(f"⚠️ {_esc(exc)}", parse_mode=ParseMode.HTML)
    except Exception as exc:
        logger.exception("/allocate failed")
        await update.effective_message.reply_text(f"❌ Allocation error: {_esc(exc)}", parse_mode=ParseMode.HTML)


@authorized_only
async def buy_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /buy <symbol> <qty> <buy_price> [YYYY-MM-DD]: log purchase to portfolio_holdings."""
    if len(context.args) < 3:
        await update.effective_message.reply_text(
            "Usage: <code>/buy INFY.NS 20 1520 2024-06-10</code>\n"
            "(Date is optional and defaults to today IST.)",
            parse_mode=ParseMode.HTML,
        )
        return

    raw_symbol = context.args[0].strip()
    try:
        qty = float(context.args[1].replace(",", ""))
        buy_price = float(context.args[2].replace(",", ""))
        if qty <= 0 or buy_price <= 0:
            raise ValueError("Quantity and buy price must be greater than 0.")

        if len(context.args) >= 4:
            buy_date = date.fromisoformat(context.args[3].strip())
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
        )

        cur = _esc(currency_symbol_for_ticker(resolved_sym))
        invested = qty * buy_price
        await update.effective_message.reply_text(
            f"✅ <b>Trade Logged (#{holding.id})</b>\n"
            f"• <b>Symbol:</b> {_esc(holding.symbol)} ({_esc(holding.asset_type)})\n"
            f"• <b>Quantity:</b> {holding.quantity:g} @ {cur} {holding.buy_price:,.2f}\n"
            f"• <b>Invested:</b> {cur} {invested:,.2f}\n"
            f"• <b>Buy Date:</b> {holding.buy_date.isoformat()}",
            parse_mode=ParseMode.HTML,
        )
    except ValueError as exc:
        await update.effective_message.reply_text(f"⚠️ Invalid input: {_esc(exc)}", parse_mode=ParseMode.HTML)
    except Exception as exc:
        logger.exception("/buy failed")
        await update.effective_message.reply_text(f"❌ Could not save trade: {_esc(exc)}", parse_mode=ParseMode.HTML)


@authorized_only
async def portfolio_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /portfolio: display all active holdings with live CMP, unrealized P&L, and holding days."""
    try:
        holdings = await asyncio.to_thread(get_active_holdings)
        if not holdings:
            await update.effective_message.reply_text(
                "📭 Your portfolio is empty.\nLog your first trade with: <code>/buy INFY.NS 20 1520 2024-06-10</code>",
                parse_mode=ParseMode.HTML,
            )
            return

        status_msg = await update.effective_message.reply_text("💼 Fetching live market valuations...")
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

        await status_msg.edit_text("\n".join(lines), parse_mode=ParseMode.HTML)
    except Exception as exc:
        logger.exception("/portfolio failed")
        await update.effective_message.reply_text(f"❌ Portfolio lookup failed: {_esc(exc)}", parse_mode=ParseMode.HTML)


@authorized_only
async def tax_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /tax <symbol> OR /tax <buy_price> <sell_price> <qty> <days> [equity|gold|fd]."""
    args = context.args or []
    if len(args) == 1:
        raw_symbol = args[0].strip()
        try:
            resolved_sym = await asyncio.to_thread(resolve_ticker, raw_symbol)
            holdings = await asyncio.to_thread(get_active_holdings, raw_symbol)
            if not holdings and resolved_sym != raw_symbol.upper():
                holdings = await asyncio.to_thread(get_active_holdings, resolved_sym)
            if not holdings:
                await update.effective_message.reply_text(
                    f"No active holdings found for <b>{_esc(raw_symbol.upper())}</b>.\n"
                    f"Log one with <code>/buy {_esc(resolved_sym)} 10 1500</code> or use:\n"
                    f"<code>/tax 1500 2100 50 400 equity</code>",
                    parse_mode=ParseMode.HTML,
                )
                return

            cmp_val, _, _ = await asyncio.to_thread(fetch_live_price, holdings[0].symbol)
            if cmp_val is None:
                await update.effective_message.reply_text(
                    f"❌ Live CMP unavailable for {_esc(holdings[0].symbol)}. Pass prices explicitly via <code>/tax buy sell qty days equity</code>.",
                    parse_mode=ParseMode.HTML,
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

            await update.effective_message.reply_text("\n".join(lines), parse_mode=ParseMode.HTML)
            return
        except Exception as exc:
            logger.exception("/tax symbol mode failed")
            await update.effective_message.reply_text(f"❌ Tax calculation failed: {_esc(exc)}", parse_mode=ParseMode.HTML)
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

            await update.effective_message.reply_text("\n".join(lines), parse_mode=ParseMode.HTML)
            return
        except ValueError as exc:
            await update.effective_message.reply_text(f"⚠️ Invalid tax input: {_esc(exc)}", parse_mode=ParseMode.HTML)
            return

    await update.effective_message.reply_text(
        "Usage:\n"
        "• <code>/tax INFY.NS</code>\n"
        "• <code>/tax 1500 2100 50 400 equity</code>\n"
        "Asset types: <code>equity</code>, <code>gold</code>, <code>fd</code>",
        parse_mode=ParseMode.HTML,
    )


def register_handlers(application: Application) -> None:
    """Attach all CommandHandlers to the python-telegram-bot Application."""
    application.add_handler(CommandHandler("start", start_command))
    application.add_handler(CommandHandler("help", start_command))
    application.add_handler(CommandHandler("predict", predict_command))
    application.add_handler(CommandHandler("screen", screen_command))
    application.add_handler(CommandHandler("trends", trends_command))
    application.add_handler(CommandHandler("ipo", ipo_command))
    application.add_handler(CommandHandler("rates", rates_command))
    application.add_handler(CommandHandler("allocate", allocate_command))
    application.add_handler(CommandHandler("buy", buy_command))
    application.add_handler(CommandHandler("portfolio", portfolio_command))
    application.add_handler(CommandHandler("tax", tax_command))
