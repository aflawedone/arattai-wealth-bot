"""Dual-market (India NSE/BSE + US Nasdaq/NYSE) Day-Trader engine integrated from day-trader-skill.

Covers:
  - Chart Scanner (20D high breakout, bull flag, MA20 reclaim, RSI oversold, intraday ORB)
  - Entry Timer & Exit Planner (Opening Range breakout/level checks, Stop Loss, R:R Targets)
  - Time Machine (10,000-replay Monte Carlo intraday paths + 60-day historical rule backtest)
  - Budget Position Sizer & Pre-Trade Risk Guardrails
  - Paper-Trade Bracket Execution & Live Price Alerts
  - News + SEC 8-K/XBRL Earnings Analyst + Congress STOCK Act Tracker
"""

from __future__ import annotations

import io
import json
import logging
import math
import random
import re
import statistics
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal, ROUND_FLOOR, ROUND_HALF_UP
from typing import Any, Optional
from xml.etree import ElementTree as ET
from zoneinfo import ZoneInfo

import requests

from app import config
from app.database import (
    TraderConfig,
    TraderPaperOrder,
    TraderPlan,
    cached_fetch,
    get_active_price_alerts,
    get_or_create_trader_config,
    get_paper_orders,
    deactivate_price_alert,
)
from app.services.market_data import (
    REQUEST_HEADERS,
    _fetch_groww_monthly_daily_records,
    _yahoo_http_get,
    currency_symbol_for_ticker,
    fetch_live_price,
    fetch_stock_history,
    resolve_ticker,
)

logger = logging.getLogger(__name__)

# Curated liquid watchlists for fast Telegram scanning (keeps scans within 2-5 seconds)
INDIA_LIQUID_UNIVERSE: list[str] = [
    "RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS", "ICICIBANK.NS",
    "SBIN.NS", "LT.NS", "BHARTIARTL.NS", "ITC.NS", "TMPV.NS",
    "TATASTEEL.NS", "BAJFINANCE.NS", "KOTAKBANK.NS", "AXISBANK.NS", "SUNPHARMA.NS",
    "MARUTI.NS", "WIPRO.NS", "HCLTECH.NS", "TATAPOWER.NS", "NTPC.NS",
    "ONGC.NS", "COALINDIA.NS", "HINDALCO.NS", "TITAN.NS",
]

US_LIQUID_UNIVERSE: list[str] = [
    "NVDA", "AAPL", "MSFT", "GOOGL", "AMZN",
    "META", "TSLA", "AMD", "AVGO", "NFLX",
    "PLTR", "INTC", "MU", "ARM", "COIN",
    "JPM", "XOM", "LLY", "ORCL", "SPY",
]

CENT = Decimal("0.01")
MIN_RISK_PCT = Decimal("0.05")

IST_TZ = ZoneInfo("Asia/Kolkata")
ET_TZ = ZoneInfo("America/New_York")

US_HOLIDAYS = {
    "2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25",
    "2026-06-19", "2026-07-03", "2026-09-07", "2026-11-26", "2026-12-25",
    "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31",
    "2027-06-18", "2027-07-05", "2027-09-06", "2027-11-25", "2027-12-24",
}

INDIA_HOLIDAYS = {
    "2026-01-26", "2026-03-03", "2026-03-26", "2026-03-31", "2026-04-03",
    "2026-04-14", "2026-05-01", "2026-05-28", "2026-06-26", "2026-09-14",
    "2026-10-02", "2026-10-20", "2026-11-10", "2026-11-24", "2026-12-25",
    "2027-01-26", "2027-03-22", "2027-03-26", "2027-04-14", "2027-05-01",
    "2027-08-15", "2027-10-02", "2027-12-25",
}


@dataclass(frozen=True)
class MarketSpec:
    market: str         # "IN" or "US"
    tz: ZoneInfo
    tz_label: str
    open_min: int       # minutes from midnight
    close_min: int
    expected_5m_bars: int
    or_end_min: int
    flat_by: str
    currency: str


def market_for_symbol(symbol: str) -> str:
    upper = (symbol or "").strip().upper()
    if upper.endswith((".NS", ".BO")) or upper.startswith("^NSE") or upper in {"^BSESN", "^CNXIT"}:
        return "IN"
    return "US"


def market_spec(symbol_or_market: str) -> MarketSpec:
    m = symbol_or_market if symbol_or_market in {"IN", "US"} else market_for_symbol(symbol_or_market)
    if m == "IN":
        return MarketSpec(
            market="IN",
            tz=IST_TZ,
            tz_label="IST",
            open_min=9 * 60 + 15,
            close_min=15 * 60 + 30,
            expected_5m_bars=75,
            or_end_min=9 * 60 + 30,
            flat_by="15:25 IST",
            currency="Rs",
        )
    return MarketSpec(
        market="US",
        tz=ET_TZ,
        tz_label="ET",
        open_min=9 * 60 + 30,
        close_min=16 * 60,
        expected_5m_bars=78,
        or_end_min=9 * 60 + 45,
        flat_by="15:55 ET",
        currency="$",
    )


def _is_market_open_now(spec: MarketSpec, now_utc: Optional[datetime] = None) -> tuple[bool, str]:
    now_u = now_utc or datetime.now(timezone.utc)
    local_dt = now_u.astimezone(spec.tz)
    date_str = local_dt.date().isoformat()
    if local_dt.weekday() >= 5:
        return False, f"Weekend ({local_dt.strftime('%a %H:%M')} {spec.tz_label})"
    holidays = INDIA_HOLIDAYS if spec.market == "IN" else US_HOLIDAYS
    if date_str in holidays:
        return False, f"Market Holiday ({date_str})"
    mins = local_dt.hour * 60 + local_dt.minute
    if mins < spec.open_min:
        return False, f"Pre-market ({local_dt.strftime('%H:%M')} {spec.tz_label})"
    if mins >= spec.close_min:
        return False, f"After close ({local_dt.strftime('%H:%M')} {spec.tz_label})"
    return True, f"OPEN ({local_dt.strftime('%H:%M')} {spec.tz_label})"


def market_clock_summary(now_utc: Optional[datetime] = None) -> dict[str, Any]:
    """Return open/closed status for both Indian NSE/BSE (IST) and US NYSE/Nasdaq (ET)."""
    now_u = now_utc or datetime.now(timezone.utc)
    in_spec = market_spec("IN")
    us_spec = market_spec("US")
    in_open, in_desc = _is_market_open_now(in_spec, now_u)
    us_open, us_desc = _is_market_open_now(us_spec, now_u)
    return {
        "india_open": in_open,
        "india_status": in_desc,
        "us_open": us_open,
        "us_status": us_desc,
        "ist_time": now_u.astimezone(IST_TZ).strftime("%Y-%m-%d %H:%M IST"),
        "et_time": now_u.astimezone(ET_TZ).strftime("%Y-%m-%d %H:%M ET"),
    }


def _round_floor_2(val: float) -> float:
    return float(Decimal(str(val)).quantize(CENT, rounding=ROUND_FLOOR))


def _round_half_up_2(val: float) -> float:
    return float(Decimal(str(val)).quantize(CENT, rounding=ROUND_HALF_UP))


def _fmt_min(minutes: int) -> str:
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


# ---------------------------------------------------------------------------
# Intraday 5-Minute Session Parser (India IST & US ET)
# ---------------------------------------------------------------------------

def parse_yahoo_5m_sessions(payload: dict[str, Any], spec: MarketSpec) -> dict[str, list[dict[str, Any]]]:
    """Parse Yahoo v8 5-minute chart result dict into aligned trading sessions keyed by YYYY-MM-DD."""
    timestamps = payload.get("timestamp") or []
    indicators = payload.get("indicators") or {}
    quote = (indicators.get("quote") or [{}])[0] or {}
    opens = quote.get("open") or []
    highs = quote.get("high") or []
    lows = quote.get("low") or []
    closes = quote.get("close") or []
    volumes = quote.get("volume") or []

    now_ts = int(datetime.now(timezone.utc).timestamp())
    sessions: dict[str, dict[int, dict[str, Any]]] = {}

    for idx, ts in enumerate(timestamps):
        if ts is None or idx >= len(closes):
            continue
        raw_c = closes[idx]
        if raw_c is None:
            continue
        c_val = float(raw_c)
        if c_val <= 0:
            continue
        ts_int = int(ts)
        dt_local = datetime.fromtimestamp(ts_int, tz=timezone.utc).astimezone(spec.tz)
        # Drop unaligned live ticks or unclosed current 5m bar
        if dt_local.minute % 5 != 0 or dt_local.second != 0:
            continue
        if ts_int + 300 > now_ts + 5:
            continue
        min_of_day = dt_local.hour * 60 + dt_local.minute
        if min_of_day < spec.open_min or min_of_day >= spec.close_min:
            continue

        o_val = float(opens[idx]) if idx < len(opens) and opens[idx] is not None else c_val
        h_val = float(highs[idx]) if idx < len(highs) and highs[idx] is not None else max(o_val, c_val)
        l_val = float(lows[idx]) if idx < len(lows) and lows[idx] is not None else min(o_val, c_val)
        v_val = float(volumes[idx]) if idx < len(volumes) and volumes[idx] is not None else 0.0

        d_str = dt_local.date().isoformat()
        day_map = sessions.setdefault(d_str, {})
        day_map[min_of_day] = {
            "ts": ts_int,
            "date": d_str,
            "min": min_of_day,
            "close_min": min_of_day + 5,
            "time_label": f"{_fmt_min(min_of_day + 5)} {spec.tz_label}",
            "open": o_val,
            "high": h_val,
            "low": l_val,
            "close": c_val,
            "volume": v_val,
        }

    ordered: dict[str, list[dict[str, Any]]] = {}
    for d_str in sorted(sessions.keys()):
        bars = [sessions[d_str][m] for m in sorted(sessions[d_str].keys())]
        if bars:
            ordered[d_str] = bars
    return ordered


def fetch_5m_sessions(symbol: str, range_str: str = "5d") -> tuple[dict[str, list[dict[str, Any]]], MarketSpec, str]:
    """Fetch 5-minute sessions for a symbol with TTL cache."""
    norm_sym = resolve_ticker(symbol)
    spec = market_spec(norm_sym)

    def _fetch() -> dict[str, list[dict[str, Any]]]:
        payload = _yahoo_http_get(
            f"/v8/finance/chart/{norm_sym}",
            {"range": range_str, "interval": "5m"},
        )
        if not payload:
            raise ValueError(f"No 5-minute intraday data returned for '{norm_sym}'.")
        results = (payload.get("chart") or {}).get("result") or []
        if not results:
            raise ValueError(f"Empty 5-minute chart result for '{norm_sym}'.")
        sessions = parse_yahoo_5m_sessions(results[0], spec)
        if not sessions:
            raise ValueError(f"No valid 5-minute session bars found for '{norm_sym}'.")
        return sessions

    sessions, src = cached_fetch(
        cache_key=f"dt5m:{norm_sym}:{range_str}",
        ttl_seconds=180 if range_str in {"1d", "5d"} else 1800,
        fetcher=_fetch,
    )
    return sessions, spec, src


# ---------------------------------------------------------------------------
# 1. Chart Scanner (Daily Pre-Market Setups + Intraday ORB)
# ---------------------------------------------------------------------------

def _wilder_rsi(closes: list[float], period: int = 14) -> Optional[float]:
    if len(closes) <= period:
        return None
    gains = []
    losses = []
    for i in range(1, period + 1):
        diff = closes[i] - closes[i - 1]
        gains.append(max(diff, 0.0))
        losses.append(max(-diff, 0.0))
    avg_gain = sum(gains) / period
    avg_loss = sum(losses) / period
    for i in range(period + 1, len(closes)):
        diff = closes[i] - closes[i - 1]
        g = max(diff, 0.0)
        l = max(-diff, 0.0)
        avg_gain = (avg_gain * (period - 1) + g) / period
        avg_loss = (avg_loss * (period - 1) + l) / period
    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))


def evaluate_daily_setups_from_closes(closes: list[float]) -> list[str]:
    """Detect day-trader-skill pre-market setups on daily closing series."""
    setups: list[str] = []
    if len(closes) < 22:
        return setups

    last_c = closes[-1]
    prev_c = closes[-2]
    prior_20 = closes[-21:-1]
    if last_c > max(prior_20):
        setups.append("breakout_20d")

    # Bull flag: >10% move in the 10 sessions before the last 5, then last 5 closes in <=5% band
    if len(closes) >= 16:
        flag_base = closes[-16:-5]
        flag_tail = closes[-5:]
        if flag_base and min(flag_base) > 0:
            surge_pct = ((flag_base[-1] - flag_base[0]) / flag_base[0]) * 100.0
            band_pct = ((max(flag_tail) - min(flag_tail)) / min(flag_tail)) * 100.0 if min(flag_tail) > 0 else 999.0
            if surge_pct >= 10.0 and band_pct <= 5.0:
                setups.append("bull_flag")

    # Reclaimed 20-day moving average
    ma20_today = sum(closes[-20:]) / 20.0
    ma20_yest = sum(closes[-21:-1]) / 20.0
    if prev_c < ma20_yest and last_c > ma20_today:
        setups.append("reclaim_ma20")

    rsi_today = _wilder_rsi(closes, 14)
    rsi_yest = _wilder_rsi(closes[:-1], 14)
    if rsi_yest is not None and rsi_yest < 30.0 and last_c > prev_c:
        setups.append("oversold_bounce")
    elif rsi_today is not None and rsi_today < 30.0:
        setups.append("oversold")

    return setups


def _scan_one_symbol_daily(symbol: str) -> Optional[dict[str, Any]]:
    try:
        df, _ = fetch_stock_history(symbol, period="3mo")
        if df.empty or len(df) < 22:
            return None
        closes = [float(x) for x in df["Close"].tolist()]
        last_c = round(closes[-1], 2)
        prev_c = round(closes[-2], 2)
        vol = float(df["Volume"].iloc[-1]) if "Volume" in df.columns else 0.0
        chg_pct = round(((last_c - prev_c) / prev_c) * 100.0, 2) if prev_c else 0.0
        setups = evaluate_daily_setups_from_closes(closes)
        rsi = _wilder_rsi(closes, 14)
        return {
            "symbol": symbol,
            "price": last_c,
            "prev_close": prev_c,
            "chg_pct": chg_pct,
            "rsi": round(rsi, 1) if rsi is not None else None,
            "turnover": last_c * vol,
            "setups": setups,
            "currency": currency_symbol_for_ticker(symbol),
        }
    except Exception as exc:
        logger.debug("Daily scan failed for %s: %s", symbol, exc)
        return None


def _scan_one_symbol_orb(symbol: str, or_minutes: int = 15) -> Optional[dict[str, Any]]:
    try:
        sessions, spec, _ = fetch_5m_sessions(symbol, range_str="5d")
        latest_date = sorted(sessions.keys())[-1]
        bars = sessions[latest_date]
        or_count = max(1, or_minutes // 5)
        if len(bars) <= or_count:
            return None
        or_bars = bars[:or_count]
        or_high = max(b["high"] for b in or_bars)
        or_low = min(b["low"] for b in or_bars)
        latest_bar = bars[-1]

        trigger_bar: Optional[dict[str, Any]] = None
        for b in bars[or_count:]:
            if b["close"] > or_high:
                trigger_bar = b
                break

        if trigger_bar is None:
            return None

        pct_over = ((trigger_bar["close"] - or_high) / or_high) * 100.0 if or_high else 0.0
        day_vol = sum(b["volume"] for b in bars)
        return {
            "symbol": symbol,
            "session_date": latest_date,
            "trigger_time": trigger_bar["time_label"],
            "trigger_price": round(trigger_bar["close"], 2),
            "last_price": round(latest_bar["close"], 2),
            "or_high": round(or_high, 2),
            "or_low": round(or_low, 2),
            "pct_over": round(pct_over, 2),
            "turnover": latest_bar["close"] * day_vol,
            "currency": spec.currency,
        }
    except Exception as exc:
        logger.debug("ORB scan failed for %s: %s", symbol, exc)
        return None


def scan_day_trade_setups(
    mode: str = "india",
    custom_symbols: Optional[list[str]] = None,
    orb: bool = False,
) -> dict[str, Any]:
    """Scan Indian, US, or custom symbols for daily setups or opening-range breakouts."""
    cleaned_mode = (mode or "india").strip().lower()
    if custom_symbols:
        universe = [resolve_ticker(s) for s in custom_symbols if s.strip()]
        scope_label = "Custom Watchlist"
    elif cleaned_mode in {"us", "usa", "nasdaq"}:
        universe = list(US_LIQUID_UNIVERSE)
        scope_label = "US Nasdaq / NYSE Leaders"
    elif cleaned_mode in {"all", "both", "global"}:
        universe = INDIA_LIQUID_UNIVERSE[:14] + US_LIQUID_UNIVERSE[:12]
        scope_label = "India NSE + US Leaders"
    else:
        universe = list(INDIA_LIQUID_UNIVERSE)
        scope_label = "India NSE Liquid Blue-Chips"

    # Deduplicate preserving order
    universe = list(dict.fromkeys(universe))
    fn = _scan_one_symbol_orb if orb else _scan_one_symbol_daily

    def _run_scan() -> dict[str, Any]:
        rows: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=2) as pool:
            for res in pool.map(fn, universe):
                if res is not None:
                    rows.append(res)

        if orb:
            hits = sorted(rows, key=lambda r: r["turnover"], reverse=True)
            return {
                "mode": "orb",
                "scope": scope_label,
                "universe_count": len(universe),
                "scanned_count": len(rows),
                "hits": hits[:12],
            }

        setup_hits = [r for r in rows if r["setups"]]
        setup_hits.sort(key=lambda r: (len(r["setups"]), r["turnover"]), reverse=True)
        movers = sorted(rows, key=lambda r: abs(r["chg_pct"]), reverse=True)[:5]
        return {
            "mode": "daily",
            "scope": scope_label,
            "universe_count": len(universe),
            "scanned_count": len(rows),
            "hits": setup_hits[:12],
            "top_movers": movers,
        }

    if custom_symbols:
        return _run_scan()

    scan_result, _ = cached_fetch(
        cache_key=f"dtscan:{cleaned_mode}:{int(orb)}",
        ttl_seconds=300,
        fetcher=_run_scan,
    )
    return scan_result


# ---------------------------------------------------------------------------
# 2. Entry Timer + Exit Planner (Opening Range / Level + Stops & Targets)
# ---------------------------------------------------------------------------

def _compute_atr(bars: list[dict[str, Any]], period: int = 14) -> tuple[Optional[float], int]:
    if len(bars) < 2:
        return None, 0
    trs: list[float] = []
    for i in range(1, len(bars)):
        prev_c = bars[i - 1]["close"]
        h = bars[i]["high"]
        l = bars[i]["low"]
        trs.append(max(h - l, abs(h - prev_c), abs(l - prev_c)))
    used = trs[-period:]
    if not used:
        return None, 0
    return sum(used) / len(used), len(used)


def analyze_entry_and_build_plan(
    raw_symbol: str,
    *,
    stop_rule: str = "or-mid",
    target_spec: str = "2R",
    setup_type: str = "orb",
    level_price: Optional[float] = None,
    custom_entry: Optional[float] = None,
    or_minutes: int = 15,
) -> dict[str, Any]:
    """
    Evaluate Opening Range (or price level) breakout and build a validated Entry/Stop/Target trade plan.
    Supports both India (.NS/.BO, IST 09:15-15:30) and US (ET 09:30-16:00) sessions.
    """
    symbol = resolve_ticker(raw_symbol)
    spec = market_spec(symbol)
    is_open, market_status = _is_market_open_now(spec)

    sessions, spec, cache_src = fetch_5m_sessions(symbol, range_str="5d")
    sorted_dates = sorted(sessions.keys())
    if not sorted_dates:
        raise ValueError(f"No 5-minute session bars available for {symbol}.")

    latest_date = sorted_dates[-1]
    bars = sessions[latest_date]
    now_local = datetime.now(timezone.utc).astimezone(spec.tz)
    is_today = latest_date == now_local.date().isoformat()

    or_count = max(1, or_minutes // 5)
    or_bars = bars[:or_count] if len(bars) >= or_count else bars
    or_high = round(max(b["high"] for b in or_bars), 2)
    or_low = round(min(b["low"] for b in or_bars), 2)
    or_mid = round((or_high + or_low) / 2.0, 2)

    watch_level = round(level_price, 2) if (setup_type == "level" and level_price) else or_high
    trigger_bar: Optional[dict[str, Any]] = None
    trigger_idx: Optional[int] = None
    scan_start = 0 if (setup_type == "level" and level_price) else or_count

    for idx in range(scan_start, len(bars)):
        if bars[idx]["close"] > watch_level:
            trigger_bar = bars[idx]
            trigger_idx = idx
            break

    last_bar = bars[-1]
    if trigger_bar is not None:
        entry_status = "TRIGGERED"
        detected_entry = round(trigger_bar["close"], 2)
        entry_time_label = trigger_bar["time_label"]
        entry_min = trigger_bar["close_min"]
        bars_to_entry = bars[: (trigger_idx + 1)]
    else:
        if len(bars) < or_count and is_today and is_open:
            entry_status = "RANGE_FORMING"
        elif is_today and is_open:
            entry_status = "WAITING"
        else:
            entry_status = "NO_BREAKOUT"
        detected_entry = round(last_bar["close"], 2)
        entry_time_label = last_bar["time_label"]
        entry_min = spec.or_end_min + 5
        bars_to_entry = bars

    entry_price = round(float(custom_entry), 2) if custom_entry is not None else detected_entry

    # Compute stop price using trader-exit rules (floor to cent, away from entry)
    clean_stop_rule = (stop_rule or "or-mid").strip().lower()
    if clean_stop_rule == "or-mid":
        raw_stop = or_mid
        if raw_stop >= entry_price:
            raw_stop = or_low
            clean_stop_rule = "or-low"
    elif clean_stop_rule == "or-low":
        raw_stop = or_low
    elif clean_stop_rule.startswith("pct:"):
        pct_val = float(clean_stop_rule.split(":", 1)[1])
        if pct_val <= 0 or pct_val >= 50:
            raise ValueError("Stop percentage must be between 0 and 50.")
        raw_stop = entry_price * (1.0 - pct_val / 100.0)
    elif clean_stop_rule.startswith("atr:"):
        mult = float(clean_stop_rule.split(":", 1)[1])
        atr_val, atr_n = _compute_atr(bars_to_entry, period=14)
        if atr_val is None or atr_val <= 0:
            raise ValueError("Not enough bars in session to compute ATR stop.")
        raw_stop = entry_price - mult * atr_val
    elif clean_stop_rule.startswith("price:"):
        raw_stop = float(clean_stop_rule.split(":", 1)[1])
    else:
        try:
            raw_stop = float(clean_stop_rule)
            clean_stop_rule = f"price:{raw_stop:.2f}"
        except ValueError as exc:
            raise ValueError(
                f"Unknown stop rule '{stop_rule}'. Use or-mid, or-low, pct:1.5, atr:1.5, or price:XXX."
            ) from exc

    stop_price = _round_floor_2(raw_stop)
    if stop_price >= entry_price:
        # Fallback cleanly to 1% below entry if user asked for or-mid when price is below range mid
        if stop_rule == "or-mid" and custom_entry is None:
            clean_stop_rule = "pct:1.0"
            stop_price = _round_floor_2(entry_price * 0.99)
        else:
            raise ValueError(f"Stop ({stop_price:.2f}) must be below entry ({entry_price:.2f}) for a long plan.")

    risk_per_share = round(entry_price - stop_price, 2)
    risk_pct = (Decimal(str(risk_per_share)) / Decimal(str(entry_price))) * Decimal("100")
    if risk_pct < MIN_RISK_PCT:
        raise ValueError(
            f"Stop risk ({risk_pct:.3f}%) is below 0.05% minimum; normal spread noise would stop it out."
        )

    clean_target = (target_spec or "2R").strip().upper()
    if clean_target.endswith("R"):
        target_r = float(clean_target[:-1])
        if target_r <= 0:
            raise ValueError("Target R multiple must be positive (e.g. 1R, 1.5R, 2R).")
        target_price = _round_half_up_2(entry_price + target_r * risk_per_share)
    elif clean_target.startswith("PRICE:"):
        target_price = _round_half_up_2(float(clean_target.split(":", 1)[1]))
        target_r = round((target_price - entry_price) / risk_per_share, 2)
    else:
        try:
            target_price = _round_half_up_2(float(clean_target))
            target_r = round((target_price - entry_price) / risk_per_share, 2)
        except ValueError as exc:
            raise ValueError(f"Invalid target '{target_spec}'. Use 1R, 2R, or price:XXX.") from exc

    if target_price <= entry_price:
        raise ValueError(f"Target ({target_price:.2f}) must be above entry ({entry_price:.2f}).")

    reward_risk = round((target_price - entry_price) / risk_per_share, 2)
    dist_to_level = round(((watch_level - last_bar["close"]) / last_bar["close"]) * 100.0, 2)

    return {
        "symbol": symbol,
        "market": spec.market,
        "currency": spec.currency,
        "market_open": is_open,
        "market_status": market_status,
        "session_date": latest_date,
        "is_today_session": is_today,
        "setup_type": setup_type,
        "entry_status": entry_status,
        "watch_level": watch_level,
        "dist_to_level_pct": dist_to_level,
        "or_high": or_high,
        "or_low": or_low,
        "or_mid": or_mid,
        "entry_price": entry_price,
        "entry_time": entry_time_label,
        "entry_min": entry_min,
        "stop_price": stop_price,
        "stop_rule": clean_stop_rule,
        "target_price": target_price,
        "target_r": target_r,
        "risk_per_share": risk_per_share,
        "reward_risk": reward_risk,
        "flat_by": spec.flat_by,
        "last_price": round(last_bar["close"], 2),
        "session_bars": [
            {
                "time_label": b["time_label"],
                "open": round(float(b["open"]), 2),
                "high": round(float(b["high"]), 2),
                "low": round(float(b["low"]), 2),
                "close": round(float(b["close"]), 2),
            }
            for b in bars
        ],
        "cache_source": cache_src,
    }


# ---------------------------------------------------------------------------
# 3. Time Machine: 10,000-Replay Monte Carlo + 60D Historical Strategy Backtest
# ---------------------------------------------------------------------------

def _pct_sorted(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(q * len(sorted_vals))))
    return sorted_vals[idx]


def run_time_machine_from_sessions(
    *,
    symbol: str,
    sessions: dict[str, list[dict[str, Any]]],
    spec: MarketSpec,
    entry: float,
    stop: float,
    target: float,
    entry_min: Optional[int] = None,
    plan_date: Optional[str] = None,
    stop_rule: str = "or-mid",
    target_r: Optional[float] = None,
    replays: int = 10000,
    seed: int = 19,
    window: int = 2,
    proxy_note: Optional[str] = None,
) -> dict[str, Any]:
    """
    Run day-trader-skill's exact Monte Carlo bar-ratio simulation + 60-day historical ORB backtest.
    """
    if entry <= stop:
        raise ValueError("Entry price must be strictly above stop loss.")
    if target <= entry:
        raise ValueError("Target price must be strictly above entry.")

    risk = entry - stop
    calc_r = round((target - entry) / risk, 2) if target_r is None else round(float(target_r), 2)

    # Filter complete full sessions prior to plan_date (allow minor tolerance of 1 missing bar only if strict fails)
    cutoff_date = plan_date or "9999-99-99"
    full_sessions: list[tuple[str, list[dict[str, Any]]]] = []
    for d_str, bars in sorted(sessions.items()):
        if d_str >= cutoff_date:
            continue
        if len(bars) == spec.expected_5m_bars:
            full_sessions.append((d_str, bars))

    if len(full_sessions) < 15:
        # Relax slightly to >=90% bars if Yahoo dropped 1-2 intraday candles on older dates
        min_bars = int(spec.expected_5m_bars * 0.9)
        full_sessions = [
            (d_str, bars)
            for d_str, bars in sorted(sessions.items())
            if d_str < cutoff_date and len(bars) >= min_bars
        ]

    if len(full_sessions) < 10:
        raise ValueError(
            f"Time Machine needs at least 10 full 5-minute sessions for {symbol} (found {len(full_sessions)})."
        )

    n_slots = min(len(bars) for _, bars in full_sessions)
    # Build return ratios (O/prev_C, H/prev_C, L/prev_C, C/prev_C) for slots 1..n_slots-1
    pool: dict[int, list[tuple[float, float, float, float]]] = {i: [] for i in range(1, n_slots)}
    for _, bars in full_sessions:
        trimmed = bars[:n_slots]
        for i in range(1, n_slots):
            prev_c = trimmed[i - 1]["close"]
            if prev_c <= 0:
                continue
            b = trimmed[i]
            pool[i].append((
                b["open"] / prev_c,
                b["high"] / prev_c,
                b["low"] / prev_c,
                b["close"] / prev_c,
            ))

    # Determine starting bar slot inside session
    if entry_min is None:
        start_slot = max(3, int(round((spec.or_end_min - spec.open_min) / 5)) + 3)
    else:
        raw_slot = int(round((entry_min - spec.open_min) / 5))
        start_slot = max(1, min(n_slots - 2, raw_slot))

    remaining_slots = list(range(start_slot + 1, n_slots))
    if len(remaining_slots) < 2:
        start_slot = max(1, n_slots // 2)
        remaining_slots = list(range(start_slot + 1, n_slots))

    rng = random.Random(seed)
    target_hits = 0
    stop_hits = 0
    neither_hits = 0
    green_count = 0
    close_prices: list[float] = []
    r_outcomes: list[float] = []

    for _ in range(replays):
        price = entry
        outcome = "neither"
        for i in remaining_slots:
            lo_j = max(1, i - window)
            hi_j = min(n_slots - 1, i + window)
            j = rng.randint(lo_j, hi_j)
            candidates = pool.get(j) or pool[max(1, min(n_slots - 1, j))]
            ro, rh, rl, rc = candidates[rng.randrange(len(candidates))]
            bar_low = price * rl
            bar_high = price * rh
            bar_close = price * rc

            # Conservative rule: check stop BEFORE target if both touched inside one bar
            if bar_low <= stop:
                outcome = "stop"
                price = stop
                break
            if bar_high >= target:
                outcome = "target"
                price = target
                break
            price = bar_close

        close_prices.append(price)
        if outcome == "target":
            target_hits += 1
            green_count += 1
            r_outcomes.append(calc_r)
        elif outcome == "stop":
            stop_hits += 1
            r_outcomes.append(-1.0)
        else:
            neither_hits += 1
            if price > entry:
                green_count += 1
            r_outcomes.append((price - entry) / risk)

    # Generate 2,000 continuous fan-chart paths (no early absorption so percentiles show full session drift)
    band_steps = len(remaining_slots) + 1
    step_values: list[list[float]] = [[] for _ in range(band_steps)]
    sample_paths: list[list[float]] = []
    band_rng = random.Random(seed)
    band_n = min(1500, replays)
    sample_keep = 60

    for path_idx in range(band_n):
        p = entry
        path_pts = [entry]
        step_values[0].append(entry)
        for step_k, i in enumerate(remaining_slots, start=1):
            lo_j = max(1, i - window)
            hi_j = min(n_slots - 1, i + window)
            j = band_rng.randint(lo_j, hi_j)
            candidates = pool.get(j) or pool[1]
            _, _, _, rc = candidates[band_rng.randrange(len(candidates))]
            p *= rc
            step_values[step_k].append(p)
            if path_idx < sample_keep:
                path_pts.append(p)
        if path_idx < sample_keep:
            sample_paths.append(path_pts)

    time_labels = [_fmt_min(spec.open_min + (start_slot + k) * 5) for k in range(band_steps)]
    bands: dict[str, list[float]] = {"p5": [], "p25": [], "p50": [], "p75": [], "p95": []}
    for arr in step_values:
        s_arr = sorted(arr)
        bands["p5"].append(round(_pct_sorted(s_arr, 0.05), 2))
        bands["p25"].append(round(_pct_sorted(s_arr, 0.25), 2))
        bands["p50"].append(round(_pct_sorted(s_arr, 0.50), 2))
        bands["p75"].append(round(_pct_sorted(s_arr, 0.75), 2))
        bands["p95"].append(round(_pct_sorted(s_arr, 0.95), 2))

    # Historical ORB rule replay across every full session in pool
    or_count = 3
    hist_fired = 0
    hist_target = 0
    hist_stop = 0
    hist_neither = 0
    hist_rs: list[float] = []

    for _, bars in full_sessions:
        trimmed = bars[:n_slots]
        if len(trimmed) <= or_count + 2:
            continue
        or_h = max(b["high"] for b in trimmed[:or_count])
        or_l = min(b["low"] for b in trimmed[:or_count])
        h_trig_idx = None
        for idx in range(or_count, len(trimmed) - 1):
            if trimmed[idx]["close"] > or_h:
                h_trig_idx = idx
                break
        if h_trig_idx is None:
            continue
        hist_fired += 1
        h_entry = trimmed[h_trig_idx]["close"]
        if stop_rule == "or-low":
            h_stop = or_l
        elif stop_rule.startswith("pct:"):
            pct_v = float(stop_rule.split(":", 1)[1])
            h_stop = h_entry * (1.0 - pct_v / 100.0)
        else:
            h_stop = (or_h + or_l) / 2.0
            if h_stop >= h_entry:
                h_stop = or_l
        h_risk = max(0.01, h_entry - h_stop)
        h_target = h_entry + calc_r * h_risk
        h_out = "neither"
        end_p = h_entry
        for b in trimmed[h_trig_idx + 1:]:
            if b["low"] <= h_stop:
                h_out = "stop"
                break
            if b["high"] >= h_target:
                h_out = "target"
                break
            end_p = b["close"]
        if h_out == "target":
            hist_target += 1
            hist_rs.append(calc_r)
        elif h_out == "stop":
            hist_stop += 1
            hist_rs.append(-1.0)
        else:
            hist_neither += 1
            hist_rs.append((end_p - h_entry) / h_risk)

    sorted_closes = sorted(close_prices)
    target_pct = round((target_hits / replays) * 100.0, 1)
    stop_pct = round((stop_hits / replays) * 100.0, 1)
    neither_pct = round((neither_hits / replays) * 100.0, 1)
    green_pct = round((green_count / replays) * 100.0, 1)
    avg_r = round(statistics.mean(r_outcomes), 3)

    decided = target_hits + stop_hits
    breakeven_share = 1.0 / (1.0 + calc_r)
    if decided == 0:
        verdict = "Mostly quiet until close (few hits either way)"
    else:
        win_share = target_hits / decided
        gap = win_share - breakeven_share
        if abs(gap) < 0.05:
            verdict = "Close to a coin flip" if abs(calc_r - 1.0) < 0.05 else "Close to break-even"
        elif gap >= 0.15:
            verdict = "Strongly toward the target"
        elif gap >= 0.05:
            verdict = "Leans toward the target"
        elif gap <= -0.15:
            verdict = "Strongly toward the stop"
        else:
            verdict = "Leans toward the stop"

    return {
        "symbol": symbol,
        "market": spec.market,
        "currency": spec.currency,
        "entry": entry,
        "stop": stop,
        "target": target,
        "target_r": calc_r,
        "replays": replays,
        "seed": seed,
        "sessions_used": len(full_sessions),
        "target_first_pct": target_pct,
        "stop_first_pct": stop_pct,
        "neither_pct": neither_pct,
        "green_pct": green_pct,
        "avg_r": avg_r,
        "breakeven_win_pct": round(breakeven_share * 100.0, 1),
        "close_p5": round(_pct_sorted(sorted_closes, 0.05), 2),
        "close_p50": round(_pct_sorted(sorted_closes, 0.50), 2),
        "close_p95": round(_pct_sorted(sorted_closes, 0.95), 2),
        "hist_sessions": len(full_sessions),
        "hist_fired": hist_fired,
        "hist_target": hist_target,
        "hist_stop": hist_stop,
        "hist_neither": hist_neither,
        "hist_avg_r": round(statistics.mean(hist_rs), 3) if hist_rs else 0.0,
        "verdict": verdict,
        "time_labels": time_labels,
        "bands": bands,
        "sample_paths": sample_paths,
        "proxy_note": proxy_note,
    }


def run_time_machine(
    *,
    symbol: str,
    entry: float,
    stop: float,
    target: float,
    entry_min: Optional[int] = None,
    plan_date: Optional[str] = None,
    stop_rule: str = "or-mid",
    target_r: Optional[float] = None,
    replays: int = 10000,
) -> dict[str, Any]:
    """Fetch 60D 5-minute sessions for `symbol` and execute the Time Machine simulation."""
    norm_sym = resolve_ticker(symbol)
    proxy_note: Optional[str] = None
    try:
        sessions, spec, _ = fetch_5m_sessions(norm_sym, range_str="60d")
        # If BSE .BO has fewer than 10 valid 5m sessions on Yahoo, use its liquid NSE .NS twin pool
        if norm_sym.endswith(".BO"):
            full_cnt = sum(1 for b in sessions.values() if len(b) >= int(spec.expected_5m_bars * 0.9))
            if full_cnt < 10:
                nse_sym = f"{norm_sym[:-3]}.NS"
                sessions, spec, _ = fetch_5m_sessions(nse_sym, range_str="60d")
                proxy_note = f"Using {nse_sym} 60-day intraday volatility pool (BSE 5m bars sparse)."
    except Exception:
        if norm_sym.endswith(".BO"):
            nse_sym = f"{norm_sym[:-3]}.NS"
            sessions, spec, _ = fetch_5m_sessions(nse_sym, range_str="60d")
            proxy_note = f"Using {nse_sym} 60-day intraday volatility pool (BSE 5m bars unavailable)."
        else:
            raise

    return run_time_machine_from_sessions(
        symbol=norm_sym,
        sessions=sessions,
        spec=spec,
        entry=entry,
        stop=stop,
        target=target,
        entry_min=entry_min,
        plan_date=plan_date,
        stop_rule=stop_rule,
        target_r=target_r,
        replays=replays,
        proxy_note=proxy_note,
    )


# ---------------------------------------------------------------------------
# 4. Budget Position Sizer + Pre-Trade Risk Guardrails
# ---------------------------------------------------------------------------

def size_and_check_risk(
    *,
    plan: TraderPlan | dict[str, Any],
    cfg: TraderConfig | dict[str, Any],
    today_orders: Optional[list[TraderPaperOrder]] = None,
    fresh_price: Optional[float] = None,
    enforce_market_window: bool = False,
) -> dict[str, Any]:
    """
    Size whole shares within budget/max-loss/position-cap/cash-buffer limits and run PASS/BLOCK risk checks.
    """
    def _val(obj: Any, key: str, default: Any = None) -> Any:
        return obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)

    sym = str(_val(plan, "symbol"))
    market = str(_val(plan, "market", market_for_symbol(sym)))
    spec = market_spec(market)
    entry = float(_val(plan, "entry_price"))
    stop = float(_val(plan, "stop_price"))
    target = float(_val(plan, "target_price"))

    budget = float(_val(cfg, "budget_inr" if market == "IN" else "budget_usd", 100000.0 if market == "IN" else 5000.0))
    max_loss_trade = float(_val(cfg, "max_loss_inr" if market == "IN" else "max_loss_usd", 1500.0 if market == "IN" else 50.0))
    max_pos_pct = float(_val(cfg, "max_position_pct", 35.0))
    cash_buffer_pct = float(_val(cfg, "cash_buffer_pct", 10.0))
    max_daily_loss_pct = float(_val(cfg, "max_daily_loss_pct", 3.0))
    min_rr = float(_val(cfg, "min_reward_risk", 1.0))
    max_trades = int(_val(cfg, "max_trades_per_day", 3))
    blocked_raw = _val(cfg, "blocked_json", "[]")
    try:
        blocked = {str(x).upper() for x in (json.loads(blocked_raw) if isinstance(blocked_raw, str) else blocked_raw)}
    except Exception:
        blocked = set()

    # Conservative risk basis: higher of plan entry and fresh price
    risk_entry = max(entry, float(fresh_price)) if fresh_price is not None else entry
    risk_per_share = max(0.0, round(risk_entry - stop, 2))
    reward_per_share = max(0.0, round(target - risk_entry, 2))
    reward_risk = round(reward_per_share / risk_per_share, 2) if risk_per_share > 0 else 0.0

    # Four sizing limits
    by_loss = int(math.floor(max_loss_trade / risk_per_share)) if risk_per_share > 0 else 0
    max_pos_cash = budget * (max_pos_pct / 100.0)
    by_pos_cap = int(math.floor(max_pos_cash / risk_entry)) if risk_entry > 0 else 0
    investable_cash = budget * max(0.0, 1.0 - cash_buffer_pct / 100.0)
    by_cash = int(math.floor(investable_cash / risk_entry)) if risk_entry > 0 else 0

    qty = max(0, min(by_loss, by_pos_cap, by_cash))
    limiting_factor = "none"
    if qty == 0:
        limiting_factor = "stop_too_wide_for_max_loss" if by_loss == 0 else "insufficient_budget"
    elif qty == by_loss and by_loss <= by_pos_cap and by_loss <= by_cash:
        limiting_factor = "max_loss_per_trade"
    elif qty == by_pos_cap and by_pos_cap <= by_cash:
        limiting_factor = "max_position_pct"
    else:
        limiting_factor = "cash_buffer"

    order_value = round(qty * risk_entry, 2)
    max_loss_at_stop = round(qty * risk_per_share, 2)
    potential_profit = round(qty * reward_per_share, 2)

    orders = list(today_orders or [])
    market_orders = [o for o in orders if getattr(o, "market", market) == market]
    used_daily_loss = sum(float(getattr(o, "max_loss_amount", 0.0)) for o in market_orders)
    max_daily_loss = round(budget * (max_daily_loss_pct / 100.0), 2)
    dup_today = any(getattr(o, "symbol", "").upper() == sym.upper() for o in market_orders)

    blocks: list[str] = []
    warnings: list[str] = []

    if sym.upper() in blocked:
        blocks.append(f"{sym} is on your blocked tickers list.")
    if qty <= 0:
        blocks.append(
            f"Stop distance ({spec.currency} {risk_per_share:,.2f}/sh) exceeds max loss ({spec.currency} {max_loss_trade:,.2f}) or budget."
        )
    if stop >= risk_entry:
        blocks.append("Stop loss must be strictly below entry price.")
    if reward_risk < min_rr:
        blocks.append(f"Reward:Risk ({reward_risk:.2f}:1) is below minimum {min_rr:.2f}:1.")
    if (used_daily_loss + max_loss_at_stop) > max_daily_loss:
        blocks.append(
            f"Daily risk ({spec.currency} {used_daily_loss + max_loss_at_stop:,.2f}) exceeds limit ({spec.currency} {max_daily_loss:,.2f})."
        )
    if len(market_orders) >= max_trades:
        blocks.append(f"Daily trade limit reached ({len(market_orders)}/{max_trades} trades today).")
    if dup_today:
        blocks.append(f"Duplicate entry today for {sym} already logged.")

    is_open, m_status = _is_market_open_now(spec)
    if not is_open:
        if enforce_market_window:
            blocks.append(f"Market window closed ({m_status}).")
        else:
            warnings.append(f"Market currently closed ({m_status}) — paper planning preview only.")

    verdict = "BLOCK" if blocks else "PASS"
    return {
        "verdict": verdict,
        "symbol": sym,
        "market": market,
        "currency": spec.currency,
        "qty": qty,
        "entry_price": round(risk_entry, 2),
        "plan_entry": entry,
        "stop_loss": stop,
        "take_profit": target,
        "risk_per_share": risk_per_share,
        "reward_risk": reward_risk,
        "order_value": order_value,
        "max_loss_at_stop": max_loss_at_stop,
        "potential_profit": potential_profit,
        "budget": budget,
        "max_loss_limit": max_loss_trade,
        "cash_buffer_pct": cash_buffer_pct,
        "max_position_pct": max_pos_pct,
        "limiting_factor": limiting_factor,
        "daily_loss_used": round(used_daily_loss, 2),
        "daily_loss_limit": max_daily_loss,
        "trades_today": len(market_orders),
        "max_trades_per_day": max_trades,
        "blocks": blocks,
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# 5. Live Price Alert Evaluator (for APScheduler + Telegram Push)
# ---------------------------------------------------------------------------

def evaluate_due_price_alerts() -> list[tuple[int, str]]:
    """
    Check all active TraderPriceAlert rows against live prices, deactivate triggered rules once,
    and return list of (telegram_user_id, html_message) ready to push in Telegram.
    """
    alerts = get_active_price_alerts()
    if not alerts:
        return []

    unique_syms = sorted({a.symbol for a in alerts})
    price_map: dict[str, tuple[Optional[float], Optional[float]]] = {}
    for sym in unique_syms:
        try:
            cmp_val, prev_val, _ = fetch_live_price(sym)
            price_map[sym] = (cmp_val, prev_val)
        except Exception as exc:
            logger.debug("Price alert check failed for %s: %s", sym, exc)

    notifications: list[tuple[int, str]] = []
    for alert in alerts:
        cmp_val, prev_val = price_map.get(alert.symbol, (None, None))
        if cmp_val is None:
            continue
        cur = currency_symbol_for_ticker(alert.symbol)
        rtype = alert.rule_type
        fired = False
        msg_body = ""

        if rtype in {"stop", "below"} and cmp_val <= alert.target_value:
            fired = True
            msg_body = (
                f"🛑 <b>STOP / BELOW ALERT — {alert.symbol}</b>\n"
                f"Price hit <b>{cur} {cmp_val:,.2f}</b> (target ≤ {cur} {alert.target_value:,.2f})"
            )
        elif rtype in {"target", "above"} and cmp_val >= alert.target_value:
            fired = True
            msg_body = (
                f"🎯 <b>TARGET / ABOVE ALERT — {alert.symbol}</b>\n"
                f"Price hit <b>{cur} {cmp_val:,.2f}</b> (target ≥ {cur} {alert.target_value:,.2f})"
            )
        elif rtype == "pct_move":
            ref = alert.reference_price or prev_val
            if ref and ref > 0:
                chg_pct = ((cmp_val - ref) / ref) * 100.0
                if abs(chg_pct) >= abs(alert.target_value):
                    fired = True
                    icon = "🚀" if chg_pct >= 0 else "🔻"
                    msg_body = (
                        f"{icon} <b>MOVE ALERT — {alert.symbol}</b>\n"
                        f"Moved <b>{chg_pct:+.2f}%</b> to <b>{cur} {cmp_val:,.2f}</b> (threshold {abs(alert.target_value):.1f}%)"
                    )

        if fired:
            deactivate_price_alert(alert.id, mark_triggered=True)
            if alert.label:
                msg_body += f"\nNote: <i>{alert.label}</i>"
            notifications.append((alert.telegram_user_id, msg_body))

    return notifications


# ---------------------------------------------------------------------------
# 6. Research Integrations: News, SEC EDGAR Earnings Analyst, Congress PTRs
# ---------------------------------------------------------------------------

def _sec_headers() -> dict[str, str]:
    ua = f"ArthAI-Bot ({config.settings.ALLOWED_TELEGRAM_USER_ID or 'owner'}@arthai.local)"
    return {"User-Agent": ua, "Accept": "application/json,text/xml,application/xml,*/*"}


def fetch_symbol_news_headlines(raw_symbol: str, limit: int = 5) -> dict[str, Any]:
    """Fetch recent Yahoo RSS headlines + price move for any Indian or US ticker."""
    sym = resolve_ticker(raw_symbol)
    cmp_val, prev_val, _ = fetch_live_price(sym)
    chg_pct = ((cmp_val - prev_val) / prev_val * 100.0) if (cmp_val and prev_val) else 0.0

    def _fetch() -> list[dict[str, str]]:
        resp = requests.get(
            "https://feeds.finance.yahoo.com/rss/2.0/headline",
            params={"s": sym, "region": "IN" if sym.endswith((".NS", ".BO")) else "US", "lang": "en-US"},
            headers=REQUEST_HEADERS,
            timeout=8,
        )
        if resp.status_code != 200:
            return []
        root = ET.fromstring(resp.text)
        items: list[dict[str, str]] = []
        for item in root.findall("./channel/item")[:limit]:
            title = (item.findtext("title") or "").strip()
            pub = (item.findtext("pubDate") or "").strip()
            link = (item.findtext("link") or "").strip()
            if title:
                items.append({"title": title, "published": pub[:22], "link": link})
        return items

    headlines, src = cached_fetch(
        cache_key=f"dtnews:{sym}:{limit}",
        ttl_seconds=600,
        fetcher=_fetch,
        fallback=list,
    )
    return {
        "symbol": sym,
        "currency": currency_symbol_for_ticker(sym),
        "price": cmp_val,
        "prev_close": prev_val,
        "chg_pct": round(chg_pct, 2),
        "headlines": headlines,
        "source": src,
    }


def _resolve_sec_cik(ticker: str) -> Optional[tuple[str, str]]:
    clean = ticker.strip().upper().split(".")[0]

    def _fetch_map() -> dict[str, list[str]]:
        r = requests.get("https://www.sec.gov/files/company_tickers.json", headers=_sec_headers(), timeout=10)
        r.raise_for_status()
        out: dict[str, list[str]] = {}
        for row in r.json().values():
            t = str(row.get("ticker") or "").upper()
            if t:
                out[t] = [str(row["cik_str"]).zfill(10), str(row.get("title") or t)]
        return out

    mapping, _ = cached_fetch(
        cache_key="sec:company_tickers",
        ttl_seconds=86400 * 7,
        fetcher=_fetch_map,
        fallback=dict,
    )
    entry = mapping.get(clean)
    if entry and len(entry) == 2:
        return entry[0], entry[1]
    return None


def fetch_sec_earnings_summary(raw_ticker: str) -> dict[str, Any]:
    """Fetch reported quarterly Revenue, Net Income & EPS from SEC EDGAR XBRL for US equities."""
    sym = raw_ticker.strip().upper()
    if sym.endswith((".NS", ".BO")):
        raise ValueError("SEC EDGAR filings apply to US-listed stocks (e.g. TSLA, NVDA, AAPL). Use /analyze for Indian stocks.")

    cik_info = _resolve_sec_cik(sym)
    if not cik_info:
        raise ValueError(f"No SEC EDGAR CIK found for '{sym}'.")
    cik, company_name = cik_info

    def _fetch_facts() -> dict[str, Any]:
        r = requests.get(
            f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json",
            headers=_sec_headers(),
            timeout=12,
        )
        r.raise_for_status()
        return r.json()

    facts, _ = cached_fetch(
        cache_key=f"sec:facts:{cik}",
        ttl_seconds=43200,
        fetcher=_fetch_facts,
    )
    us_gaap = (facts.get("facts") or {}).get("us-gaap") or {}

    def _extract_quarterly(tags: list[str], unit: str = "USD") -> dict[str, float]:
        for tag in tags:
            node = us_gaap.get(tag)
            if not node:
                continue
            vals = ((node.get("units") or {}).get(unit)) or []
            quarterly: dict[str, float] = {}
            for row in vals:
                fp = str(row.get("fp") or "")
                form = str(row.get("form") or "")
                start_d = str(row.get("start") or "")
                end_d = str(row.get("end") or "")
                if form not in {"10-Q", "10-K"} or fp not in {"Q1", "Q2", "Q3"}:
                    continue
                if start_d and end_d:
                    try:
                        days = (datetime.fromisoformat(end_d) - datetime.fromisoformat(start_d)).days
                        if days < 70 or days > 110:
                            continue
                    except ValueError:
                        pass
                fy = row.get("fy")
                if fy and row.get("val") is not None:
                    quarterly[f"{fy}-{fp}"] = float(row["val"])
            if quarterly:
                return quarterly
        return {}

    revs = _extract_quarterly(
        ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet"],
        unit="USD",
    )
    nets = _extract_quarterly(["NetIncomeLoss"], unit="USD")
    eps_map = _extract_quarterly(["EarningsPerShareDiluted"], unit="USD/shares")

    periods = sorted(set(revs.keys()) | set(nets.keys()))[-4:]
    quarters: list[dict[str, Any]] = []
    for p in periods:
        rev_m = round(revs[p] / 1e6, 1) if p in revs else None
        net_m = round(nets[p] / 1e6, 1) if p in nets else None
        eps_v = round(eps_map[p], 2) if p in eps_map else None
        margin = round((nets[p] / revs[p]) * 100.0, 1) if (p in revs and p in nets and revs[p]) else None
        quarters.append({
            "period": p,
            "revenue_m": rev_m,
            "net_income_m": net_m,
            "net_margin_pct": margin,
            "eps_diluted": eps_v,
        })

    return {
        "symbol": sym.split(".")[0],
        "company_name": company_name,
        "cik": cik,
        "quarters": quarters,
    }


def fetch_congress_ptr_filings(member_query: str = "Pelosi", limit: int = 8) -> list[dict[str, str]]:
    """Fetch recent US House Clerk STOCK Act Periodic Transaction Reports (PTR) for a member."""
    needle = (member_query or "Pelosi").strip().lower()
    year = datetime.now(timezone.utc).year

    def _fetch_year_index() -> list[dict[str, str]]:
        for yr in (year, year - 1):
            url = f"https://disclosures-clerk.house.gov/public_disc/financial-pdfs/{yr}FD.zip"
            resp = requests.get(url, headers=REQUEST_HEADERS, timeout=12)
            if resp.status_code != 200:
                continue
            with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                xml_names = [n for n in zf.namelist() if n.lower().endswith(".xml")]
                if not xml_names:
                    continue
                xml_bytes = zf.read(xml_names[0])
            root = ET.fromstring(xml_bytes)
            rows: list[dict[str, str]] = []
            for mem in root.findall(".//Member"):
                ftype = (mem.findtext("FilingType") or "").strip().upper()
                if ftype != "P":
                    continue
                first = (mem.findtext("First") or "").strip()
                last = (mem.findtext("Last") or "").strip()
                doc_id = (mem.findtext("DocID") or "").strip()
                fdate = (mem.findtext("FilingDate") or "").strip()
                state_dst = (mem.findtext("StateDst") or "").strip()
                rows.append({
                    "name": f"{first} {last}".strip(),
                    "filing_date": fdate,
                    "doc_id": doc_id,
                    "district": state_dst,
                    "pdf_url": f"https://disclosures-clerk.house.gov/public_disc/ptr-pdfs/{yr}/{doc_id}.pdf",
                })
            if rows:
                return rows
        return []

    all_ptrs, _ = cached_fetch(
        cache_key=f"house_ptr:{year}",
        ttl_seconds=3600,
        fetcher=_fetch_year_index,
        fallback=list,
    )
    matched = [r for r in all_ptrs if needle in r["name"].lower()]
    if not matched and needle == "all":
        matched = list(all_ptrs)
    matched.sort(key=lambda r: r.get("doc_id", ""), reverse=True)
    return matched[:limit]
