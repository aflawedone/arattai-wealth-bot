"""Market data connectors: yfinance, Finnhub, Gold/Silver ETFs & Gold-API.com, RateScan PSU FDs & RD math."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

import pandas as pd
import requests
import yfinance as yf

from app.config import settings
from app.database import cached_fetch

logger = logging.getLogger(__name__)

REQUEST_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json,text/plain,*/*",
}

# Well-known US equities & global ETFs that should NOT auto-append .NS
KNOWN_US_TICKERS = {
    "AAPL", "MSFT", "NVDA", "GOOGL", "GOOG", "AMZN", "META", "TSLA", "AMD",
    "AVGO", "INTC", "NFLX", "ORCL", "CRM", "ADBE", "PLTR", "QCOM", "ARM",
    "TSM", "IBM", "CSCO", "JPM", "V", "MA", "UNH", "JNJ", "LLY", "PFE",
    "SOXX", "XLK", "ICLN", "SPY", "QQQ", "DIA", "VTI", "VOO", "GLD", "SLV",
}

FALLBACK_PSU_FD_RATES = [
    {"bank": "State Bank of India (SBI)", "rate_pct": 6.80, "tenure": "2Y to <3Y", "senior_rate_pct": 7.30},
    {"bank": "Bank of Baroda", "rate_pct": 7.15, "tenure": "400 Days (Utsav)", "senior_rate_pct": 7.65},
    {"bank": "Punjab National Bank (PNB)", "rate_pct": 7.25, "tenure": "400 Days", "senior_rate_pct": 7.75},
    {"bank": "Canara Bank", "rate_pct": 7.25, "tenure": "444 Days", "senior_rate_pct": 7.75},
    {"bank": "Union Bank of India", "rate_pct": 7.30, "tenure": "399 Days", "senior_rate_pct": 7.80},
]


def _normalize_yf_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure OHLCV DataFrame has clean single-level columns and naive DatetimeIndex."""
    if df is None or df.empty:
        return pd.DataFrame()
    clean = df.copy()
    if isinstance(clean.columns, pd.MultiIndex):
        clean.columns = [col[0] for col in clean.columns]
    clean = clean.dropna(subset=["Close"])
    if clean.empty:
        return pd.DataFrame()
    idx = pd.to_datetime(clean.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    clean.index = idx
    return clean


def _probe_yfinance_has_data(symbol: str) -> bool:
    """Check quickly whether a symbol returns valid recent OHLCV rows in yfinance."""
    try:
        hist = yf.Ticker(symbol).history(period="5d", interval="1d", auto_adjust=True)
        return hist is not None and not hist.empty and "Close" in hist.columns
    except Exception:
        return False


def resolve_ticker(raw_symbol: str) -> str:
    """
    Resolve user-supplied ticker symbol, auto-detecting .NS for Indian equities when no suffix is given.
    """
    sym = (raw_symbol or "").strip().upper()
    if not sym:
        raise ValueError("Ticker symbol cannot be empty.")

    if "." in sym or sym.startswith("^") or "=" in sym or "-" in sym:
        return sym

    if sym in KNOWN_US_TICKERS:
        return sym

    def _resolve() -> str:
        nse_candidate = f"{sym}.NS"
        if _probe_yfinance_has_data(nse_candidate):
            return nse_candidate
        if _probe_yfinance_has_data(sym):
            return sym
        bse_candidate = f"{sym}.BO"
        if _probe_yfinance_has_data(bse_candidate):
            return bse_candidate
        return nse_candidate

    resolved, _ = cached_fetch(
        cache_key=f"resolve:{sym}",
        ttl_seconds=86400,
        fetcher=_resolve,
        fallback=lambda: f"{sym}.NS",
    )
    return str(resolved)


def currency_symbol_for_ticker(symbol: str) -> str:
    """Return display currency symbol for Indian vs global tickers."""
    upper = (symbol or "").upper()
    if upper.endswith(".NS") or upper.endswith(".BO") or upper.startswith("^CNX") or upper in {"^NSEI", "^NSEBANK", "^BSESN"}:
        return "Rs"
    return "$"


def fetch_stock_history(symbol: str, period: str = "1y") -> tuple[pd.DataFrame, str]:
    """
    Fetch historical OHLCV data via yfinance with DB TTL caching.

    Returns (DataFrame, cache_source).
    """
    norm_symbol = symbol.strip().upper()

    def _fetch() -> list[dict[str, Any]]:
        ticker = yf.Ticker(norm_symbol)
        hist = ticker.history(period=period, interval="1d", auto_adjust=True)
        hist = _normalize_yf_dataframe(hist)
        if hist.empty:
            raise ValueError(f"No OHLCV data found for '{norm_symbol}'.")
        records: list[dict[str, Any]] = []
        for ts, row in hist.iterrows():
            records.append(
                {
                    "date": ts.strftime("%Y-%m-%d"),
                    "open": float(row.get("Open", row["Close"])),
                    "high": float(row.get("High", row["Close"])),
                    "low": float(row.get("Low", row["Close"])),
                    "close": float(row["Close"]),
                    "volume": float(row.get("Volume", 0.0) or 0.0),
                }
            )
        return records

    records, source = cached_fetch(
        cache_key=f"ohlcv:{norm_symbol}:{period}",
        ttl_seconds=settings.CACHE_TTL_STOCKS,
        fetcher=_fetch,
    )
    df = pd.DataFrame(records)
    if df.empty:
        raise ValueError(f"Empty OHLCV cache for '{norm_symbol}'.")
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").sort_index()
    df = df.rename(
        columns={
            "open": "Open",
            "high": "High",
            "low": "Low",
            "close": "Close",
            "volume": "Volume",
        }
    )
    return df, source


def fetch_stock_fundamentals(symbol: str) -> tuple[dict[str, Any], str]:
    """Fetch company fundamentals (CMP, P/E, ROE, Debt/Equity, EPS growth) via yfinance with TTL cache."""
    norm_symbol = symbol.strip().upper()

    def _fetch() -> dict[str, Any]:
        ticker = yf.Ticker(norm_symbol)
        info: dict[str, Any] = {}
        try:
            info = ticker.info or {}
        except Exception as exc:
            logger.debug("ticker.info failed for %s: %s", norm_symbol, exc)

        fast_price: Optional[float] = None
        prev_close: Optional[float] = None
        try:
            fi = ticker.fast_info
            fast_price = float(fi.get("lastPrice")) if fi.get("lastPrice") else None
            prev_close = float(fi.get("previousClose")) if fi.get("previousClose") else None
        except Exception:
            pass

        price = info.get("currentPrice") or info.get("regularMarketPrice") or fast_price
        prev = info.get("previousClose") or info.get("regularMarketPreviousClose") or prev_close

        raw_roe = info.get("returnOnEquity")
        roe_pct = round(float(raw_roe) * 100.0, 2) if raw_roe is not None else None

        # Yahoo Finance reports debtToEquity as a percentage (e.g. 42.5 => 0.425x D/E)
        raw_de = info.get("debtToEquity")
        de_ratio = round(float(raw_de) / 100.0, 3) if raw_de is not None else None

        raw_eps_g = info.get("earningsGrowth")
        if raw_eps_g is None:
            raw_eps_g = info.get("earningsQuarterlyGrowth")
        eps_growth_pct = round(float(raw_eps_g) * 100.0, 2) if raw_eps_g is not None else None

        pe_raw = info.get("trailingPE") or info.get("forwardPE")
        pe_ratio = round(float(pe_raw), 2) if pe_raw is not None else None

        return {
            "symbol": norm_symbol,
            "name": info.get("shortName") or info.get("longName") or norm_symbol,
            "sector": info.get("sector") or "N/A",
            "currency": currency_symbol_for_ticker(norm_symbol),
            "current_price": round(float(price), 2) if price is not None else None,
            "previous_close": round(float(prev), 2) if prev is not None else None,
            "pe_ratio": pe_ratio,
            "roe_pct": roe_pct,
            "debt_to_equity_ratio": de_ratio,
            "eps_growth_pct": eps_growth_pct,
            "market_cap": info.get("marketCap"),
        }

    return cached_fetch(
        cache_key=f"fundamentals:{norm_symbol}",
        ttl_seconds=settings.CACHE_TTL_STOCKS,
        fetcher=_fetch,
        fallback=lambda: {
            "symbol": norm_symbol,
            "name": norm_symbol,
            "sector": "N/A",
            "currency": currency_symbol_for_ticker(norm_symbol),
            "current_price": None,
            "previous_close": None,
            "pe_ratio": None,
            "roe_pct": None,
            "debt_to_equity_ratio": None,
            "eps_growth_pct": None,
            "market_cap": None,
        },
    )


def fetch_live_price(symbol: str) -> tuple[Optional[float], Optional[float], str]:
    """Return (current_price, previous_close, source) for a symbol using cached OHLCV/fundamentals."""
    try:
        df, src = fetch_stock_history(symbol, period="1mo")
        if not df.empty:
            cmp_val = round(float(df["Close"].iloc[-1]), 2)
            prev_val = round(float(df["Close"].iloc[-2]), 2) if len(df) >= 2 else cmp_val
            return cmp_val, prev_val, src
    except Exception as exc:
        logger.debug("History price lookup failed for %s: %s", symbol, exc)

    fund, src = fetch_stock_fundamentals(symbol)
    return fund.get("current_price"), fund.get("previous_close"), src


def _score_headline_sentiment(headlines: list[str]) -> str:
    """Lightweight keyword sentiment classifier for news headlines."""
    if not headlines:
        return "Neutral (No recent headlines)"
    pos_words = {"beat", "beats", "surge", "rally", "growth", "upgrade", "bullish", "record", "gain", "strong", "profit"}
    neg_words = {"miss", "drop", "fall", "downgrade", "bearish", "lawsuit", "cut", "loss", "weak", "slump", "warn"}
    score = 0
    for h in headlines:
        tokens = set(h.lower().split())
        score += len(tokens & pos_words) - len(tokens & neg_words)
    if score >= 2:
        return "Bullish"
    if score <= -2:
        return "Bearish"
    return "Neutral / Mixed"


def fetch_finnhub_news(category: str = "general", limit: int = 4) -> tuple[list[dict[str, Any]], str]:
    """Fetch global macro news from Finnhub free-tier API with graceful fallback."""
    if not settings.FINNHUB_API_KEY:
        return [], "unconfigured"

    def _fetch() -> list[dict[str, Any]]:
        resp = requests.get(
            "https://finnhub.io/api/v1/news",
            params={"category": category, "token": settings.FINNHUB_API_KEY},
            headers=REQUEST_HEADERS,
            timeout=8,
        )
        resp.raise_for_status()
        items = resp.json()
        if not isinstance(items, list):
            return []
        return [
            {
                "headline": item.get("headline", "").strip(),
                "source": item.get("source", ""),
                "url": item.get("url", ""),
            }
            for item in items[:limit]
            if item.get("headline")
        ]

    return cached_fetch(
        cache_key=f"finnhub:news:{category}:{limit}",
        ttl_seconds=settings.CACHE_TTL_NEWS,
        fetcher=_fetch,
        fallback=list,
    )


def fetch_us_stock_sentiment(symbol: str) -> dict[str, Any]:
    """Fetch recent US company news from Finnhub (with yfinance fallback) and derive sentiment."""
    clean_sym = symbol.upper().split(".")[0]
    if not settings.FINNHUB_API_KEY or symbol.upper().endswith((".NS", ".BO")):
        return {"sentiment": "N/A", "headlines": [], "source": "skipped"}

    def _fetch() -> dict[str, Any]:
        today = datetime.now(timezone.utc).date()
        week_ago = today - timedelta(days=7)
        resp = requests.get(
            "https://finnhub.io/api/v1/company-news",
            params={
                "symbol": clean_sym,
                "from": week_ago.isoformat(),
                "to": today.isoformat(),
                "token": settings.FINNHUB_API_KEY,
            },
            headers=REQUEST_HEADERS,
            timeout=8,
        )
        resp.raise_for_status()
        articles = resp.json()
        headlines = [a.get("headline", "").strip() for a in (articles or [])[:6] if a.get("headline")]
        return {
            "sentiment": _score_headline_sentiment(headlines),
            "headlines": headlines[:3],
        }

    data, src = cached_fetch(
        cache_key=f"finnhub:sentiment:{clean_sym}",
        ttl_seconds=settings.CACHE_TTL_NEWS,
        fetcher=_fetch,
        fallback=lambda: {"sentiment": "Neutral", "headlines": []},
    )
    return {**data, "source": src}


def fetch_gold_silver_rates() -> dict[str, Any]:
    """Fetch live GOLDBEES.NS & SILVERBEES.NS ETF prices plus Gold-API.com global spot backup."""
    gold_price, gold_prev, gold_src = fetch_live_price("GOLDBEES.NS")
    silver_price, silver_prev, silver_src = fetch_live_price("SILVERBEES.NS")

    def _fetch_spot() -> dict[str, Any]:
        spot: dict[str, Any] = {"xau_usd": None, "xag_usd": None}
        for metal, key in (("XAU", "xau_usd"), ("XAG", "xag_usd")):
            resp = requests.get(
                f"https://api.gold-api.com/price/{metal}",
                headers=REQUEST_HEADERS,
                timeout=6,
            )
            if resp.ok:
                payload = resp.json()
                if isinstance(payload, dict) and payload.get("price") is not None:
                    spot[key] = round(float(payload["price"]), 2)
        if spot["xau_usd"] is None and spot["xag_usd"] is None:
            raise RuntimeError("Gold-API.com returned no spot prices.")
        return spot

    spot_data, spot_src = cached_fetch(
        cache_key="metals:gold_api_spot",
        ttl_seconds=settings.CACHE_TTL_METALS,
        fetcher=_fetch_spot,
        fallback=lambda: {"xau_usd": None, "xag_usd": None},
    )

    def _pct_change(curr: Optional[float], prev: Optional[float]) -> Optional[float]:
        if curr is not None and prev:
            return round(((curr - prev) / prev) * 100.0, 2)
        return None

    return {
        "goldbees_price": gold_price,
        "goldbees_change_pct": _pct_change(gold_price, gold_prev),
        "goldbees_source": gold_src,
        "silverbees_price": silver_price,
        "silverbees_change_pct": _pct_change(silver_price, silver_prev),
        "silverbees_source": silver_src,
        "spot_xau_usd": spot_data.get("xau_usd"),
        "spot_xag_usd": spot_data.get("xag_usd"),
        "spot_source": spot_src,
    }


def _parse_ratescan_payload(payload: Any) -> list[dict[str, Any]]:
    """Normalize RateScan JSON into a sorted list of PSU bank FD rate dictionaries."""
    items: list[Any] = []
    if isinstance(payload, list):
        items = payload
    elif isinstance(payload, dict):
        for candidate_key in ("data", "rates", "banks", "fds", "results", "items"):
            if isinstance(payload.get(candidate_key), list):
                items = payload[candidate_key]
                break
        if not items and any(k in payload for k in ("bank", "bank_name", "name")):
            items = [payload]

    parsed: list[dict[str, Any]] = []
    for entry in items:
        if not isinstance(entry, dict):
            continue
        bank = (
            entry.get("bankName")
            or entry.get("bank")
            or entry.get("bank_name")
            or entry.get("name")
            or entry.get("institution")
        )
        raw_rate = (
            entry.get("ratePercent")
            or entry.get("rate")
            or entry.get("rate_pct")
            or entry.get("interest_rate")
            or entry.get("general_rate")
            or entry.get("max_rate")
        )
        if not bank or raw_rate is None:
            continue
        try:
            rate_val = float(str(raw_rate).replace("%", "").strip())
        except ValueError:
            continue
        raw_tenure = entry.get("tenure") or entry.get("duration") or entry.get("period") or "Best Tenure"
        if isinstance(raw_tenure, dict):
            tenure = str(raw_tenure.get("label") or raw_tenure.get("name") or "Best Tenure")
        else:
            tenure = str(raw_tenure)
        senior_raw = (
            entry.get("seniorRatePercent")
            or entry.get("senior_rate")
            or entry.get("senior_rate_pct")
            or entry.get("senior_citizen_rate")
        )
        try:
            senior_val = float(str(senior_raw).replace("%", "").strip()) if senior_raw is not None else round(rate_val + 0.5, 2)
        except ValueError:
            senior_val = round(rate_val + 0.5, 2)
        parsed.append(
            {
                "bank": str(bank).strip(),
                "rate_pct": round(rate_val, 2),
                "tenure": tenure.strip(),
                "senior_rate_pct": round(senior_val, 2),
            }
        )

    parsed.sort(key=lambda x: x["rate_pct"], reverse=True)
    return parsed[:5]


def fetch_psu_fd_rates() -> tuple[list[dict[str, Any]], str]:
    """Fetch top Indian PSU Bank FD rates from RateScan with 24h DB cache and fallback."""

    def _fetch() -> list[dict[str, Any]]:
        resp = requests.get(
            "https://ratescan.in/api/v1/best/fd-psu.json",
            headers=REQUEST_HEADERS,
            timeout=8,
        )
        resp.raise_for_status()
        parsed = _parse_ratescan_payload(resp.json())
        if not parsed:
            raise ValueError("RateScan payload yielded no valid bank FD rows.")
        return parsed

    return cached_fetch(
        cache_key="ratescan:fd_psu",
        ttl_seconds=settings.CACHE_TTL_FD_RATES,
        fetcher=_fetch,
        fallback=lambda: FALLBACK_PSU_FD_RATES,
    )


def calculate_rd_maturity(
    monthly_deposit: float,
    annual_rate_pct: float,
    months: int,
) -> dict[str, float]:
    """
    Calculate Indian bank Recurring Deposit maturity using standard quarterly compounding.

    Formula: M = sum_{m=1..n} P * (1 + r/4)^(m/3)
    """
    if monthly_deposit <= 0:
        raise ValueError("monthly_deposit must be positive.")
    if annual_rate_pct < 0:
        raise ValueError("annual_rate_pct cannot be negative.")
    if months <= 0:
        raise ValueError("months must be positive.")

    quarterly_rate = (annual_rate_pct / 100.0) / 4.0
    maturity = sum(
        monthly_deposit * ((1.0 + quarterly_rate) ** (m / 3.0))
        for m in range(1, months + 1)
    )
    total_deposited = monthly_deposit * months
    interest_earned = maturity - total_deposited
    return {
        "monthly_deposit": round(monthly_deposit, 2),
        "months": months,
        "annual_rate_pct": round(annual_rate_pct, 2),
        "total_deposited": round(total_deposited, 2),
        "maturity_amount": round(maturity, 2),
        "interest_earned": round(interest_earned, 2),
    }
