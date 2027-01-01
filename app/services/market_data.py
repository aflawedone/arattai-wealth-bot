"""Market data connectors: yfinance, Finnhub, Gold/Silver ETFs & Gold-API.com, RateScan PSU FDs & RD math."""

from __future__ import annotations

import logging
import threading
import time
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


YAHOO_CHART_HOSTS = ("query1.finance.yahoo.com", "query2.finance.yahoo.com")
YAHOO_USER_AGENTS = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.2 Safari/605.1.15",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:133.0) Gecko/20100101 Firefox/133.0",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Edg/131.0.0.0 Safari/537.36",
    "Mozilla/5.0 (iPhone; CPU iPhone OS 18_1 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.1 Mobile/15E148 Safari/604.1",
)
_yahoo_ua_lock = threading.Lock()
_yahoo_ua_index = 0


def _next_yahoo_slot() -> tuple[str, str]:
    global _yahoo_ua_index
    with _yahoo_ua_lock:
        idx = _yahoo_ua_index
        _yahoo_ua_index += 1
    host = YAHOO_CHART_HOSTS[idx % len(YAHOO_CHART_HOSTS)]
    ua = YAHOO_USER_AGENTS[idx % len(YAHOO_USER_AGENTS)]
    return host, ua


def _yahoo_http_get(path: str, params: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Query Yahoo Finance JSON endpoints using rotating hosts and User-Agents on HTTP 429."""
    max_attempts = len(YAHOO_USER_AGENTS)
    for attempt in range(max_attempts):
        host, ua = _next_yahoo_slot()
        headers = {
            "User-Agent": ua,
            "Accept": "application/json,text/plain,*/*",
        }
        try:
            resp = requests.get(
                f"https://{host}{path}",
                params=params,
                headers=headers,
                timeout=8,
            )
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code == 404:
                return None
            if resp.status_code == 429:
                logger.debug("Yahoo HTTP 429 on %s (attempt %d), rotating UA", host, attempt + 1)
                if attempt + 1 < max_attempts:
                    time.sleep(0.05 * (attempt + 1))
                continue
        except Exception as exc:
            logger.debug("Yahoo HTTP request failed on %s: %s", host, exc)
    return None


def _fetch_yahoo_chart_payload(
    symbol: str,
    range_str: str = "1mo",
    interval: str = "1d",
) -> Optional[dict[str, Any]]:
    """Query Yahoo Finance v8 chart JSON directly via requests (bypasses crumb/curl_cffi rate limits)."""
    norm_sym = symbol.strip().upper()
    payload = _yahoo_http_get(
        f"/v8/finance/chart/{norm_sym}",
        {"range": range_str, "interval": interval, "events": "history"},
    )
    if not payload:
        return None
    results = (payload.get("chart") or {}).get("result") or []
    if results and isinstance(results[0], dict):
        return results[0]
    return None


def _chart_payload_to_records(res: dict[str, Any]) -> list[dict[str, Any]]:
    """Convert Yahoo v8 chart JSON payload into deduplicated daily OHLCV records."""
    meta = res.get("meta") or {}
    gmtoffset = int(meta.get("gmtoffset") or 0)
    exchange_tz = timezone(timedelta(seconds=gmtoffset))

    timestamps = res.get("timestamp") or []
    indicators = res.get("indicators") or {}
    quote_block = (indicators.get("quote") or [{}])[0] or {}
    adj_block = (indicators.get("adjclose") or [{}])[0] or {}

    opens = quote_block.get("open") or []
    highs = quote_block.get("high") or []
    lows = quote_block.get("low") or []
    closes = quote_block.get("close") or []
    volumes = quote_block.get("volume") or []
    adjcloses = adj_block.get("adjclose") or []

    by_date: dict[str, dict[str, Any]] = {}
    for idx, ts in enumerate(timestamps):
        if ts is None or idx >= len(closes):
            continue
        raw_close = closes[idx]
        if raw_close is None:
            continue
        c = float(raw_close)
        if c <= 0:
            continue
        o = float(opens[idx]) if idx < len(opens) and opens[idx] is not None else c
        h = float(highs[idx]) if idx < len(highs) and highs[idx] is not None else max(o, c)
        l = float(lows[idx]) if idx < len(lows) and lows[idx] is not None else min(o, c)
        v = float(volumes[idx]) if idx < len(volumes) and volumes[idx] is not None else 0.0

        if idx < len(adjcloses) and adjcloses[idx] is not None:
            adj_val = float(adjcloses[idx])
            if adj_val > 0 and abs(adj_val - c) / c > 1e-4:
                ratio = adj_val / c
                o *= ratio
                h *= ratio
                l *= ratio
                c = adj_val

        date_str = datetime.fromtimestamp(int(ts), tz=exchange_tz).strftime("%Y-%m-%d")
        by_date[date_str] = {
            "date": date_str,
            "open": o,
            "high": h,
            "low": l,
            "close": c,
            "volume": v,
        }

    return list(by_date.values())


def _fetch_yahoo_1d_meta(symbol: str) -> dict[str, Any]:
    """Fetch company name and previous close directly from Yahoo 1d chart metadata."""
    norm_sym = symbol.strip().upper()

    def _fetch() -> dict[str, Any]:
        res = _fetch_yahoo_chart_payload(norm_sym, range_str="1d", interval="1d")
        if not res:
            raise ValueError(f"No 1d metadata returned for '{norm_sym}'.")
        meta = res.get("meta") or {}
        raw_name = meta.get("longName") or meta.get("shortName")
        prev_close = meta.get("previousClose")
        if prev_close is None:
            prev_close = meta.get("chartPreviousClose")
        reg_price = meta.get("regularMarketPrice")
        return {
            "name": str(raw_name).strip() if raw_name else None,
            "previous_close": round(float(prev_close), 2) if prev_close is not None else None,
            "regular_market_price": round(float(reg_price), 2) if reg_price is not None else None,
        }

    data, _ = cached_fetch(
        cache_key=f"ymeta1d:{norm_sym}",
        ttl_seconds=settings.CACHE_TTL_STOCKS,
        fetcher=_fetch,
        fallback=dict,
    )
    return data if isinstance(data, dict) else {}


IST_TIMEZONE = timezone(timedelta(hours=5, minutes=30))


def _groww_resolve_bse_code(base_sym: str) -> Optional[str]:
    """Resolve an NSE ticker base (e.g. RELIANCE, INFY) to its BSE numeric scrip code via Groww."""
    clean_base = base_sym.strip().upper()
    if not clean_base:
        return None
    if clean_base.isdigit():
        return clean_base

    def _fetch() -> Optional[str]:
        resp = requests.get(
            "https://groww.in/v1/api/search/v3/query/global/st_p_query",
            params={"page": 0, "query": clean_base, "size": 8, "web": "true"},
            headers=REQUEST_HEADERS,
            timeout=6,
        )
        resp.raise_for_status()
        items = (resp.json().get("data") or {}).get("content") or []
        for item in items:
            nse_code = str(item.get("nse_scrip_code") or "").strip().upper()
            bse_code = str(item.get("bse_scrip_code") or "").strip()
            if nse_code == clean_base and bse_code:
                return bse_code
        for item in items:
            bse_code = str(item.get("bse_scrip_code") or "").strip()
            etype = str(item.get("entity_type") or "").lower()
            if bse_code and etype in {"stocks", "etf"}:
                return bse_code
        raise ValueError(f"No BSE scrip code found on Groww for '{clean_base}'.")

    code, _ = cached_fetch(
        cache_key=f"groww_bse:{clean_base}",
        ttl_seconds=86400 * 7,
        fetcher=_fetch,
        fallback=lambda: None,
    )
    return str(code) if code else None


def _fetch_groww_monthly_daily_records(symbol: str) -> list[dict[str, Any]]:
    """Fetch 1-month hourly candles from Groww NSE/BSE and aggregate into clean IST daily OHLCV records."""
    norm_sym = symbol.strip().upper()
    if norm_sym.endswith(".NS"):
        exch = "NSE"
        code: Optional[str] = norm_sym[:-3]
    elif norm_sym.endswith(".BO"):
        exch = "BSE"
        code = _groww_resolve_bse_code(norm_sym[:-3])
    else:
        return []

    if not code:
        return []

    try:
        resp = requests.get(
            f"https://groww.in/v1/api/charting_service/v2/chart/exchange/{exch}/segment/CASH/{code}/monthly",
            headers=REQUEST_HEADERS,
            timeout=6,
        )
        if resp.status_code != 200:
            return []
        candles = (resp.json() or {}).get("candles") or []
        days: dict[str, dict[str, Any]] = {}
        for candle in candles:
            if not isinstance(candle, (list, tuple)) or len(candle) < 5:
                continue
            ts, o, h, l, cl = candle[:5]
            v = candle[5] if len(candle) > 5 and candle[5] is not None else 0.0
            if cl is None or float(cl) <= 0:
                continue
            o_val = float(o) if o is not None else float(cl)
            h_val = float(h) if h is not None else max(o_val, float(cl))
            l_val = float(l) if l is not None else min(o_val, float(cl))
            c_val = float(cl)
            v_val = float(v)
            date_str = datetime.fromtimestamp(int(ts), tz=IST_TIMEZONE).strftime("%Y-%m-%d")
            if date_str not in days:
                days[date_str] = {
                    "date": date_str,
                    "open": o_val,
                    "high": h_val,
                    "low": l_val,
                    "close": c_val,
                    "volume": v_val,
                }
            else:
                days[date_str]["high"] = max(days[date_str]["high"], h_val)
                days[date_str]["low"] = min(days[date_str]["low"], l_val)
                days[date_str]["close"] = c_val
                days[date_str]["volume"] = max(days[date_str]["volume"], v_val)
        return list(days.values())
    except Exception as exc:
        logger.debug("Groww monthly chart fetch failed for %s: %s", norm_sym, exc)
        return []


def _search_groww_companies(query: str, limit: int = 5) -> list[dict[str, Any]]:
    """Fallback company search via Groww public search API when Yahoo Search is rate-limited."""
    try:
        resp = requests.get(
            "https://groww.in/v1/api/search/v3/query/global/st_p_query",
            params={"page": 0, "query": query.strip(), "size": max(8, limit * 2), "web": "true"},
            headers=REQUEST_HEADERS,
            timeout=6,
        )
        if resp.status_code != 200:
            return []
        items = (resp.json().get("data") or {}).get("content") or []
        results: list[dict[str, Any]] = []
        seen: set[str] = set()
        for item in items:
            etype = str(item.get("entity_type") or "").strip().lower()
            if etype not in {"stocks", "etf"}:
                continue
            nse_code = str(item.get("nse_scrip_code") or "").strip().upper()
            bse_code = str(item.get("bse_scrip_code") or "").strip().upper()
            title = str(item.get("title") or "").strip()
            if nse_code:
                sym = f"{nse_code}.NS"
                exch = "NSE"
            elif bse_code:
                sym = f"{bse_code}.BO"
                exch = "BSE"
            else:
                continue
            if sym in seen:
                continue
            seen.add(sym)
            results.append(
                {
                    "symbol": sym,
                    "name": title or sym,
                    "exchange": exch,
                    "quote_type": "ETF" if etype == "etf" else "EQUITY",
                }
            )
            if len(results) >= limit:
                break
        return results
    except Exception as exc:
        logger.debug("Groww company search failed for %s: %s", query, exc)
        return []


def _probe_yfinance_has_data(symbol: str) -> bool:
    """Check quickly whether a symbol returns valid recent OHLCV rows."""
    res = _fetch_yahoo_chart_payload(symbol, range_str="5d", interval="1d")
    if res and _chart_payload_to_records(res):
        return True
    if symbol.strip().upper().endswith((".NS", ".BO")) and _fetch_groww_monthly_daily_records(symbol):
        return True
    try:
        hist = yf.Ticker(symbol).history(period="5d", interval="1d", auto_adjust=True)
        return hist is not None and not hist.empty and "Close" in hist.columns
    except Exception:
        return False


INDEX_ALIAS_MAP: dict[str, str] = {
    "SENSEX": "^BSESN",
    "BSESENSEX": "^BSESN",
    "BSE": "^BSESN",
    "NIFTY": "^NSEI",
    "NIFTY50": "^NSEI",
    "BANKNIFTY": "^NSEBANK",
    "NIFTYBANK": "^NSEBANK",
    "NASDAQ": "^IXIC",
    "IXIC": "^IXIC",
    "NASDAQ100": "^NDX",
    "NDX": "^NDX",
    "SP500": "^GSPC",
    "GSPC": "^GSPC",
}


def resolve_ticker(raw_symbol: str) -> str:
    """
    Resolve user-supplied ticker symbol, auto-detecting .NS for Indian equities and ^ symbols for major indices.
    """
    sym = (raw_symbol or "").strip().upper()
    if not sym:
        raise ValueError("Ticker symbol cannot be empty.")

    compact = sym.replace(" ", "").replace("-", "")
    if compact in INDEX_ALIAS_MAP:
        return INDEX_ALIAS_MAP[compact]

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


def format_price(value: float, symbol: str) -> str:
    """Format stock prices with currency or index values in points."""
    if (symbol or "").strip().startswith("^"):
        return f"{value:,.2f} pts"
    return f"{currency_symbol_for_ticker(symbol)} {value:,.2f}"


def fetch_stock_history(symbol: str, period: str = "1y") -> tuple[pd.DataFrame, str]:
    """
    Fetch historical OHLCV data via yfinance with DB TTL caching.

    Returns (DataFrame, cache_source).
    """
    norm_symbol = symbol.strip().upper()

    def _fetch() -> list[dict[str, Any]]:
        if period in {"5d", "1mo"} and norm_symbol.endswith(".BO"):
            groww_records = _fetch_groww_monthly_daily_records(norm_symbol)
            if groww_records:
                return groww_records[-5:] if period == "5d" else groww_records

        chart_res = _fetch_yahoo_chart_payload(norm_symbol, range_str=period, interval="1d")
        if chart_res:
            chart_records = _chart_payload_to_records(chart_res)
            if chart_records:
                return chart_records

        if period in {"5d", "1mo"} and norm_symbol.endswith(".NS"):
            groww_records = _fetch_groww_monthly_daily_records(norm_symbol)
            if groww_records:
                return groww_records[-5:] if period == "5d" else groww_records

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


POPULAR_COMPANY_FALLBACK: list[dict[str, str]] = [
    {"symbol": "^BSESN", "name": "BSE Sensex (S&P BSE SENSEX)", "exchange": "BSE", "quote_type": "INDEX"},
    {"symbol": "^NSEI", "name": "Nifty 50 (NSE)", "exchange": "NSE", "quote_type": "INDEX"},
    {"symbol": "^NSEBANK", "name": "Nifty Bank (NSE)", "exchange": "NSE", "quote_type": "INDEX"},
    {"symbol": "^IXIC", "name": "Nasdaq Composite", "exchange": "NASDAQ", "quote_type": "INDEX"},
    {"symbol": "^NDX", "name": "Nasdaq-100 Index", "exchange": "NASDAQ", "quote_type": "INDEX"},
    {"symbol": "^GSPC", "name": "S&P 500 Index", "exchange": "NYSE", "quote_type": "INDEX"},
    {"symbol": "TCS.NS", "name": "Tata Consultancy Services Limited", "exchange": "NSE", "quote_type": "EQUITY"},
    {"symbol": "TATASTEEL.NS", "name": "Tata Steel Limited", "exchange": "NSE", "quote_type": "EQUITY"},
    {"symbol": "TMPV.NS", "name": "Tata Motors Passenger Vehicles Limited", "exchange": "NSE", "quote_type": "EQUITY"},
    {"symbol": "TATAPOWER.NS", "name": "Tata Power Company Limited", "exchange": "NSE", "quote_type": "EQUITY"},
    {"symbol": "TITAN.NS", "name": "Titan Company Limited", "exchange": "NSE", "quote_type": "EQUITY"},
    {"symbol": "RELIANCE.NS", "name": "Reliance Industries Limited", "exchange": "NSE", "quote_type": "EQUITY"},
    {"symbol": "INFY.NS", "name": "Infosys Limited", "exchange": "NSE", "quote_type": "EQUITY"},
    {"symbol": "HDFCBANK.NS", "name": "HDFC Bank Limited", "exchange": "NSE", "quote_type": "EQUITY"},
    {"symbol": "ICICIBANK.NS", "name": "ICICI Bank Limited", "exchange": "NSE", "quote_type": "EQUITY"},
    {"symbol": "SBIN.NS", "name": "State Bank of India", "exchange": "NSE", "quote_type": "EQUITY"},
    {"symbol": "ITC.NS", "name": "ITC Limited", "exchange": "NSE", "quote_type": "EQUITY"},
    {"symbol": "WIPRO.NS", "name": "Wipro Limited", "exchange": "NSE", "quote_type": "EQUITY"},
    {"symbol": "BHARTIARTL.NS", "name": "Bharti Airtel Limited", "exchange": "NSE", "quote_type": "EQUITY"},
    {"symbol": "SUNPHARMA.NS", "name": "Sun Pharmaceutical Industries Limited", "exchange": "NSE", "quote_type": "EQUITY"},
    {"symbol": "MARUTI.NS", "name": "Maruti Suzuki India Limited", "exchange": "NSE", "quote_type": "EQUITY"},
    {"symbol": "LT.NS", "name": "Larsen & Toubro Limited", "exchange": "NSE", "quote_type": "EQUITY"},
    {"symbol": "ETERNAL.NS", "name": "Eternal Limited (Zomato)", "exchange": "NSE", "quote_type": "EQUITY"},
    {"symbol": "NVDA", "name": "NVIDIA Corporation", "exchange": "NASDAQ", "quote_type": "EQUITY"},
    {"symbol": "AAPL", "name": "Apple Inc.", "exchange": "NASDAQ", "quote_type": "EQUITY"},
    {"symbol": "MSFT", "name": "Microsoft Corporation", "exchange": "NASDAQ", "quote_type": "EQUITY"},
    {"symbol": "GOOGL", "name": "Alphabet Inc.", "exchange": "NASDAQ", "quote_type": "EQUITY"},
    {"symbol": "AMZN", "name": "Amazon.com, Inc.", "exchange": "NASDAQ", "quote_type": "EQUITY"},
    {"symbol": "TSLA", "name": "Tesla, Inc.", "exchange": "NASDAQ", "quote_type": "EQUITY"},
    {"symbol": "META", "name": "Meta Platforms, Inc.", "exchange": "NASDAQ", "quote_type": "EQUITY"},
    {"symbol": "GOLDBEES.NS", "name": "Nippon India ETF Gold BeES", "exchange": "NSE", "quote_type": "ETF"},
    {"symbol": "SILVERBEES.NS", "name": "Nippon India Silver ETF", "exchange": "NSE", "quote_type": "ETF"},
]

MAJOR_BENCHMARK_INDICES: list[tuple[str, str]] = [
    ("^BSESN", "BSE Sensex"),
    ("^NSEI", "Nifty 50"),
    ("^IXIC", "Nasdaq Composite"),
    ("^NDX", "Nasdaq-100"),
    ("^GSPC", "S&P 500"),
]


def _normalize_search_quotes(raw_quotes: list[dict[str, Any]], limit: int = 5) -> list[dict[str, Any]]:
    """Filter and rank quotes (benchmark indices, NSE .NS, US equities, BSE .BO)."""
    allowed_types = {"EQUITY", "ETF", "INDEX"}
    filtered: list[dict[str, Any]] = []

    for q in raw_quotes:
        if not isinstance(q, dict):
            continue
        qtype = str(q.get("quoteType") or "").upper()
        sym = str(q.get("symbol") or "").strip().upper()
        raw_name = q.get("longname") or q.get("shortname")
        if not sym or qtype not in allowed_types or not raw_name:
            continue
        if sym.startswith("0P"):
            continue
        filtered.append(q)

    def _priority(item: dict[str, Any]) -> tuple[int, float]:
        sym = str(item.get("symbol") or "").upper()
        qtype = str(item.get("quoteType") or "").upper()
        exch = str(item.get("exchange") or "").upper()
        score = float(item.get("score") or 0.0)
        if qtype == "INDEX" and sym.startswith("^"):
            return (0, -score)
        if sym.endswith(".NS"):
            return (1, -score)
        if exch in {"NMS", "NYQ", "NGM", "PCX", "ASE"} or ("." not in sym and not sym.startswith("^")):
            return (2, -score)
        if sym.endswith(".BO"):
            return (3, -score)
        return (4, -score)

    filtered.sort(key=_priority)

    results: list[dict[str, Any]] = []
    seen_syms: set[str] = set()
    for item in filtered:
        sym = str(item.get("symbol") or "").strip().upper()
        if sym in seen_syms:
            continue
        seen_syms.add(sym)
        name = str(item.get("longname") or item.get("shortname") or sym).strip()
        exch = str(item.get("exchDisp") or item.get("exchange") or "").strip()
        results.append(
            {
                "symbol": sym,
                "name": name,
                "exchange": exch,
                "quote_type": str(item.get("quoteType") or "EQUITY").upper(),
            }
        )
        if len(results) >= limit:
            break
    return results


def search_companies(query: str, limit: int = 5) -> tuple[list[dict[str, Any]], str]:
    """Search Indian & global companies/indices by name or symbol via Yahoo Finance Search with DB cache & fallback."""
    cleaned = (query or "").strip()
    if not cleaned:
        raise ValueError("Search query cannot be empty.")

    def _fetch() -> list[dict[str, Any]]:
        search_payload = _yahoo_http_get(
            "/v1/finance/search",
            {"q": cleaned, "quotesCount": max(10, limit * 3), "newsCount": 0},
        )
        raw_quotes = (search_payload or {}).get("quotes") or []
        parsed = _normalize_search_quotes(raw_quotes, limit=limit) if raw_quotes else []

        if not parsed:
            parsed = _search_groww_companies(cleaned, limit=limit)

        if not parsed:
            search_obj = yf.Search(cleaned, max_results=max(10, limit * 3), news_count=0)
            raw_quotes = getattr(search_obj, "quotes", None) or []
            parsed = _normalize_search_quotes(raw_quotes, limit=limit)

        if not parsed:
            raise ValueError(f"No matches returned for '{cleaned}'.")
        return parsed

    def _fallback() -> list[dict[str, Any]]:
        needle = cleaned.lower()
        hits = [
            dict(item)
            for item in POPULAR_COMPANY_FALLBACK
            if needle in item["name"].lower() or needle in item["symbol"].lower()
        ]
        if hits:
            return hits[:limit]
        sym = resolve_ticker(cleaned) if " " not in cleaned else f"{cleaned.upper()}.NS"
        return [{"symbol": sym, "name": sym, "exchange": "NSE", "quote_type": "EQUITY"}]

    return cached_fetch(
        cache_key=f"search:{cleaned.lower()}:{limit}",
        ttl_seconds=3600,
        fetcher=_fetch,
        fallback=_fallback,
    )


def fetch_company_quote_comparison(symbol: str, display_name: Optional[str] = None) -> dict[str, Any]:
    """
    Compute exact growth/loss points and past-day vs today fall/rise comparison for a symbol.
    """
    norm_sym = symbol.strip().upper()
    df, src = fetch_stock_history(norm_sym, period="1mo")
    if df.empty:
        raise ValueError(f"No market price history available for '{norm_sym}'.")

    today_row = df.iloc[-1]
    today_date = df.index[-1].strftime("%Y-%m-%d")
    today_open = round(float(today_row.get("Open", today_row["Close"])), 2)
    today_high = round(float(today_row.get("High", today_row["Close"])), 2)
    today_low = round(float(today_row.get("Low", today_row["Close"])), 2)
    today_close = round(float(today_row["Close"]), 2)

    meta_1d: Optional[dict[str, Any]] = None
    if len(df) >= 2:
        prev_has_ohlc = True
        prev_row = df.iloc[-2]
        prev_date = df.index[-2].strftime("%Y-%m-%d")
        prev_open = round(float(prev_row.get("Open", prev_row["Close"])), 2)
        prev_high = round(float(prev_row.get("High", prev_row["Close"])), 2)
        prev_low = round(float(prev_row.get("Low", prev_row["Close"])), 2)
        prev_close = round(float(prev_row["Close"]), 2)
    else:
        prev_has_ohlc = False
        prev_date = "Previous Trading Day"
        meta_prev: Optional[float] = None
        if src != "mock":
            meta_1d = _fetch_yahoo_1d_meta(norm_sym)
            meta_prev = meta_1d.get("previous_close")
        prev_close = round(float(meta_prev), 2) if meta_prev is not None else today_open
        prev_open = prev_close
        prev_high = prev_close
        prev_low = prev_close

    points_change = round(today_close - prev_close, 2)
    pct_change = round((points_change / prev_close) * 100.0, 2) if prev_close else 0.0
    gap_points = round(today_open - prev_close, 2)
    gap_pct = round((gap_points / prev_close) * 100.0, 2) if prev_close else 0.0
    intraday_points = round(today_close - today_open, 2)
    intraday_pct = round((intraday_points / today_open) * 100.0, 2) if today_open else 0.0

    prev_points_change: Optional[float] = None
    prev_pct_change: Optional[float] = None
    if len(df) >= 3:
        prev2_close = float(df.iloc[-3]["Close"])
        prev_points_change = round(prev_close - prev2_close, 2)
        prev_pct_change = round((prev_points_change / prev2_close) * 100.0, 2) if prev2_close else 0.0

    if prev_points_change is not None:
        if prev_points_change > 0 and points_change > 0:
            comparison_summary = "🚀 Continued Rise (Up both past day & today)"
        elif prev_points_change < 0 and points_change > 0:
            comparison_summary = "📈 Bullish Reversal (Fell past day, rose today)"
        elif prev_points_change > 0 and points_change < 0:
            comparison_summary = "📉 Pullback / Fall (Rose past day, fell today)"
        elif prev_points_change < 0 and points_change < 0:
            comparison_summary = "🔻 Continued Fall (Down both past day & today)"
        else:
            comparison_summary = "⚪ Flat / Consolidating"
    else:
        comparison_summary = (
            "📈 Gaining Today" if points_change > 0 else ("📉 Falling Today" if points_change < 0 else "⚪ Flat Today")
        )

    week_points_change: Optional[float] = None
    week_pct_change: Optional[float] = None
    if len(df) >= 6:
        base_5d = float(df.iloc[-6]["Close"])
        week_points_change = round(today_close - base_5d, 2)
        week_pct_change = round((week_points_change / base_5d) * 100.0, 2) if base_5d else 0.0

    if points_change > 0:
        status = "Growth"
    elif points_change < 0:
        status = "Loss"
    else:
        status = "Flat"

    name = display_name
    if not name:
        if src != "mock":
            if meta_1d is None:
                meta_1d = _fetch_yahoo_1d_meta(norm_sym)
            name = meta_1d.get("name")
        if not name:
            try:
                fund, _ = fetch_stock_fundamentals(norm_sym)
                name = fund.get("name") or norm_sym
            except Exception:
                name = norm_sym

    history_tail = df.tail(22)
    history: list[dict[str, Any]] = []
    for idx_ts, row in history_tail.iterrows():
        c_val = round(float(row["Close"]), 2)
        o_val = round(float(row.get("Open", c_val)), 2)
        h_val = round(float(row.get("High", max(o_val, c_val))), 2)
        l_val = round(float(row.get("Low", min(o_val, c_val))), 2)
        history.append(
            {
                "date": idx_ts.strftime("%Y-%m-%d"),
                "open": o_val,
                "high": h_val,
                "low": l_val,
                "close": c_val,
            }
        )
    if len(history) == 1 and prev_close:
        history.insert(
            0,
            {
                "date": prev_date,
                "open": prev_open,
                "high": prev_high,
                "low": prev_low,
                "close": prev_close,
            },
        )

    return {
        "symbol": norm_sym,
        "name": name,
        "currency": currency_symbol_for_ticker(norm_sym),
        "is_index": norm_sym.startswith("^"),
        "status": status,
        "today_date": today_date,
        "today_open": today_open,
        "today_high": today_high,
        "today_low": today_low,
        "today_close": today_close,
        "prev_has_ohlc": prev_has_ohlc,
        "prev_date": prev_date,
        "prev_open": prev_open,
        "prev_high": prev_high,
        "prev_low": prev_low,
        "prev_close": prev_close,
        "points_change": points_change,
        "pct_change": pct_change,
        "gap_points": gap_points,
        "gap_pct": gap_pct,
        "intraday_points": intraday_points,
        "intraday_pct": intraday_pct,
        "prev_points_change": prev_points_change,
        "prev_pct_change": prev_pct_change,
        "week_points_change": week_points_change,
        "week_pct_change": week_pct_change,
        "comparison_summary": comparison_summary,
        "history": history,
        "cache_source": src,
    }


def fetch_major_indices() -> list[dict[str, Any]]:
    """Fetch points growth/loss & past-day vs today comparison for BSE Sensex, Nifty 50, Nasdaq, and S&P 500."""
    results: list[dict[str, Any]] = []
    for symbol, label in MAJOR_BENCHMARK_INDICES:
        try:
            comp = fetch_company_quote_comparison(symbol, display_name=label)
            results.append(comp)
        except Exception as exc:
            logger.warning("Index fetch failed for %s: %s", symbol, exc)
    return results


def get_exchange_twin_symbol(symbol: str) -> Optional[str]:
    """Return the paired NSE/BSE symbol (.NS <-> .BO) for Indian stocks."""
    upper = (symbol or "").strip().upper()
    if upper.endswith(".NS"):
        return f"{upper[:-3]}.BO"
    if upper.endswith(".BO"):
        return f"{upper[:-3]}.NS"
    return None


def _base_equity_key(symbol: str) -> str:
    upper = (symbol or "").strip().upper()
    if upper.endswith((".NS", ".BO")):
        return upper[:-3]
    return upper


def _safe_quote_comparison(symbol: str, display_name: Optional[str] = None) -> Optional[dict[str, Any]]:
    try:
        return fetch_company_quote_comparison(symbol, display_name=display_name)
    except Exception as exc:
        logger.debug("Skipping quote comparison for %s: %s", symbol, exc)
        return None


def fetch_company_with_exchange_twin(symbol: str) -> dict[str, Any]:
    """Fetch quote comparison for `symbol` along with its paired NSE/BSE twin when available."""
    primary = fetch_company_quote_comparison(symbol)
    twin_sym = get_exchange_twin_symbol(primary["symbol"])
    twin_comp = _safe_quote_comparison(twin_sym, display_name=primary.get("name")) if twin_sym else None
    return {
        "primary": primary,
        "exchange_twin": twin_comp,
    }


def search_and_compare_companies(query: str, limit: int = 3) -> dict[str, Any]:
    """Search companies matching `query` and pair both NSE (.NS) and BSE (.BO) data automatically."""
    from concurrent.futures import ThreadPoolExecutor

    candidates, search_src = search_companies(query, limit=max(6, limit * 2))

    # Group by company base so primary + other distinct companies each get their NSE/BSE twin
    distinct_items: list[dict[str, Any]] = []
    seen_bases: set[str] = set()
    for item in candidates:
        base = _base_equity_key(item["symbol"])
        if base in seen_bases:
            continue
        seen_bases.add(base)
        distinct_items.append(item)
        if len(distinct_items) >= limit:
            break

    primary_batch: list[tuple[str, Optional[str]]] = []
    secondary_batch: list[tuple[str, Optional[str]]] = []
    for idx, item in enumerate(distinct_items):
        sym = item["symbol"]
        name = item.get("name")
        target_batch = primary_batch if idx == 0 else secondary_batch
        target_batch.append((sym, name))
        twin_sym = get_exchange_twin_symbol(sym)
        if twin_sym:
            target_batch.append((twin_sym, name))

    fetched_map: dict[str, Optional[dict[str, Any]]] = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        for batch in (primary_batch, secondary_batch):
            if not batch:
                continue
            future_map = {
                pool.submit(_safe_quote_comparison, sym, name): sym
                for sym, name in batch
            }
            for future, sym in future_map.items():
                fetched_map[sym] = future.result()

    comparisons: list[dict[str, Any]] = []
    for item in distinct_items:
        sym = item["symbol"]
        comp = fetched_map.get(sym)
        twin_sym = get_exchange_twin_symbol(sym)
        twin_comp = fetched_map.get(twin_sym) if twin_sym else None

        fell_back_to_twin = False
        if comp is None and twin_comp is not None:
            comp = twin_comp
            twin_comp = None
            fell_back_to_twin = True

        if comp is not None:
            if fell_back_to_twin:
                comp["exchange"] = "BSE" if comp["symbol"].endswith(".BO") else ("NSE" if comp["symbol"].endswith(".NS") else item.get("exchange", ""))
            else:
                comp["exchange"] = item.get("exchange", "")
            comp["exchange_twin"] = twin_comp
            comparisons.append(comp)

    if not comparisons:
        raise ValueError(f"Could not load market prices for '{query}'.")

    primary = comparisons[0]
    return {
        "query": query.strip(),
        "primary": primary,
        "exchange_twin": primary.get("exchange_twin"),
        "matches": comparisons,
        "search_source": search_src,
    }

