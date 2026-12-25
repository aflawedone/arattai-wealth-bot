"""Quantitative technical engine: indicators, Ridge 15D forecast, signals, screener, trends & allocation."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.services.market_data import (
    currency_symbol_for_ticker,
    fetch_finnhub_news,
    fetch_stock_fundamentals,
    fetch_stock_history,
    fetch_us_stock_sentiment,
    resolve_ticker,
)

logger = logging.getLogger(__name__)

SECTOR_UNIVERSES: dict[str, list[str]] = {
    "IT": [
        "TCS.NS", "INFY.NS", "HCLTECH.NS", "WIPRO.NS", "TECHM.NS",
        "LTIM.NS", "PERSISTENT.NS", "COFORGE.NS", "MPHASIS.NS", "KPITTECH.NS",
    ],
    "US_TECH": [
        "NVDA", "MSFT", "AAPL", "GOOGL", "META",
        "AVGO", "AMD", "ORCL", "CRM", "ADBE",
    ],
    "BANKING": [
        "HDFCBANK.NS", "ICICIBANK.NS", "SBIN.NS", "KOTAKBANK.NS",
        "AXISBANK.NS", "BAJFINANCE.NS", "BANKBARODA.NS", "INDUSINDBK.NS",
    ],
    "PHARMA": [
        "SUNPHARMA.NS", "CIPLA.NS", "DRREDDY.NS", "DIVISLAB.NS",
        "APOLLOHOSP.NS", "LUPIN.NS", "TORNTPHARM.NS", "ALKEM.NS",
    ],
    "AUTO": [
        "M&M.NS", "MARUTI.NS", "TATAMOTORS.NS", "BAJAJ-AUTO.NS",
        "EICHERMOT.NS", "HEROMOTOCO.NS", "TVSMOTOR.NS", "BHARATFORG.NS",
    ],
    "FMCG": [
        "ITC.NS", "HINDUNILVR.NS", "NESTLEIND.NS", "BRITANNIA.NS",
        "TATACONSUM.NS", "GODREJCP.NS", "MARICO.NS", "COLPAL.NS",
    ],
    "ENERGY": [
        "RELIANCE.NS", "NTPC.NS", "POWERGRID.NS", "COALINDIA.NS",
        "ONGC.NS", "TATAPOWER.NS", "BPCL.NS",
    ],
    "METALS": [
        "TATASTEEL.NS", "JSWSTEEL.NS", "HINDALCO.NS", "VEDL.NS",
        "NMDC.NS", "JINDALSTEL.NS",
    ],
}

SECTOR_ALIASES: dict[str, str] = {
    "IT": "IT",
    "INDIA_IT": "IT",
    "TECH": "IT",
    "SOFTWARE": "IT",
    "US_TECH": "US_TECH",
    "USTECH": "US_TECH",
    "AI": "US_TECH",
    "SEMIS": "US_TECH",
    "NASDAQ": "US_TECH",
    "BANK": "BANKING",
    "BANKS": "BANKING",
    "BANKING": "BANKING",
    "FINANCE": "BANKING",
    "BFSI": "BANKING",
    "PHARMA": "PHARMA",
    "HEALTHCARE": "PHARMA",
    "AUTO": "AUTO",
    "EV": "AUTO",
    "FMCG": "FMCG",
    "CONSUMER": "FMCG",
    "ENERGY": "ENERGY",
    "POWER": "ENERGY",
    "OIL": "ENERGY",
    "METALS": "METALS",
    "STEEL": "METALS",
}

MACRO_TREND_ETFS: list[tuple[str, str]] = [
    ("SOXX", "Global Semiconductors"),
    ("XLK", "US Technology"),
    ("ICLN", "Global Clean Energy"),
    ("^CNXIT", "India Nifty IT"),
    ("^CNXPHARMA", "India Nifty Pharma"),
    ("^CNXAUTO", "India Nifty Auto"),
    ("^NSEBANK", "India Nifty Bank"),
]

ALLOCATION_PROFILES: dict[str, list[dict[str, Any]]] = {
    "low": [
        {"label": "Equities (Nifty 50 / Bluechip)", "pct": 30.0},
        {"label": "Gold & Silver ETFs (GOLDBEES/SILVERBEES)", "pct": 15.0},
        {"label": "FD / RD / RBI Floating Rate Bonds", "pct": 55.0},
    ],
    "moderate": [
        {"label": "Equities (Flexi-Cap / Quality Stocks)", "pct": 60.0},
        {"label": "Gold & Silver ETFs (GOLDBEES/SILVERBEES)", "pct": 15.0},
        {"label": "FD / RD / RBI Floating Rate Bonds", "pct": 25.0},
    ],
    "high": [
        {"label": "Equities (Growth / Mid-Small / US Tech)", "pct": 80.0},
        {"label": "Gold & Silver ETFs (GOLDBEES/SILVERBEES)", "pct": 10.0},
        {"label": "FD / RD / RBI Floating Rate Bonds", "pct": 10.0},
    ],
}


def compute_rsi_wilder(closes: pd.Series, period: int = 14) -> pd.Series:
    """Compute Wilder's smoothed RSI(14)."""
    delta = closes.diff()
    gains = delta.clip(lower=0.0)
    losses = (-delta).clip(lower=0.0)
    avg_gain = gains.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = losses.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    # When avg_loss == 0 and avg_gain > 0, RSI is 100; when both 0, RSI is 50
    rsi = rsi.where(avg_loss != 0.0, np.where(avg_gain > 0.0, 100.0, 50.0))
    return rsi.fillna(50.0)


def compute_technical_indicators(df: pd.DataFrame) -> dict[str, Any]:
    """Compute RSI(14), MACD(12,26,9), 20-DMA, 50-DMA, 200-DMA, and support/resistance."""
    closes = df["Close"].astype(float)
    highs = df["High"].astype(float) if "High" in df.columns else closes
    lows = df["Low"].astype(float) if "Low" in df.columns else closes

    dma_20 = closes.rolling(window=20, min_periods=5).mean()
    dma_50 = closes.rolling(window=50, min_periods=10).mean()
    dma_200 = closes.rolling(window=200, min_periods=50).mean() if len(closes) >= 50 else pd.Series(np.nan, index=closes.index)

    rsi_14 = compute_rsi_wilder(closes, period=14)

    ema_12 = closes.ewm(span=12, adjust=False).mean()
    ema_26 = closes.ewm(span=26, adjust=False).mean()
    macd = ema_12 - ema_26
    macd_signal = macd.ewm(span=9, adjust=False).mean()
    macd_hist = macd - macd_signal

    recent_window = min(30, len(closes))
    support = float(lows.iloc[-recent_window:].min())
    resistance = float(highs.iloc[-recent_window:].max())

    return {
        "dma_20_series": dma_20,
        "dma_50_series": dma_50,
        "dma_200_series": dma_200,
        "rsi_series": rsi_14,
        "current_price": round(float(closes.iloc[-1]), 2),
        "dma_20": round(float(dma_20.iloc[-1]), 2) if pd.notna(dma_20.iloc[-1]) else round(float(closes.iloc[-1]), 2),
        "dma_50": round(float(dma_50.iloc[-1]), 2) if pd.notna(dma_50.iloc[-1]) else round(float(closes.iloc[-1]), 2),
        "dma_200": round(float(dma_200.iloc[-1]), 2) if pd.notna(dma_200.iloc[-1]) else None,
        "rsi_14": round(float(rsi_14.iloc[-1]), 2),
        "macd": round(float(macd.iloc[-1]), 3),
        "macd_signal": round(float(macd_signal.iloc[-1]), 3),
        "macd_hist": round(float(macd_hist.iloc[-1]), 3),
        "support": round(support, 2),
        "resistance": round(resistance, 2),
    }


def _next_business_dates(start_date: datetime, count: int) -> list[datetime]:
    """Generate next `count` weekday dates strictly after `start_date`."""
    dates: list[datetime] = []
    cursor = start_date
    while len(dates) < count:
        cursor = cursor + timedelta(days=1)
        if cursor.weekday() < 5:
            dates.append(cursor)
    return dates


def forecast_ridge_15d(df: pd.DataFrame, horizon: int = 15) -> tuple[list[datetime], list[float]]:
    """
    Fit direct-horizon Ridge Regression models on engineered technical features to forecast 15 trading days.

    Predicts cumulative log-returns clamped to realistic volatility envelopes.
    """
    closes = df["Close"].astype(float)
    last_date = df.index[-1].to_pydatetime() if hasattr(df.index[-1], "to_pydatetime") else pd.Timestamp(df.index[-1]).to_pydatetime()
    future_dates = _next_business_dates(last_date, horizon)
    current_price = float(closes.iloc[-1])

    if len(closes) < 60:
        # Smooth conservative fallback drift when history is too short
        drift = float(closes.pct_change().dropna().mean() or 0.0)
        drift = float(np.clip(drift, -0.005, 0.005))
        preds = [round(current_price * ((1.0 + drift) ** h), 2) for h in range(1, horizon + 1)]
        return future_dates, preds

    dma_20 = closes.rolling(20).mean()
    dma_50 = closes.rolling(50).mean()
    rsi = compute_rsi_wilder(closes, 14) / 100.0
    vol_20 = closes.pct_change().rolling(20).std().fillna(0.015)

    features = pd.DataFrame(
        {
            "ret_1": closes.pct_change(1),
            "ret_5": closes.pct_change(5),
            "ret_10": closes.pct_change(10),
            "ret_20": closes.pct_change(20),
            "dist_dma20": (closes / dma_20) - 1.0,
            "dist_dma50": (closes / dma_50) - 1.0,
            "rsi": rsi,
            "vol_20": vol_20,
        },
        index=closes.index,
    )

    latest_vol = float(np.clip(vol_20.iloc[-1], 0.005, 0.06))
    latest_x = features.iloc[[-1]].ffill().fillna(0.0).to_numpy(dtype=float)

    forecast_prices: list[float] = []
    for h in range(1, horizon + 1):
        target = np.log(closes.shift(-h) / closes)
        dataset = features.copy()
        dataset["target"] = target
        dataset = dataset.dropna()

        if len(dataset) < 25:
            pred_log_ret = 0.0
        else:
            X = dataset.drop(columns=["target"]).to_numpy(dtype=float)
            y = dataset["target"].to_numpy(dtype=float)
            model = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("ridge", Ridge(alpha=50.0)),
                ]
            )
            model.fit(X, y)
            pred_log_ret = float(model.predict(latest_x)[0])

        max_bound = max(0.02, min(0.25, 2.2 * latest_vol * np.sqrt(h)))
        clamped_log_ret = float(np.clip(pred_log_ret, -max_bound, max_bound))
        forecast_prices.append(round(current_price * float(np.exp(clamped_log_ret)), 2))

    return future_dates, forecast_prices


def generate_signal(
    current_price: float,
    target_15d: float,
    rsi_14: float,
    macd: float,
    macd_signal: float,
    dma_20: float,
    dma_50: float,
) -> str:
    """Combine ML forecast upside + trend + momentum into Buy / Accumulate / Hold / Sell."""
    upside_pct = ((target_15d - current_price) / current_price * 100.0) if current_price > 0 else 0.0
    score = 0

    if upside_pct >= 3.0:
        score += 2
    elif upside_pct >= 0.8:
        score += 1
    elif upside_pct <= -3.0:
        score -= 2
    elif upside_pct <= -0.8:
        score -= 1

    if current_price > dma_20 > dma_50:
        score += 2
    elif current_price > dma_20 or current_price > dma_50:
        score += 1
    elif current_price < dma_20 < dma_50:
        score -= 2

    if macd > macd_signal:
        score += 1
    else:
        score -= 1

    if rsi_14 < 35:
        score += 1  # oversold mean-reversion upside
    elif rsi_14 > 75:
        score -= 1  # overbought caution

    if score >= 3:
        return "Buy"
    if score >= 1:
        return "Accumulate"
    if score <= -2:
        return "Sell"
    return "Hold"


def analyze_stock(raw_symbol: str) -> dict[str, Any]:
    """Run full technical, fundamental, sentiment, and 15-day Ridge ML analysis for /predict."""
    symbol = resolve_ticker(raw_symbol)
    df, hist_source = fetch_stock_history(symbol, period="1y")
    fundamentals, fund_source = fetch_stock_fundamentals(symbol)

    indicators = compute_technical_indicators(df)
    forecast_dates, forecast_prices = forecast_ridge_15d(df, horizon=15)
    target_15d = forecast_prices[-1]
    current_price = indicators["current_price"]
    upside_pct = round(((target_15d - current_price) / current_price) * 100.0, 2) if current_price else 0.0

    signal = generate_signal(
        current_price=current_price,
        target_15d=target_15d,
        rsi_14=indicators["rsi_14"],
        macd=indicators["macd"],
        macd_signal=indicators["macd_signal"],
        dma_20=indicators["dma_20"],
        dma_50=indicators["dma_50"],
    )

    sentiment = fetch_us_stock_sentiment(symbol)
    currency = fundamentals.get("currency") or currency_symbol_for_ticker(symbol)

    return {
        "symbol": symbol,
        "name": fundamentals.get("name", symbol),
        "currency": currency,
        "current_price": current_price,
        "target_15d": target_15d,
        "upside_pct": upside_pct,
        "signal": signal,
        "rsi_14": indicators["rsi_14"],
        "macd": indicators["macd"],
        "macd_signal": indicators["macd_signal"],
        "dma_20": indicators["dma_20"],
        "dma_50": indicators["dma_50"],
        "dma_200": indicators["dma_200"],
        "support": indicators["support"],
        "resistance": indicators["resistance"],
        "pe_ratio": fundamentals.get("pe_ratio"),
        "roe_pct": fundamentals.get("roe_pct"),
        "debt_to_equity_ratio": fundamentals.get("debt_to_equity_ratio"),
        "sentiment": sentiment,
        "cache_source": f"{hist_source}/{fund_source}",
        "chart_data": {
            "dates": df.index.to_pydatetime().tolist(),
            "closes": df["Close"].astype(float).tolist(),
            "dma_20": indicators["dma_20_series"].tolist(),
            "dma_50": indicators["dma_50_series"].tolist(),
            "forecast_dates": forecast_dates,
            "forecast_prices": forecast_prices,
        },
    }


def filter_and_rank_fundamentals(stocks: list[dict[str, Any]], top_n: int = 3) -> dict[str, Any]:
    """
    Screen fundamental dicts for ROE > 15%, Debt/Equity < 1.0, and positive EPS growth; rank top 3.
    """
    strict_matches: list[dict[str, Any]] = []
    near_matches: list[dict[str, Any]] = []

    for item in stocks:
        roe = item.get("roe_pct")
        de = item.get("debt_to_equity_ratio")
        eps_g = item.get("eps_growth_pct")
        pe = item.get("pe_ratio")

        # Scoring quality (higher is better)
        score = 0.0
        if roe is not None:
            score += min(roe, 60.0) * 1.2
        if eps_g is not None:
            score += min(max(eps_g, -20.0), 60.0) * 0.8
        if de is not None:
            score += max(0.0, (1.5 - de)) * 15.0
        if pe is not None and 5.0 <= pe <= 45.0:
            score += 10.0

        enriched = {**item, "quality_score": round(score, 2)}
        passes_roe = roe is not None and roe > 15.0
        passes_de = de is not None and de < 1.0
        passes_eps = eps_g is not None and eps_g > 0.0

        if passes_roe and passes_de and passes_eps:
            strict_matches.append(enriched)
        elif passes_roe and (de is None or de < 1.5):
            near_matches.append(enriched)

    strict_matches.sort(key=lambda x: x["quality_score"], reverse=True)
    near_matches.sort(key=lambda x: x["quality_score"], reverse=True)

    selected = strict_matches[:top_n]
    strict_only = len(strict_matches) >= top_n
    if len(selected) < top_n:
        needed = top_n - len(selected)
        selected.extend(near_matches[:needed])

    return {
        "top_picks": selected,
        "strict_count": len(strict_matches),
        "strict_criteria_met_for_all": strict_only and len(selected) > 0,
    }


def screen_sector(raw_sector: str) -> dict[str, Any]:
    """Screen top stocks in a sector for ROE > 15%, Debt/Equity < 1.0, and positive EPS growth."""
    key = (raw_sector or "").strip().upper().replace("-", "_").replace(" ", "_")
    canonical_sector = SECTOR_ALIASES.get(key)
    if not canonical_sector:
        supported = ", ".join(sorted(SECTOR_UNIVERSES.keys()))
        raise ValueError(f"Unknown sector '{raw_sector}'. Supported sectors: {supported}")

    tickers = SECTOR_UNIVERSES[canonical_sector]
    candidates: list[dict[str, Any]] = []
    for sym in tickers:
        try:
            fund, _ = fetch_stock_fundamentals(sym)
            if fund.get("current_price") is not None or fund.get("roe_pct") is not None:
                candidates.append(fund)
        except Exception as exc:
            logger.debug("Skipping %s during sector screen: %s", sym, exc)

    ranked = filter_and_rank_fundamentals(candidates, top_n=3)
    return {
        "sector": canonical_sector,
        "screened_count": len(candidates),
        **ranked,
    }


def analyze_macro_trends() -> dict[str, Any]:
    """Compare 30D & 90D momentum across global and Indian sector ETFs/indices."""
    rows: list[dict[str, Any]] = []
    for symbol, label in MACRO_TREND_ETFS:
        try:
            df, _ = fetch_stock_history(symbol, period="6mo")
            closes = df["Close"].astype(float)
            if len(closes) < 5:
                continue
            curr = float(closes.iloc[-1])
            idx_30d = max(0, len(closes) - 22)
            idx_90d = max(0, len(closes) - 64)
            base_30d = float(closes.iloc[idx_30d])
            base_90d = float(closes.iloc[idx_90d])

            ret_30d = round(((curr - base_30d) / base_30d) * 100.0, 2) if base_30d else 0.0
            ret_90d = round(((curr - base_90d) / base_90d) * 100.0, 2) if base_90d else 0.0
            dma_50 = float(closes.rolling(min(50, len(closes))).mean().iloc[-1])
            above_50dma = curr >= dma_50
            momentum_score = round(0.6 * ret_30d + 0.4 * ret_90d + (1.5 if above_50dma else -1.5), 2)

            rows.append(
                {
                    "symbol": symbol,
                    "label": label,
                    "price": round(curr, 2),
                    "currency": currency_symbol_for_ticker(symbol),
                    "ret_30d_pct": ret_30d,
                    "ret_90d_pct": ret_90d,
                    "above_50dma": above_50dma,
                    "momentum_score": momentum_score,
                }
            )
        except Exception as exc:
            logger.warning("Trend fetch failed for %s: %s", symbol, exc)

    rows.sort(key=lambda x: x["momentum_score"], reverse=True)
    news, _ = fetch_finnhub_news(category="general", limit=3)

    return {
        "ranked_sectors": rows,
        "top_sector": rows[0] if rows else None,
        "macro_news": news,
    }


def build_allocation_plan(amount: float, risk: str) -> dict[str, Any]:
    """Build asset allocation split across Equities, Gold/Silver ETFs, and FD/RD/RBI Bonds."""
    if amount <= 0:
        raise ValueError("Amount must be greater than 0.")
    norm_risk = (risk or "").strip().lower()
    if norm_risk not in ALLOCATION_PROFILES:
        raise ValueError("Risk profile must be one of: low, moderate, high.")

    buckets = []
    for item in ALLOCATION_PROFILES[norm_risk]:
        rupee_amt = round(amount * (item["pct"] / 100.0), 2)
        buckets.append(
            {
                "label": item["label"],
                "pct": item["pct"],
                "amount": rupee_amt,
            }
        )

    return {
        "amount": round(amount, 2),
        "risk": norm_risk,
        "allocations": buckets,
    }
