"""Unit and integration tests for quant_engine, market_data, ipo_service, database cache, handlers, and FastAPI."""

from __future__ import annotations

import asyncio
from datetime import date, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app import database, handlers, main
from app.services.ipo_service import score_ipo
from app.services.market_data import _parse_ratescan_payload, calculate_rd_maturity
from app.services.quant_engine import (
    build_allocation_plan,
    compute_technical_indicators,
    filter_and_rank_fundamentals,
    forecast_ridge_15d,
    generate_signal,
)


def _make_synthetic_ohlcv(days: int = 180) -> pd.DataFrame:
    dates = pd.bdate_range(end=datetime(2026, 12, 24), periods=days)
    rng = np.random.default_rng(42)
    returns = rng.normal(0.001, 0.012, size=days)
    closes = 1000.0 * np.cumprod(1.0 + returns)
    return pd.DataFrame(
        {
            "Open": closes * 0.995,
            "High": closes * 1.01,
            "Low": closes * 0.99,
            "Close": closes,
            "Volume": np.full(days, 100_000.0),
        },
        index=dates,
    )


def test_quant_indicators_and_ridge_forecast():
    df = _make_synthetic_ohlcv(180)
    ind = compute_technical_indicators(df)
    assert 0.0 <= ind["rsi_14"] <= 100.0
    assert ind["support"] <= ind["resistance"]
    assert ind["dma_20"] > 0 and ind["dma_50"] > 0

    fc_dates, fc_prices = forecast_ridge_15d(df, horizon=15)
    assert len(fc_dates) == 15
    assert len(fc_prices) == 15
    assert all(p > 0 for p in fc_prices)

    sig = generate_signal(
        current_price=100.0,
        target_15d=106.0,
        rsi_14=55.0,
        macd=1.2,
        macd_signal=0.8,
        dma_20=98.0,
        dma_50=94.0,
    )
    assert sig == "Buy"


def test_fundamental_screener_ranking():
    stocks = [
        {"symbol": "A.NS", "name": "Alpha", "roe_pct": 28.0, "debt_to_equity_ratio": 0.1, "eps_growth_pct": 18.0, "pe_ratio": 24.0},
        {"symbol": "B.NS", "name": "Beta", "roe_pct": 12.0, "debt_to_equity_ratio": 0.2, "eps_growth_pct": 15.0, "pe_ratio": 20.0},
        {"symbol": "C.NS", "name": "Gamma", "roe_pct": 22.0, "debt_to_equity_ratio": 1.8, "eps_growth_pct": 20.0, "pe_ratio": 18.0},
        {"symbol": "D.NS", "name": "Delta", "roe_pct": 19.0, "debt_to_equity_ratio": 0.4, "eps_growth_pct": 10.0, "pe_ratio": 22.0},
    ]
    res = filter_and_rank_fundamentals(stocks, top_n=3)
    assert res["strict_count"] == 2
    assert [p["symbol"] for p in res["top_picks"][:2]] == ["A.NS", "D.NS"]


def test_allocation_plan_profiles():
    plan = build_allocation_plan(100000, "moderate")
    assert plan["amount"] == 100000.0
    assert sum(b["pct"] for b in plan["allocations"]) == 100.0
    assert sum(b["amount"] for b in plan["allocations"]) == 100000.0

    with pytest.raises(ValueError):
        build_allocation_plan(100000, "ultra_yolo")


def test_rd_quarterly_compounding_and_ratescan_parser():
    rd = calculate_rd_maturity(monthly_deposit=10_000.0, annual_rate_pct=7.2, months=12)
    assert rd["total_deposited"] == 120_000.0
    assert 124_400.0 < rd["maturity_amount"] < 125_200.0

    parsed = _parse_ratescan_payload(
        {"data": [{"bank": "SBI", "rate": "6.80%", "tenure": "2Y"}, {"bank": "Union", "rate": 7.3, "tenure": "399D"}]}
    )
    assert parsed[0]["bank"] == "Union"
    assert parsed[0]["rate_pct"] == 7.3

    parsed_v1 = _parse_ratescan_payload(
        {"results": [{"bankName": "Punjab & Sind Bank", "ratePercent": 7.1, "tenure": {"label": "400 days"}}]}
    )
    assert parsed_v1[0]["bank"] == "Punjab & Sind Bank"
    assert parsed_v1[0]["tenure"] == "400 days"


def test_ipo_scoring_logic():
    strong = score_ipo(
        {
            "name": "Test Tech Ltd",
            "qib_subscription": "25.4x",
            "fresh_issue_pct": 80,
            "pe_ratio": 22,
            "peer_pe": 30,
        }
    )
    assert strong["verdict"] == "Strong Subscribe"

    weak = score_ipo(
        {
            "name": "Exit Co",
            "qib_subscription": 1.2,
            "fresh_issue_pct": 10,
            "pe_ratio": 60,
            "peer_pe": 30,
        }
    )
    assert weak["verdict"] == "Avoid / Wait"


def test_db_ttl_cache_and_stale_fallback(isolated_db):
    calls = {"count": 0}

    def live_fn():
        calls["count"] += 1
        return {"price": 1525.5}

    val1, src1 = database.cached_fetch("stock:INFY.NS", ttl_seconds=300, fetcher=live_fn)
    val2, src2 = database.cached_fetch("stock:INFY.NS", ttl_seconds=300, fetcher=live_fn)
    assert val1 == val2 == {"price": 1525.5}
    assert src1 == "live"
    assert src2 == "cache"
    assert calls["count"] == 1

    # Force expiry and simulate API outage -> stale cache should serve cleanly
    with database.get_db() as db:
        entry = db.query(database.ApiCache).filter_by(cache_key="stock:INFY.NS").first()
        entry.expires_at = database._utcnow_naive() - timedelta(minutes=10)

    def failing_fn():
        raise ConnectionError("Rate limited")

    val3, src3 = database.cached_fetch("stock:INFY.NS", ttl_seconds=300, fetcher=failing_fn)
    assert val3 == {"price": 1525.5}
    assert src3 == "stale_cache"


def _make_update(user_id: int):
    status_msg = SimpleNamespace(edit_text=AsyncMock(), delete=AsyncMock())
    msg = SimpleNamespace(
        reply_text=AsyncMock(return_value=status_msg),
        reply_photo=AsyncMock(),
    )
    return SimpleNamespace(
        effective_user=SimpleNamespace(id=user_id),
        effective_message=msg,
    ), status_msg


def test_authorized_only_and_buy_portfolio_handlers(isolated_db, authorized_user, monkeypatch):
    # Unauthorized user must be rejected
    unauth_update, _ = _make_update(111111)
    ctx = SimpleNamespace(args=[])
    asyncio.run(handlers.start_command(unauth_update, ctx))
    assert "Access Restricted" in unauth_update.effective_message.reply_text.call_args.args[0]

    # Authorized user can run /start
    auth_update, _ = _make_update(authorized_user)
    asyncio.run(handlers.start_command(auth_update, ctx))
    assert "Arth-AI" in auth_update.effective_message.reply_text.call_args.args[0]

    # Authorized user logs a trade via /buy and checks /portfolio & /tax
    monkeypatch.setattr(handlers, "resolve_ticker", lambda s: "INFY.NS")
    monkeypatch.setattr(handlers, "fetch_live_price", lambda s: (1800.0, 1750.0, "mock"))

    buy_update, _ = _make_update(authorized_user)
    buy_ctx = SimpleNamespace(args=["INFY", "10", "1500", "2024-01-10"])
    asyncio.run(handlers.buy_command(buy_update, buy_ctx))
    assert "Trade Logged" in buy_update.effective_message.reply_text.call_args.args[0]

    port_update, status_msg = _make_update(authorized_user)
    asyncio.run(handlers.portfolio_command(port_update, SimpleNamespace(args=[])))
    port_text = status_msg.edit_text.call_args.args[0]
    assert "INFY.NS" in port_text
    assert "+3,000.00" in port_text

    tax_update, _ = _make_update(authorized_user)
    asyncio.run(handlers.tax_command(tax_update, SimpleNamespace(args=["INFY.NS"])))
    tax_text = tax_update.effective_message.reply_text.call_args.args[0]
    assert "INFY.NS" in tax_text
    assert "Net Take-Home Profit" in tax_text


def test_predict_allocate_rates_trends_screen_ipo_handlers(isolated_db, authorized_user, monkeypatch):
    # /predict
    df = _make_synthetic_ohlcv(120)
    monkeypatch.setattr(
        handlers,
        "analyze_stock",
        lambda ticker: {
            "symbol": "TCS.NS",
            "name": "Tata Consultancy Services",
            "currency": "Rs",
            "current_price": 4100.0,
            "target_15d": 4250.0,
            "upside_pct": 3.66,
            "signal": "Buy",
            "rsi_14": 54.2,
            "macd": 12.5,
            "macd_signal": 9.1,
            "dma_20": 4020.0,
            "dma_50": 3950.0,
            "dma_200": 3880.0,
            "support": 3910.0,
            "resistance": 4180.0,
            "pe_ratio": 28.5,
            "roe_pct": 51.2,
            "debt_to_equity_ratio": 0.08,
            "sentiment": {"sentiment": "N/A", "headlines": []},
            "chart_data": {
                "dates": df.index.to_pydatetime().tolist(),
                "closes": df["Close"].tolist(),
                "dma_20": df["Close"].rolling(20).mean().tolist(),
                "dma_50": df["Close"].rolling(50).mean().tolist(),
                "forecast_dates": [datetime(2026, 12, 25) + timedelta(days=i) for i in range(15)],
                "forecast_prices": [4100.0 + i * 10.0 for i in range(15)],
            },
        },
    )
    pred_update, pred_status = _make_update(authorized_user)
    asyncio.run(handlers.predict_command(pred_update, SimpleNamespace(args=["TCS"])))
    pred_update.effective_message.reply_photo.assert_awaited_once()
    assert "TCS.NS" in pred_update.effective_message.reply_photo.call_args.kwargs["caption"]
    pred_status.delete.assert_awaited_once()

    # /allocate
    alloc_update, _ = _make_update(authorized_user)
    asyncio.run(handlers.allocate_command(alloc_update, SimpleNamespace(args=["100000", "moderate"])))
    alloc_update.effective_message.reply_photo.assert_awaited_once()
    assert "Moderate Risk" in alloc_update.effective_message.reply_photo.call_args.kwargs["caption"]

    # /rates
    monkeypatch.setattr(
        handlers,
        "fetch_gold_silver_rates",
        lambda: {
            "goldbees_price": 62.5,
            "goldbees_change_pct": 0.8,
            "silverbees_price": 88.2,
            "silverbees_change_pct": 1.1,
            "spot_xau_usd": 2650.0,
            "spot_xag_usd": 31.2,
        },
    )
    monkeypatch.setattr(
        handlers,
        "fetch_psu_fd_rates",
        lambda: ([{"bank": "Union Bank of India", "rate_pct": 7.3, "senior_rate_pct": 7.8, "tenure": "399D"}], "cache"),
    )
    rates_update, rates_status = _make_update(authorized_user)
    asyncio.run(handlers.rates_command(rates_update, SimpleNamespace(args=[])))
    rates_text = rates_status.edit_text.call_args.args[0]
    assert "GOLDBEES.NS" in rates_text
    assert "Union Bank of India" in rates_text
    assert "RD Maturity Calculator" in rates_text

    # /trends
    monkeypatch.setattr(
        handlers,
        "analyze_macro_trends",
        lambda: {
            "ranked_sectors": [
                {
                    "symbol": "SOXX",
                    "label": "Global Semiconductors",
                    "ret_30d_pct": 6.4,
                    "ret_90d_pct": 14.2,
                    "above_50dma": True,
                    "momentum_score": 11.0,
                }
            ],
            "top_sector": {
                "symbol": "SOXX",
                "label": "Global Semiconductors",
                "ret_30d_pct": 6.4,
                "ret_90d_pct": 14.2,
            },
            "macro_news": [],
        },
    )
    trends_update, trends_status = _make_update(authorized_user)
    asyncio.run(handlers.trends_command(trends_update, SimpleNamespace(args=[])))
    assert "SOXX" in trends_status.edit_text.call_args.args[0]

    # /screen
    monkeypatch.setattr(
        handlers,
        "screen_sector",
        lambda s: {
            "sector": "IT",
            "strict_count": 1,
            "screened_count": 5,
            "strict_criteria_met_for_all": True,
            "top_picks": [
                {
                    "symbol": "TCS.NS",
                    "name": "TCS",
                    "currency": "Rs",
                    "current_price": 4100.0,
                    "roe_pct": 51.0,
                    "debt_to_equity_ratio": 0.08,
                    "eps_growth_pct": 9.5,
                    "pe_ratio": 28.0,
                }
            ],
        },
    )
    screen_update, screen_status = _make_update(authorized_user)
    asyncio.run(handlers.screen_command(screen_update, SimpleNamespace(args=["IT"])))
    assert "TCS.NS" in screen_status.edit_text.call_args.args[0]

    # /ipo
    monkeypatch.setattr(
        handlers,
        "fetch_active_ipos",
        lambda: ({"ipos": [], "feed_status": "Live NSE Public Feed"}, "live"),
    )
    ipo_update, ipo_status = _make_update(authorized_user)
    asyncio.run(handlers.ipo_command(ipo_update, SimpleNamespace(args=[])))
    assert "NSE Mainboard IPO Tracker" in ipo_status.edit_text.call_args.args[0]


def test_morning_briefing_stop_loss_and_target_alerts(isolated_db, monkeypatch):
    database.add_holding("TCS.NS", "equity", buy_price=4000.0, quantity=5.0, buy_date=date(2025, 1, 1))
    database.add_holding("INFY.NS", "equity", buy_price=1500.0, quantity=10.0, buy_date=date(2025, 1, 1))

    def mock_price(sym: str):
        prices = {
            "^NSEI": (24200.0, 24100.0, "mock"),
            "^BSESN": (80100.0, 79900.0, "mock"),
            "^GSPC": (6020.0, 6000.0, "mock"),
            "^IXIC": (19800.0, 19700.0, "mock"),
            "TCS.NS": (3600.0, 3700.0, "mock"),   # -10% => stop-loss alert
            "INFY.NS": (1800.0, 1750.0, "mock"),  # +20% => target alert
        }
        return prices.get(sym, (100.0, 100.0, "mock"))

    monkeypatch.setattr(main, "fetch_live_price", mock_price)
    monkeypatch.setattr(
        main,
        "fetch_gold_silver_rates",
        lambda: {"goldbees_price": 62.5, "silverbees_price": 88.2},
    )
    monkeypatch.setattr(main, "fetch_finnhub_news", lambda category="general", limit=2: ([], "unconfigured"))

    text = main.build_morning_briefing_text()
    assert "Stop-Loss Alert" in text and "TCS.NS" in text
    assert "Target Alert" in text and "INFY.NS" in text


def test_fastapi_health_root_and_webhook_guard(isolated_db):
    with TestClient(main.app) as client:
        r_root = client.get("/")
        assert r_root.status_code == 200
        assert r_root.json()["status"] == "running"
        assert client.head("/").status_code == 200

        r_health = client.get("/health")
        assert r_health.status_code == 200
        body = r_health.json()
        assert body["status"] == "ok"
        assert body["database"] == "connected"
        assert body["scheduler_running"] is True
        assert client.head("/health").status_code == 200

        # Without TELEGRAM_BOT_TOKEN configured, /webhook cleanly returns 503
        r_hook = client.post("/webhook", json={"update_id": 1})
        assert r_hook.status_code == 503


def test_webhook_secret_and_url_normalization():
    import re
    from app.config import _normalize_webhook_secret, _normalize_webhook_url

    # Base64 value with +, /, = (as generated by Render generateValue: true) gets hashed to Telegram-safe hex
    normalized = _normalize_webhook_secret("Abc+Def/Ghi123==")
    assert re.fullmatch(r"[A-Za-z0-9_-]{1,256}", normalized)
    assert normalized == _normalize_webhook_secret("Abc+Def/Ghi123==")

    # Already-valid token passes through untouched
    assert _normalize_webhook_secret("my_safe-secret_123") == "my_safe-secret_123"
    assert _normalize_webhook_secret("") == ""

    assert _normalize_webhook_url("arth-ai-wealth-bot.onrender.com/") == "https://arth-ai-wealth-bot.onrender.com"
    assert _normalize_webhook_url("", "https://fallback.onrender.com/") == "https://fallback.onrender.com"


def test_interactive_menu_examples_and_callbacks(isolated_db, authorized_user, monkeypatch):
    # /start hides "Database: Connected" banner and attaches interactive inline keyboard
    update, _ = _make_update(authorized_user)
    ctx = SimpleNamespace(args=[], user_data={})
    asyncio.run(handlers.start_command(update, ctx))
    start_text = update.effective_message.reply_text.call_args.args[0]
    assert "Database:" not in start_text
    assert "Connected (" not in start_text
    assert "/predict TCS" in start_text
    assert update.effective_message.reply_text.call_args.kwargs["reply_markup"] is not None

    # /predict without args gives examples + sets awaiting="predict" + quick buttons
    pred_help_update, _ = _make_update(authorized_user)
    pred_ctx = SimpleNamespace(args=[], user_data={})
    asyncio.run(handlers.predict_command(pred_help_update, pred_ctx))
    assert "How to use:" in pred_help_update.effective_message.reply_text.call_args.args[0]
    assert pred_ctx.user_data["awaiting"] == "predict"

    # CallbackQueryHandler rejects unauthorized users
    unauth_cb = SimpleNamespace(
        effective_user=SimpleNamespace(id=111111),
        effective_message=None,
        callback_query=SimpleNamespace(answer=AsyncMock(), data="cmd:trends", message=None),
    )
    asyncio.run(handlers.button_callback_handler(unauth_cb, SimpleNamespace(user_data={})))
    assert "Unauthorized" in unauth_cb.callback_query.answer.call_args.args[0]

    # CallbackQueryHandler runs tax sample preset cleanly
    cb_msg = SimpleNamespace(reply_text=AsyncMock(), reply_photo=AsyncMock())
    auth_cb = SimpleNamespace(
        effective_user=SimpleNamespace(id=authorized_user),
        effective_message=cb_msg,
        callback_query=SimpleNamespace(answer=AsyncMock(), data="run:tax:eq_ltcg", message=cb_msg),
    )
    asyncio.run(handlers.button_callback_handler(auth_cb, SimpleNamespace(user_data={})))
    auth_cb.callback_query.answer.assert_awaited_once()
    assert "Indian Liquidation Tax Calculator" in cb_msg.reply_text.call_args.args[0]

    # Guided text reply after prompt:allocate runs allocation directly
    monkeypatch.setattr(handlers, "_execute_allocate", AsyncMock())
    guided_update = SimpleNamespace(
        effective_user=SimpleNamespace(id=authorized_user),
        effective_message=SimpleNamespace(text="200000 high", reply_text=AsyncMock()),
    )
    guided_ctx = SimpleNamespace(user_data={"awaiting": "allocate"})
    asyncio.run(handlers.guided_text_handler(guided_update, guided_ctx))
    handlers._execute_allocate.assert_awaited_once()
    assert "awaiting" not in guided_ctx.user_data


def test_company_search_and_past_day_vs_today_comparison(isolated_db, authorized_user, monkeypatch):
    from app.services import market_data

    # 1. Ranking preserves both .NS and .BO (NSE ranked first) and filters non-equities
    raw_quotes = [
        {"symbol": "TCS.BO", "shortname": "TCS BSE", "quoteType": "EQUITY", "exchange": "BSE", "score": 25000},
        {"symbol": "TCS.NS", "shortname": "TCS NSE", "quoteType": "EQUITY", "exchange": "NSI", "score": 20000},
        {"symbol": "TCS-OPT", "shortname": "Noise", "quoteType": "OPTION", "exchange": "OPR", "score": 30000},
        {"symbol": "TATASTEEL.NS", "shortname": "Tata Steel", "quoteType": "EQUITY", "exchange": "NSI", "score": 19000},
    ]
    ranked = market_data._normalize_search_quotes(raw_quotes, limit=5)
    assert [r["symbol"] for r in ranked] == ["TCS.NS", "TATASTEEL.NS", "TCS.BO"]

    # 2. Past Day vs Today rise/fall comparison (Bullish Reversal: fell past day, rose today)
    dates = pd.bdate_range(end=datetime(2026, 12, 24), periods=7)
    df = pd.DataFrame(
        {
            "Open": [100.0, 102.0, 104.0, 105.0, 103.0, 100.0, 102.0],
            "High": [103.0, 104.0, 106.0, 106.0, 104.0, 101.0, 110.0],
            "Low": [99.0, 101.0, 103.0, 102.0, 99.0, 98.0, 101.0],
            "Close": [101.0, 103.0, 105.0, 103.0, 100.0, 99.0, 108.0],
            "Volume": [1000.0] * 7,
        },
        index=dates,
    )
    df_bse = df.copy()
    df_bse["Close"] = [100.5, 102.5, 104.5, 102.8, 99.8, 98.5, 107.2]

    def _mock_hist(sym, period="1mo"):
        return (df_bse if sym.endswith(".BO") else df), "mock"

    monkeypatch.setattr(market_data, "fetch_stock_history", _mock_hist)
    comp = market_data.fetch_company_quote_comparison("TCS.NS", display_name="Tata Consultancy Services")
    assert comp["status"] == "Growth"
    assert comp["points_change"] == 9.0     # 108.0 - 99.0
    assert comp["prev_points_change"] == -1.0  # 99.0 - 100.0
    assert "Bullish Reversal" in comp["comparison_summary"]

    # 3. search_and_compare_companies pairs NSE (.NS) and BSE (.BO) automatically
    monkeypatch.setattr(
        market_data,
        "search_companies",
        lambda q, limit=6: (
            [
                {"symbol": "RELIANCE.NS", "name": "Reliance Industries Limited", "exchange": "NSE", "quote_type": "EQUITY"},
                {"symbol": "RPOWER.NS", "name": "Reliance Power Limited", "exchange": "NSE", "quote_type": "EQUITY"},
            ],
            "mock",
        ),
    )
    paired = market_data.search_and_compare_companies("reliance", limit=3)
    assert paired["primary"]["symbol"] == "RELIANCE.NS"
    assert paired["exchange_twin"]["symbol"] == "RELIANCE.BO"
    assert paired["matches"][1]["symbol"] == "RPOWER.NS"
    assert paired["matches"][1]["exchange_twin"]["symbol"] == "RPOWER.BO"

    # 4. /search handler renders both RELIANCE.NS and RELIANCE.BO + other matched NSE/BSE twins
    monkeypatch.setattr(handlers, "search_and_compare_companies", lambda q, limit=3: paired)
    search_update, search_status = _make_update(authorized_user)
    asyncio.run(handlers.search_command(search_update, SimpleNamespace(args=["reliance"], user_data={})))
    search_text = search_status.edit_text.call_args.args[0]
    assert "RELIANCE.NS" in search_text and "RELIANCE.BO" in search_text
    assert "RPOWER.NS" in search_text and "RPOWER.BO" in search_text
    assert "NSE vs BSE Comparison" in search_text
    assert "Bullish Reversal" in search_text

    # Plain text without prior command triggers company search directly
    plain_update, plain_status = _make_update(authorized_user)
    plain_update.effective_message.text = "Reliance"
    asyncio.run(handlers.guided_text_handler(plain_update, SimpleNamespace(user_data={})))
    plain_text = plain_status.edit_text.call_args.args[0]
    assert "RELIANCE.NS" in plain_text and "RELIANCE.BO" in plain_text


def test_yahoo_chart_records_and_single_bar_bse_prev_close(isolated_db, monkeypatch):
    from app.services import market_data

    # 1. Chart payload parser converts Yahoo v8 timestamps using exchange gmtoffset & deduplicates by date
    sample_payload = {
        "meta": {"gmtoffset": 19800, "longName": "Reliance Industries Limited"},
        "timestamp": [1798083900, 1798108108],
        "indicators": {
            "quote": [
                {
                    "open": [1230.0, 1236.95],
                    "high": [1238.0, 1236.95],
                    "low": [1225.0, 1223.0],
                    "close": [1233.9, 1227.8],
                    "volume": [100000, 250000],
                }
            ],
            "adjclose": [{"adjclose": [1233.9, 1227.8]}],
        },
    }
    records = market_data._chart_payload_to_records(sample_payload)
    assert len(records) == 1
    assert records[0]["close"] == 1227.8

    # 2. Single-bar .BO series uses _fetch_yahoo_1d_meta previous_close instead of today_open
    one_bar_df = pd.DataFrame(
        {
            "Open": [1236.95],
            "High": [1236.95],
            "Low": [1223.0],
            "Close": [1227.8],
            "Volume": [250000.0],
        },
        index=[datetime(2026, 12, 24)],
    )
    monkeypatch.setattr(market_data, "fetch_stock_history", lambda sym, period="1mo": (one_bar_df, "live"))
    monkeypatch.setattr(
        market_data,
        "_fetch_yahoo_1d_meta",
        lambda sym: {"name": "Reliance Industries Limited", "previous_close": 1233.9, "regular_market_price": 1227.8},
    )
    bse_comp = market_data.fetch_company_quote_comparison("RELIANCE.BO")
    assert bse_comp["name"] == "Reliance Industries Limited"
    assert bse_comp["prev_has_ohlc"] is False
    assert bse_comp["prev_close"] == 1233.9
    assert bse_comp["points_change"] == -6.1
    assert bse_comp["pct_change"] == -0.49

    msg_text, _ = handlers._format_company_comparison_message(bse_comp)
    assert "Prev Close: <b>Rs 1,233.90</b>" in msg_text
    assert "Prev Range:" not in msg_text

    # 3. Groww hourly-to-daily IST aggregation produces multi-day BSE OHLCV bars cleanly
    class _FakeResp:
        def __init__(self, status_code, payload):
            self.status_code = status_code
            self._payload = payload

        def json(self):
            return self._payload

        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError("http error")

    def _mock_groww_get(url, **kwargs):
        if "search/v3/query" in url:
            return _FakeResp(
                200,
                {
                    "data": {
                        "content": [
                            {
                                "title": "Infosys",
                                "nse_scrip_code": "INFY",
                                "bse_scrip_code": "500209",
                                "entity_type": "Stocks",
                            }
                        ]
                    }
                },
            )
        return _FakeResp(
            200,
            {
                "candles": [
                    [1797997500, 1120.5, 1124.0, 1110.0, 1115.0, 100000],  # 2026-12-23 IST morning
                    [1798015500, 1115.0, 1118.0, 1100.3, 1104.5, 149285],  # 2026-12-23 IST close
                    [1798083900, 1106.0, 1109.65, 1085.0, 1090.0, 200000], # 2026-12-24 IST morning
                    [1798105500, 1090.0, 1092.0, 1079.6, 1082.0, 348890],  # 2026-12-24 IST close
                ]
            },
        )

    monkeypatch.setattr(market_data.requests, "get", _mock_groww_get)
    bse_rows = market_data._fetch_groww_monthly_daily_records("INFY.BO")
    assert len(bse_rows) == 2
    assert bse_rows[0]["open"] == 1120.5 and bse_rows[0]["close"] == 1104.5
    assert bse_rows[1]["open"] == 1106.0 and bse_rows[1]["close"] == 1082.0
    assert bse_rows[1]["high"] == 1109.65 and bse_rows[1]["low"] == 1079.6
    groww_hits = market_data._search_groww_companies("infosys", limit=3)
    assert groww_hits[0]["symbol"] == "INFY.NS"


def test_family_authorization_and_portfolio_isolation(isolated_db, authorized_user, monkeypatch):
    from app import config

    father_id = 2222222222
    sister_id = 3333333333
    stranger_id = 4444444444

    # Comma-separated env IDs parse cleanly
    monkeypatch.setenv("ALLOWED_TELEGRAM_USER_ID", f"{authorized_user},{father_id}")
    env_settings = config.Settings.from_env()
    assert env_settings.ALLOWED_TELEGRAM_USER_ID == authorized_user
    assert env_settings.get_env_allowed_user_ids() == {authorized_user, father_id}

    # Unauthorized user gets their own Telegram User ID printed cleanly
    unauth_update, _ = _make_update(sister_id)
    asyncio.run(handlers.start_command(unauth_update, SimpleNamespace(args=[], user_data={})))
    unauth_reply = unauth_update.effective_message.reply_text.call_args.args[0]
    assert str(sister_id) in unauth_reply
    assert f"/allow {sister_id}" in unauth_reply

    # Non-owner cannot run /allow
    non_owner_update, _ = _make_update(sister_id)
    asyncio.run(handlers.allow_command(non_owner_update, SimpleNamespace(args=[str(stranger_id)])))
    assert "Only the bot owner" in non_owner_update.effective_message.reply_text.call_args.args[0]

    # Owner authorizes Sister via /allow
    allow_update, _ = _make_update(authorized_user)
    asyncio.run(handlers.allow_command(allow_update, SimpleNamespace(args=[str(sister_id), "Sister"])))
    assert "Authorized" in allow_update.effective_message.reply_text.call_args.args[0]
    assert database.is_user_authorized(sister_id) is True
    assert database.is_user_authorized(stranger_id) is False

    # Sister can now run /start
    sister_start, _ = _make_update(sister_id)
    asyncio.run(handlers.start_command(sister_start, SimpleNamespace(args=[], user_data={})))
    assert "Arth-AI" in sister_start.effective_message.reply_text.call_args.args[0]

    # Portfolios are isolated per family member
    monkeypatch.setattr(handlers, "resolve_ticker", lambda s: "TCS.NS" if "TCS" in s.upper() else "INFY.NS")
    owner_buy, _ = _make_update(authorized_user)
    asyncio.run(handlers.buy_command(owner_buy, SimpleNamespace(args=["TCS", "5", "4000", "2025-01-01"], user_data={})))

    sister_buy, _ = _make_update(sister_id)
    asyncio.run(handlers.buy_command(sister_buy, SimpleNamespace(args=["INFY", "10", "1500", "2025-01-01"], user_data={})))

    owner_holdings = database.get_active_holdings(telegram_user_id=authorized_user)
    sister_holdings = database.get_active_holdings(telegram_user_id=sister_id)
    assert [h.symbol for h in owner_holdings] == ["TCS.NS"]
    assert [h.symbol for h in sister_holdings] == ["INFY.NS"]

    # Owner can view /users and revoke access
    users_update, _ = _make_update(authorized_user)
    asyncio.run(handlers.users_command(users_update, SimpleNamespace(args=[])))
    users_text = users_update.effective_message.reply_text.call_args.args[0]
    assert "Sister" in users_text and str(sister_id) in users_text

    revoke_update, _ = _make_update(authorized_user)
    asyncio.run(handlers.revoke_command(revoke_update, SimpleNamespace(args=[str(sister_id)])))
    assert database.is_user_authorized(sister_id) is False


def test_sensex_and_nasdaq_indices_and_search(isolated_db, authorized_user, monkeypatch):
    from app.services import market_data

    # Index aliases resolve without probing network
    assert market_data.resolve_ticker("Sensex") == "^BSESN"
    assert market_data.resolve_ticker("BSE Sensex") == "^BSESN"
    assert market_data.resolve_ticker("Nasdaq") == "^IXIC"
    assert market_data.format_price(82179.2, "^BSESN") == "82,179.20 pts"
    assert market_data.format_price(25187.15, "^IXIC") == "25,187.15 pts"

    # Benchmark index outranks unnamed/MF search noise
    sensex_quotes = [
        {"symbol": "0P00001G5J.BO", "shortname": "0P00001G5J.BO", "quoteType": "INDEX", "score": 21000},
        {"symbol": "^BSESN", "shortname": "S&P BSE SENSEX", "quoteType": "INDEX", "score": 20000},
        {"symbol": "SENSEXBEES.BO", "shortname": "NIPPON INDIA ETF SENSEX", "quoteType": "EQUITY", "score": 19000},
    ]
    nasdaq_quotes = [
        {"symbol": "QNDP", "shortname": None, "quoteType": "EQUITY", "score": 25000},
        {"symbol": "^IXIC", "shortname": "NASDAQ Composite", "quoteType": "INDEX", "score": 20000},
    ]
    assert market_data._normalize_search_quotes(sensex_quotes, limit=3)[0]["symbol"] == "^BSESN"
    assert market_data._normalize_search_quotes(nasdaq_quotes, limit=3)[0]["symbol"] == "^IXIC"

    # /indices handler formats BSE Sensex & Nasdaq cleanly
    sample_indices = [
        {
            "symbol": "^BSESN",
            "name": "BSE Sensex",
            "today_date": "2026-12-24",
            "today_close": 82179.2,
            "prev_close": 82965.33,
            "points_change": -786.13,
            "pct_change": -0.95,
            "prev_points_change": 133.77,
            "prev_pct_change": 0.16,
            "week_points_change": -1407.35,
            "week_pct_change": -1.68,
            "comparison_summary": "📉 Pullback / Fall (Rose past day, fell today)",
        },
        {
            "symbol": "^IXIC",
            "name": "Nasdaq Composite",
            "today_date": "2026-12-24",
            "today_close": 25187.15,
            "prev_close": 25028.96,
            "points_change": 158.19,
            "pct_change": 0.63,
            "prev_points_change": 282.98,
            "prev_pct_change": 1.14,
            "week_points_change": 766.97,
            "week_pct_change": 3.14,
            "comparison_summary": "🚀 Continued Rise (Up both past day & today)",
        },
    ]
    monkeypatch.setattr(handlers, "fetch_major_indices", lambda: sample_indices)
    idx_update, idx_status = _make_update(authorized_user)
    asyncio.run(handlers.indices_command(idx_update, SimpleNamespace(args=[], user_data={})))
    idx_text = idx_status.edit_text.call_args.args[0]
    assert "BSE Sensex" in idx_text and "82,179.20 pts" in idx_text
    assert "Nasdaq Composite" in idx_text and "25,187.15 pts" in idx_text


def test_daily_briefing_reliability_catchup_and_command(isolated_db, authorized_user, monkeypatch):
    from zoneinfo import ZoneInfo

    # 1. Atomic DB lock prevents duplicate briefings on the same date & release allows retry
    assert database.has_daily_briefing_sent("2027-01-02") is False
    assert database.try_claim_daily_briefing("2027-01-02") is True
    assert database.try_claim_daily_briefing("2027-01-02") is False
    assert database.has_daily_briefing_sent("2027-01-02") is True
    database.release_daily_briefing("2027-01-02")
    assert database.try_claim_daily_briefing("2027-01-02") is True

    # 2. Scheduler job is 7 days daily at 09:00 IST with 3600s misfire grace time
    with TestClient(main.app) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        assert "briefing_sent_today" in r_health.json()
        job = main.app.state.scheduler.get_job("daily_morning_briefing")
        assert job is not None
        assert job.misfire_grace_time == 3600
        assert "mon-fri" not in str(job.trigger)
        assert "hour='9', minute='0'" in str(job.trigger)

    # 3. Cold-sleep catch-up sends once when IST >= 09:00 and skips duplicates cleanly
    monkeypatch.setattr(main, "settings", SimpleNamespace(TELEGRAM_BOT_TOKEN="fake:token", TIMEZONE="Asia/Kolkata"))
    monkeypatch.setattr(main, "fetch_live_price", lambda sym: (25000.0, 24900.0, "mock"))
    monkeypatch.setattr(main, "fetch_gold_silver_rates", lambda: {"goldbees_price": 62.5, "silverbees_price": 88.2})
    monkeypatch.setattr(main, "fetch_finnhub_news", lambda category="general", limit=2: ([], "mock"))
    monkeypatch.setattr(main, "get_all_authorized_users", lambda: [{"user_id": authorized_user, "label": "Owner"}])

    fake_sat = datetime(2027, 1, 2, 10, 15, tzinfo=ZoneInfo("Asia/Kolkata"))

    class _FixedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return fake_sat if tz is not None else fake_sat.replace(tzinfo=None)

    monkeypatch.setattr(main, "datetime", _FixedDatetime)
    database.release_daily_briefing("2027-01-02")

    sent_msgs: list[tuple[int, str]] = []

    async def _fake_send_message(chat_id, text, parse_mode=None):
        sent_msgs.append((chat_id, text))

    fake_ptb = SimpleNamespace(bot=SimpleNamespace(send_message=_fake_send_message))
    app_state = SimpleNamespace(briefing_sent_date=None, briefing_lock=asyncio.Lock())

    assert asyncio.run(main.maybe_catchup_morning_briefing(fake_ptb, app_state=app_state)) is True
    assert len(sent_msgs) == 1
    assert sent_msgs[0][0] == authorized_user
    assert "Weekend Summary" in sent_msgs[0][1]
    assert asyncio.run(main.maybe_catchup_morning_briefing(fake_ptb, app_state=app_state)) is False
    assert asyncio.run(main.send_daily_morning_briefing(fake_ptb, app_state=app_state)) == 0
    assert len(sent_msgs) == 1

    # 4. /briefing command works on demand
    br_upd, br_status = _make_update(authorized_user)
    asyncio.run(handlers.briefing_command(br_upd, SimpleNamespace(args=[], user_data={})))
    assert "Daily Briefing" in br_status.edit_text.call_args.args[0]

