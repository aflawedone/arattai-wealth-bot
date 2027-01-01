"""Unit & integration tests for the Day-Trader engine, Fan Chart, DB state, alerts, and Telegram handlers."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app import database, handlers
from app.services import charts, day_trader


def _make_synthetic_sessions(
    *,
    spec: day_trader.MarketSpec,
    n_days: int = 25,
    base_price: float = 1200.0,
) -> dict[str, list[dict]]:
    sessions: dict[str, list[dict]] = {}
    start_date = datetime(2026, 11, 15, tzinfo=spec.tz)
    d = start_date
    built = 0
    while built < n_days:
        if d.weekday() < 5:
            d_str = d.date().isoformat()
            bars = []
            price = base_price + built * 2.0
            for k in range(spec.expected_5m_bars):
                bar_min = spec.open_min + k * 5
                # Opening range bars stay tight; post-OR bar 4 triggers breakout cleanly
                if k < 3:
                    o = price
                    h = price + 4.0
                    l = price - 3.0
                    c = price + 1.0
                elif k == 3:
                    o = price + 1.0
                    h = price + 8.0
                    l = price
                    c = price + 6.5  # closes cleanly above OR high (+4.0)
                else:
                    drift = 0.8 if (built % 2 == 0) else -0.6
                    o = price + 6.5 + (k - 4) * drift
                    h = o + 3.5
                    l = o - 2.5
                    c = o + drift
                bars.append(
                    {
                        "ts": int(d.replace(hour=bar_min // 60, minute=bar_min % 60).timestamp()),
                        "date": d_str,
                        "min": bar_min,
                        "close_min": bar_min + 5,
                        "time_label": f"{(bar_min + 5) // 60:02d}:{(bar_min + 5) % 60:02d} {spec.tz_label}",
                        "open": round(o, 2),
                        "high": round(h, 2),
                        "low": round(l, 2),
                        "close": round(c, 2),
                        "volume": 50000.0,
                    }
                )
            sessions[d_str] = bars
            built += 1
        d += timedelta(days=1)
    return sessions


def test_parse_5m_sessions_india_and_us_and_live_tick_filter():
    in_spec = day_trader.market_spec("RELIANCE.NS")
    assert in_spec.market == "IN" and in_spec.expected_5m_bars == 75 and in_spec.currency == "Rs"
    us_spec = day_trader.market_spec("TSLA")
    assert us_spec.market == "US" and us_spec.expected_5m_bars == 78 and us_spec.currency == "$"

    # Two valid 5m IST bars (09:15, 09:20) + one off-grid live tick (09:22:31)
    base_dt = datetime(2026, 12, 24, 9, 15, tzinfo=day_trader.IST_TZ)
    payload = {
        "timestamp": [
            int(base_dt.timestamp()),
            int((base_dt + timedelta(minutes=5)).timestamp()),
            int((base_dt + timedelta(minutes=7, seconds=31)).timestamp()),
        ],
        "indicators": {
            "quote": [
                {
                    "open": [1220.0, 1222.0, 1225.0],
                    "high": [1223.0, 1226.0, 1227.0],
                    "low": [1219.0, 1221.0, 1224.0],
                    "close": [1222.0, 1225.5, 1226.8],
                    "volume": [10000, 12000, 500],
                }
            ]
        },
    }
    parsed = day_trader.parse_yahoo_5m_sessions(payload, in_spec)
    assert list(parsed.keys()) == ["2026-12-24"]
    assert len(parsed["2026-12-24"]) == 2
    assert parsed["2026-12-24"][1]["time_label"] == "09:25 IST"


def test_daily_setup_scanner_rules():
    # 20D closing-high breakout
    closes_bo = [100.0 + i * 0.5 for i in range(25)]
    assert "breakout_20d" in day_trader.evaluate_daily_setups_from_closes(closes_bo)

    # Bull flag: strong prior surge followed by tight 5-day consolidation (>= 22 bars)
    closes_flag = [100.0] * 7 + [102, 105, 109, 113, 118, 122, 125, 127, 128, 130] + [129.0, 130.0, 129.5, 130.2, 130.1]
    assert "bull_flag" in day_trader.evaluate_daily_setups_from_closes(closes_flag)

    # Oversold bounce: fell hard into RSI < 30, then bounced up on latest session
    closes_ob = [150.0 - i * 3.0 for i in range(24)] + [83.0]
    assert "oversold_bounce" in day_trader.evaluate_daily_setups_from_closes(closes_ob)


def test_entry_exit_timemachine_and_fan_chart_india_and_us(monkeypatch):
    in_spec = day_trader.market_spec("RELIANCE.NS")
    sessions = _make_synthetic_sessions(spec=in_spec, n_days=25, base_price=1200.0)
    monkeypatch.setattr(day_trader, "fetch_5m_sessions", lambda sym, range_str="5d": (sessions, in_spec, "mock"))

    plan = day_trader.analyze_entry_and_build_plan("RELIANCE", stop_rule="or-mid", target_spec="2R")
    assert plan["symbol"] == "RELIANCE.NS"
    assert plan["market"] == "IN"
    assert plan["entry_status"] == "TRIGGERED"
    assert plan["entry_price"] > plan["or_high"]
    assert plan["stop_price"] < plan["entry_price"]
    assert plan["reward_risk"] == 2.0

    # ATR stop & too-tight stop refusal
    plan_atr = day_trader.analyze_entry_and_build_plan("RELIANCE", stop_rule="atr:1.5", target_spec="1.5R")
    assert plan_atr["stop_price"] < plan_atr["entry_price"]
    with pytest.raises(ValueError, match="0.05%"):
        day_trader.analyze_entry_and_build_plan(
            "RELIANCE",
            stop_rule=f"price:{plan['entry_price'] - 0.10:.2f}",
            custom_entry=plan["entry_price"],
        )

    # 10,000-replay Time Machine + Fan Chart PNG
    tm = day_trader.run_time_machine_from_sessions(
        symbol="RELIANCE.NS",
        sessions=sessions,
        spec=in_spec,
        entry=plan["entry_price"],
        stop=plan["stop_price"],
        target=plan["target_price"],
        entry_min=plan["entry_min"],
        plan_date=plan["session_date"],
        stop_rule="or-mid",
        target_r=2.0,
        replays=2000,
    )
    assert tm["sessions_used"] == 24
    assert abs((tm["target_first_pct"] + tm["stop_first_pct"] + tm["neither_pct"]) - 100.0) <= 0.3
    assert tm["hist_fired"] >= 1
    assert len(tm["bands"]["p50"]) == len(tm["time_labels"])

    png_buf = charts.generate_timemachine_fan_chart(tm)
    assert png_buf.read(8) == b"\x89PNG\r\n\x1a\n"


def test_budget_sizer_risk_guardrails_and_price_alerts(isolated_db, authorized_user, monkeypatch):
    uid = authorized_user
    cfg = database.update_trader_config(
        uid,
        budget_inr=100000.0,
        max_loss_inr=1500.0,
        cash_buffer_pct=10.0,
        max_position_pct=35.0,
        min_reward_risk=1.5,
        max_trades_per_day=2,
    )
    plan = database.save_trader_plan(
        telegram_user_id=uid,
        symbol="RELIANCE.NS",
        market="IN",
        session_date="2026-12-24",
        setup_type="orb",
        entry_price=1250.0,
        stop_price=1235.0,   # Rs 15 risk/sh -> 1500/15 = 100 shares, capped by 35% pos cap (35000/1250 = 28 shares)
        stop_rule="or-mid",
        target_price=1280.0, # 2.0R
        target_r=2.0,
        risk_per_share=15.0,
        reward_risk=2.0,
    )
    res_pass = day_trader.size_and_check_risk(plan=plan, cfg=cfg, today_orders=[])
    assert res_pass["verdict"] == "PASS"
    assert res_pass["qty"] == 28
    assert res_pass["limiting_factor"] == "max_position_pct"

    # Log order and check duplicate + max_loss BLOCK
    database.add_paper_order(
        telegram_user_id=uid,
        symbol="RELIANCE.NS",
        market="IN",
        qty=28,
        entry_price=1250.0,
        stop_loss=1235.0,
        take_profit=1280.0,
        max_loss_amount=res_pass["max_loss_at_stop"],
        reward_risk=2.0,
        trade_date="2026-12-24",
    )
    res_dup = day_trader.size_and_check_risk(plan=plan, cfg=cfg, today_orders=database.get_paper_orders(uid, "2026-12-24"))
    assert res_dup["verdict"] == "BLOCK"
    assert any("Duplicate" in b for b in res_dup["blocks"])

    # Price Alerts trigger once and deactivate cleanly
    database.add_price_alert(telegram_user_id=uid, symbol="RELIANCE.NS", rule_type="target", target_value=1280.0, label="2R")
    database.add_price_alert(telegram_user_id=uid, symbol="TCS.NS", rule_type="stop", target_value=2450.0, label="SL")
    monkeypatch.setattr(
        day_trader,
        "fetch_live_price",
        lambda sym: (1285.0, 1250.0, "mock") if sym == "RELIANCE.NS" else (2480.0, 2500.0, "mock"),
    )
    notifs = day_trader.evaluate_due_price_alerts()
    assert len(notifs) == 1
    assert notifs[0][0] == uid and "RELIANCE.NS" in notifs[0][1]
    remaining = database.get_active_price_alerts(uid)
    assert [a.symbol for a in remaining] == ["TCS.NS"]


def test_daytrade_telegram_handlers_end_to_end(isolated_db, authorized_user, monkeypatch):
    uid = authorized_user
    in_spec = day_trader.market_spec("RELIANCE.NS")
    sessions = _make_synthetic_sessions(spec=in_spec, n_days=22, base_price=1200.0)
    monkeypatch.setattr(day_trader, "fetch_5m_sessions", lambda sym, range_str="5d": (sessions, in_spec, "mock"))
    monkeypatch.setattr(handlers, "fetch_live_price", lambda sym: (1254.0, 1240.0, "mock"))
    monkeypatch.setattr(day_trader, "fetch_live_price", lambda sym: (1254.0, 1240.0, "mock"))

    def _mk_upd():
        status_msg = SimpleNamespace(edit_text=AsyncMock(), delete=AsyncMock())
        msg = SimpleNamespace(reply_text=AsyncMock(return_value=status_msg), reply_photo=AsyncMock())
        return SimpleNamespace(effective_user=SimpleNamespace(id=uid), effective_message=msg), status_msg

    # /daytrade opens hub
    upd_hub, _ = _mk_upd()
    asyncio.run(handlers.daytrade_command(upd_hub, SimpleNamespace(args=[], user_data={})))
    assert "Day-Trader Hub" in upd_hub.effective_message.reply_text.call_args.args[0]

    # /tradeplan RELIANCE saves plan in DB
    upd_plan, st_plan = _mk_upd()
    asyncio.run(handlers.tradeplan_command(upd_plan, SimpleNamespace(args=["RELIANCE"], user_data={})))
    assert "RELIANCE.NS" in st_plan.edit_text.call_args.args[0]
    assert database.get_latest_trader_plan(uid, "RELIANCE.NS") is not None

    # /timemachine RELIANCE sends Fan Chart photo
    upd_tm, _ = _mk_upd()
    asyncio.run(handlers.timemachine_command(upd_tm, SimpleNamespace(args=["RELIANCE"], user_data={})))
    assert upd_tm.effective_message.reply_photo.await_count == 1
    assert "10,000 Replays" in upd_tm.effective_message.reply_photo.call_args.kwargs["caption"]

    # /risk + /alert plan
    upd_risk, _ = _mk_upd()
    asyncio.run(handlers.risk_command(upd_risk, SimpleNamespace(args=[], user_data={})))
    assert "Verdict:" in upd_risk.effective_message.reply_text.call_args.args[0]

    upd_al, _ = _mk_upd()
    asyncio.run(handlers.alert_command(upd_al, SimpleNamespace(args=["plan"], user_data={})))
    assert len(database.get_active_price_alerts(uid)) == 2


def test_simplified_menus_and_manual_first_callbacks(isolated_db, authorized_user, monkeypatch):
    uid = authorized_user
    in_spec = day_trader.market_spec("RELIANCE.NS")
    sessions = _make_synthetic_sessions(spec=in_spec, n_days=22, base_price=1200.0)
    monkeypatch.setattr(day_trader, "fetch_5m_sessions", lambda sym, range_str="5d": (sessions, in_spec, "mock"))
    monkeypatch.setattr(handlers, "fetch_live_price", lambda sym: (1254.0, 1240.0, "mock"))
    monkeypatch.setattr(day_trader, "fetch_live_price", lambda sym: (1254.0, 1240.0, "mock"))

    def _collect_callbacks(markup) -> list[str]:
        if markup is None:
            return []
        return [
            btn.callback_data
            for row in getattr(markup, "inline_keyboard", [])
            for btn in row
            if getattr(btn, "callback_data", None)
        ]

    def _mk_cb(data: str):
        status_msg = SimpleNamespace(edit_text=AsyncMock(), delete=AsyncMock())
        cb_msg = SimpleNamespace(
            reply_text=AsyncMock(return_value=status_msg),
            reply_photo=AsyncMock(),
            edit_text=AsyncMock(),
            chat_id=uid,
        )
        query = SimpleNamespace(
            id="cb-1",
            data=data,
            from_user=SimpleNamespace(id=uid, first_name="Test"),
            message=cb_msg,
            answer=AsyncMock(),
            edit_message_text=AsyncMock(),
        )
        upd = SimpleNamespace(
            effective_user=SimpleNamespace(id=uid, first_name="Test"),
            effective_chat=SimpleNamespace(id=uid),
            effective_message=cb_msg,
            callback_query=query,
        )
        return upd, query, cb_msg, status_msg

    def _run_cb(data: str):
        upd, query, cb_msg, status_msg = _mk_cb(data)
        asyncio.run(handlers.button_callback_handler(upd, SimpleNamespace(args=[], user_data={})))
        if query.edit_message_text.await_count:
            call = query.edit_message_text.call_args
            text = call.args[0] if call.args else call.kwargs.get("text", "")
            markup = call.kwargs.get("reply_markup")
            return text, _collect_callbacks(markup)
        if status_msg.edit_text.await_count:
            call = status_msg.edit_text.call_args
            text = call.args[0] if call.args else call.kwargs.get("text", "")
            markup = call.kwargs.get("reply_markup")
            return text, _collect_callbacks(markup)
        if cb_msg.reply_text.await_count:
            call = cb_msg.reply_text.call_args
            text = call.args[0] if call.args else call.kwargs.get("text", "")
            markup = call.kwargs.get("reply_markup")
            return text, _collect_callbacks(markup)
        if cb_msg.reply_photo.await_count:
            call = cb_msg.reply_photo.call_args
            text = call.kwargs.get("caption", "")
            markup = call.kwargs.get("reply_markup")
            return text, _collect_callbacks(markup)
        raise AssertionError(f"Callback {data!r} produced no response")

    # 1. /start stays concise and preserves compatibility strings
    start_msg = SimpleNamespace(reply_text=AsyncMock())
    start_upd = SimpleNamespace(
        effective_user=SimpleNamespace(id=uid, first_name="Test"),
        effective_message=start_msg,
    )
    asyncio.run(handlers.start_command(start_upd, SimpleNamespace(args=[], user_data={})))
    start_call = start_msg.reply_text.call_args
    start_text = start_call.args[0]
    start_markup = start_call.kwargs.get("reply_markup")
    start_cbs = _collect_callbacks(start_markup)
    assert "/predict TCS" in start_text
    assert "Database:" not in start_text
    assert "Connected (" not in start_text
    # Row 0 must be a single full-width ("long") tutorial button at the top
    assert len(start_markup.inline_keyboard[0]) == 1
    assert start_markup.inline_keyboard[0][0].callback_data == "menu:tutorial"
    assert start_markup.inline_keyboard[0][0].text == "🎓 Basics"
    assert {"menu:tutorial", "menu:markets", "menu:invest", "menu:portfolio", "menu:guide"}.issubset(set(start_cbs))

    # 2. Submenus & Day-Trader Studio route feature buttons through guide:*
    markets_text, markets_cbs = _run_cb("menu:markets")
    assert markets_text and any(cb.startswith("guide:") for cb in markets_cbs)

    invest_text, invest_cbs = _run_cb("menu:invest")
    assert invest_text and any(cb.startswith("guide:") for cb in invest_cbs)

    portfolio_text, portfolio_cbs = _run_cb("menu:portfolio")
    assert portfolio_text and any(cb.startswith("guide:") for cb in portfolio_cbs)

    guide_text, _ = _run_cb("menu:guide")
    assert "How" in guide_text or "Guide" in guide_text or "What" in guide_text

    hub_text, hub_cbs = _run_cb("cmd:daytrade")
    assert "Day-Trader Hub" in hub_text
    assert any(cb == "guide:scan" for cb in hub_cbs)
    assert any(cb == "guide:tradeplan" for cb in hub_cbs)

    # 2b. Tutorial hub & 5 lessons (Stocks, Trading, ETFs, FD/RD, Bot routine) + /tutorial command
    tut_home_text, tut_home_cbs = _run_cb("menu:tutorial")
    assert "Tutorial" in tut_home_text
    assert {
        "tutorial:stocks",
        "tutorial:trading",
        "tutorial:etfs",
        "tutorial:fdrd",
        "tutorial:bot",
    }.issubset(set(tut_home_cbs))

    expected_topics = {
        "stocks": "Stock",
        "trading": "Stop-Loss",
        "etfs": "ETF",
        "fdrd": "Recurring Deposit",
        "bot": "Routine",
    }
    for topic, keyword in expected_topics.items():
        lesson_text, lesson_cbs = _run_cb(f"tutorial:{topic}")
        assert keyword in lesson_text, f"Expected {keyword!r} in tutorial:{topic}"
        assert "How to use Arth-AI" in lesson_text
        assert "menu:tutorial" in lesson_cbs

    tut_msg = SimpleNamespace(reply_text=AsyncMock())
    tut_upd = SimpleNamespace(effective_user=SimpleNamespace(id=uid, first_name="Test"), effective_message=tut_msg)
    asyncio.run(handlers.tutorial_command(tut_upd, SimpleNamespace(args=["etfs"], user_data={})))
    assert "GOLDBEES" in tut_msg.reply_text.call_args.args[0]

    # 3. Every guide:* callback shows a plain-English manual first ("What it does" + "How to use")
    for fn in ("indices", "scan", "tradeplan", "timemachine", "risk", "alert", "paper", "predict", "search"):
        manual_text, manual_cbs = _run_cb(f"guide:{fn}")
        assert "What it does" in manual_text, f"Missing 'What it does' for guide:{fn}"
        assert "How to use" in manual_text, f"Missing 'How to use' for guide:{fn}"
        if fn == "indices":
            assert "run:indices" in manual_cbs
        elif fn == "scan":
            assert any(cb.startswith("run:scan:") for cb in manual_cbs)

    # 4. Action run:* callbacks execute after the manual
    rules_text, _ = _run_cb("run:rules")
    assert rules_text
    paper_text, _ = _run_cb("run:paper")
    assert paper_text
    plan_text, _ = _run_cb("run:tradeplan:RELIANCE.NS")
    assert "RELIANCE.NS" in plan_text


def test_search_predict_and_daytrade_animations_end_to_end(isolated_db, authorized_user, monkeypatch):
    from PIL import Image

    uid = authorized_user
    in_spec = day_trader.market_spec("RELIANCE.NS")
    sessions = _make_synthetic_sessions(spec=in_spec, n_days=22, base_price=1200.0)
    monkeypatch.setattr(day_trader, "fetch_5m_sessions", lambda sym, range_str="5d": (sessions, in_spec, "mock"))
    monkeypatch.setattr(handlers, "fetch_live_price", lambda sym: (1254.0, 1240.0, "mock"))
    monkeypatch.setattr(day_trader, "fetch_live_price", lambda sym: (1254.0, 1240.0, "mock"))

    history = [
        {
            "date": f"2026-12-{10 + i:02d}",
            "open": 1220.0 + i * 2.0,
            "high": 1230.0 + i * 2.0,
            "low": 1215.0 + i * 2.0,
            "close": 1224.0 + i * 2.5 + ((-1) ** i) * 4.0,
        }
        for i in range(10)
    ]
    comp_primary = {
        "symbol": "RELIANCE.NS",
        "name": "Reliance Industries",
        "currency": "Rs",
        "status": "Growth",
        "today_date": "2026-12-19",
        "today_open": 1242.0,
        "today_high": 1256.0,
        "today_low": 1240.0,
        "today_close": 1254.0,
        "prev_has_ohlc": True,
        "prev_date": "2026-12-18",
        "prev_open": 1235.0,
        "prev_high": 1245.0,
        "prev_low": 1230.0,
        "prev_close": 1240.0,
        "points_change": 14.0,
        "pct_change": 1.13,
        "gap_points": 2.0,
        "gap_pct": 0.16,
        "intraday_points": 12.0,
        "intraday_pct": 0.97,
        "prev_points_change": 5.0,
        "prev_pct_change": 0.4,
        "week_points_change": 22.0,
        "week_pct_change": 1.79,
        "comparison_summary": "Continued Rise",
        "history": history,
    }
    monkeypatch.setattr(
        handlers,
        "search_and_compare_companies",
        lambda q, limit=3: {"primary": comp_primary, "exchange_twin": None, "matches": [comp_primary]},
    )
    monkeypatch.setattr(
        handlers,
        "fetch_company_with_exchange_twin",
        lambda sym: {"primary": comp_primary, "exchange_twin": None},
    )

    def _mk_anim_upd():
        status_msg = SimpleNamespace(edit_text=AsyncMock(), delete=AsyncMock())
        msg = SimpleNamespace(
            reply_text=AsyncMock(return_value=status_msg),
            reply_photo=AsyncMock(),
            reply_animation=AsyncMock(),
        )
        return SimpleNamespace(effective_user=SimpleNamespace(id=uid), effective_message=msg), status_msg

    # 1. /search sends Growth/Fall GIF automatically + offers chart:search & anim:search buttons
    upd_s, st_s = _mk_anim_upd()
    asyncio.run(handlers.search_command(upd_s, SimpleNamespace(args=["reliance"], user_data={})))
    assert upd_s.effective_message.reply_animation.await_count == 1
    s_gif = upd_s.effective_message.reply_animation.call_args.kwargs["animation"]
    assert Image.open(s_gif).format == "GIF"
    s_markup = st_s.edit_text.call_args.kwargs["reply_markup"]
    s_cbs = [b.callback_data for row in s_markup.inline_keyboard for b in row if b.callback_data]
    assert any(cb.startswith("chart:search:") for cb in s_cbs)
    assert any(cb.startswith("anim:search:") for cb in s_cbs)

    # 2. On-demand chart:search: sends static Green/Red PNG
    cb_msg = SimpleNamespace(
        reply_text=AsyncMock(return_value=SimpleNamespace(edit_text=AsyncMock(), delete=AsyncMock())),
        reply_photo=AsyncMock(),
        reply_animation=AsyncMock(),
    )
    cb_upd = SimpleNamespace(
        effective_user=SimpleNamespace(id=uid),
        effective_message=cb_msg,
        callback_query=SimpleNamespace(data="chart:search:RELIANCE.NS", message=cb_msg, answer=AsyncMock()),
    )
    asyncio.run(handlers.button_callback_handler(cb_upd, SimpleNamespace(user_data={})))
    assert cb_msg.reply_photo.await_count == 1
    assert cb_msg.reply_photo.call_args.kwargs["photo"].getvalue()[:8] == b"\x89PNG\r\n\x1a\n"

    # 3. /predict sends both static Green/Red PNG and Growth/Fall Animation GIF
    monkeypatch.setattr(
        handlers,
        "analyze_stock",
        lambda ticker: {
            "symbol": "TCS.NS",
            "name": "Tata Consultancy Services",
            "currency": "Rs",
            "current_price": 4100.0,
            "target_15d": 4240.0,
            "upside_pct": 3.41,
            "signal": "Buy",
            "rsi_14": 56.0,
            "macd": 11.2,
            "macd_signal": 8.4,
            "dma_20": 4040.0,
            "dma_50": 3980.0,
            "support": 3940.0,
            "resistance": 4170.0,
            "pe_ratio": 28.0,
            "roe_pct": 50.0,
            "debt_to_equity_ratio": 0.08,
            "sentiment": {"sentiment": "N/A"},
            "chart_data": {
                "dates": [datetime(2026, 11, 20) + timedelta(days=i) for i in range(30)],
                "closes": [4000.0 + i * 3.5 for i in range(30)],
                "dma_20": [3980.0 + i * 3.0 for i in range(30)],
                "dma_50": [3940.0 + i * 2.5 for i in range(30)],
                "forecast_dates": [datetime(2026, 12, 20) + timedelta(days=i + 1) for i in range(15)],
                "forecast_prices": [4105.0 + i * 9.0 for i in range(15)],
            },
        },
    )
    upd_p, _ = _mk_anim_upd()
    asyncio.run(handlers.predict_command(upd_p, SimpleNamespace(args=["TCS"], user_data={})))
    assert upd_p.effective_message.reply_photo.await_count == 1
    assert upd_p.effective_message.reply_animation.await_count == 1
    assert Image.open(upd_p.effective_message.reply_animation.call_args.kwargs["animation"]).format == "GIF"

    # 4. Day Trade: /tradeplan, /timemachine, and /scan each send Green/Red animations
    upd_tp, _ = _mk_anim_upd()
    asyncio.run(handlers.tradeplan_command(upd_tp, SimpleNamespace(args=["RELIANCE"], user_data={})))
    assert upd_tp.effective_message.reply_animation.await_count == 1

    upd_tm, _ = _mk_anim_upd()
    asyncio.run(handlers.timemachine_command(upd_tm, SimpleNamespace(args=["RELIANCE"], user_data={})))
    assert upd_tm.effective_message.reply_photo.await_count == 1
    assert upd_tm.effective_message.reply_animation.await_count == 1

    monkeypatch.setattr(
        handlers,
        "scan_day_trade_setups",
        lambda scope, custom_syms, orb: {
            "scope": "India NSE",
            "scanned_count": 10,
            "universe_count": 10,
            "hits": [{"symbol": "RELIANCE.NS", "currency": "Rs", "price": 1254.0, "chg_pct": 1.8, "setups": ["20D Breakout"], "rsi": 62.0}],
            "top_movers": [{"symbol": "TCS.NS", "currency": "Rs", "price": 4050.0, "chg_pct": -1.2}],
        },
    )
    upd_sc, _ = _mk_anim_upd()
    asyncio.run(handlers.scan_command(upd_sc, SimpleNamespace(args=["india"], user_data={})))
    assert upd_sc.effective_message.reply_animation.await_count == 1


def test_beginner_and_pro_modular_modes_per_user(isolated_db, authorized_user):
    beginner_uid = authorized_user
    father_uid = 555666777
    database.add_authorized_user(father_uid, "Father")

    def _collect_cbs(markup) -> list[str]:
        return [b.callback_data for row in markup.inline_keyboard for b in row if getattr(b, "callback_data", None)]

    def _run_cb(uid: int, data: str):
        status_msg = SimpleNamespace(edit_text=AsyncMock(), delete=AsyncMock())
        cb_msg = SimpleNamespace(reply_text=AsyncMock(return_value=status_msg), reply_photo=AsyncMock(), reply_animation=AsyncMock())
        query = SimpleNamespace(data=data, message=cb_msg, answer=AsyncMock())
        upd = SimpleNamespace(effective_user=SimpleNamespace(id=uid), effective_message=cb_msg, callback_query=query)
        ctx = SimpleNamespace(args=[], user_data={})
        asyncio.run(handlers.button_callback_handler(upd, ctx))
        call = cb_msg.reply_text.call_args
        return call.args[0], call.kwargs.get("reply_markup"), ctx

    # 1. Beginner defaults cleanly and sees Beginner Guided Mode + Pro toggle
    assert database.get_user_experience_mode(beginner_uid) == "beginner"
    beg_msg = SimpleNamespace(reply_text=AsyncMock())
    asyncio.run(
        handlers.start_command(
            SimpleNamespace(effective_user=SimpleNamespace(id=beginner_uid), effective_message=beg_msg),
            SimpleNamespace(args=[], user_data={}),
        )
    )
    beg_text = beg_msg.reply_text.call_args.args[0]
    beg_markup = beg_msg.reply_text.call_args.kwargs["reply_markup"]
    assert "Beginner Guided Mode" in beg_text
    assert beg_markup.inline_keyboard[0][0].callback_data == "menu:tutorial"
    assert "mode:pro" in _collect_cbs(beg_markup)

    # 2. Father switches to Pro Cockpit via /pro while Beginner stays isolated in Beginner Mode
    pro_msg = SimpleNamespace(reply_text=AsyncMock())
    asyncio.run(
        handlers.pro_mode_command(
            SimpleNamespace(effective_user=SimpleNamespace(id=father_uid), effective_message=pro_msg),
            SimpleNamespace(args=[], user_data={}),
        )
    )
    assert database.get_user_experience_mode(father_uid) == "pro"
    assert database.get_user_experience_mode(beginner_uid) == "beginner"

    pro_text = pro_msg.reply_text.call_args.args[0]
    pro_markup = pro_msg.reply_text.call_args.kwargs["reply_markup"]
    pro_cbs = _collect_cbs(pro_markup)
    assert "Pro Modular Cockpit" in pro_text
    # Top long Tutorial button stays intact even in Pro Mode
    assert len(pro_markup.inline_keyboard[0]) == 1
    assert pro_markup.inline_keyboard[0][0].callback_data == "menu:tutorial"
    assert {"mod:scan", "mod:risk", "mod:research", "mod:portfolio", "mod:alerts", "mode:beginner"}.issubset(set(pro_cbs))

    # 3. Pro modular panels & 1-click risk preset work cleanly
    scan_txt, scan_mk, scan_ctx = _run_cb(father_uid, "mod:scan")
    assert "Scanner" in scan_txt and scan_ctx.user_data.get("awaiting") == "scan"
    assert "run:scan:orb" in _collect_cbs(scan_mk)

    risk_txt, risk_mk, _ = _run_cb(father_uid, "mod:risk")
    assert "Guardrails" in risk_txt and "setrules:IN:500000:5000" in _collect_cbs(risk_mk)

    preset_txt, _, _ = _run_cb(father_uid, "setrules:IN:500000:5000")
    assert "500,000" in preset_txt and database.get_or_create_trader_config(father_uid).budget_inr == 500000.0

    res_txt, res_mk, _ = _run_cb(father_uid, "mod:research")
    assert "SEC EDGAR" in res_txt and "run:pelosi" in _collect_cbs(res_mk)

    port_txt, port_mk, _ = _run_cb(father_uid, "mod:portfolio")
    assert "Portfolio" in port_txt and "run:rates" in _collect_cbs(port_mk)

    al_txt, _, al_ctx = _run_cb(father_uid, "mod:alerts")
    assert "Alerts" in al_txt and al_ctx.user_data.get("awaiting") == "alert"

    # 4. Pro Day-Trader Hub renders direct cockpit; Beginner Day-Trader Hub renders guided steps
    pro_hub_txt, pro_hub_mk, _ = _run_cb(father_uid, "cmd:daytrade")
    assert "Pro Cockpit" in pro_hub_txt and "pro:tradeplan" in _collect_cbs(pro_hub_mk)

    beg_hub_txt, beg_hub_mk, _ = _run_cb(beginner_uid, "cmd:daytrade")
    assert "Simple 5-Step Flow" in beg_hub_txt and "guide:tradeplan" in _collect_cbs(beg_hub_mk)

    # 5. /mode & /beginner work cleanly
    mode_msg = SimpleNamespace(reply_text=AsyncMock())
    asyncio.run(
        handlers.mode_command(
            SimpleNamespace(effective_user=SimpleNamespace(id=father_uid), effective_message=mode_msg),
            SimpleNamespace(args=[], user_data={}),
        )
    )
    assert "Choose Your Workspace Mode" in mode_msg.reply_text.call_args.args[0]

    beg_switch_msg = SimpleNamespace(reply_text=AsyncMock())
    asyncio.run(
        handlers.beginner_mode_command(
            SimpleNamespace(effective_user=SimpleNamespace(id=father_uid), effective_message=beg_switch_msg),
            SimpleNamespace(args=[], user_data={}),
        )
    )
    assert database.get_user_experience_mode(father_uid) == "beginner"
    assert "Beginner Guided Mode" in beg_switch_msg.reply_text.call_args.args[0]




