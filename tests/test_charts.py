"""Unit tests for headless dark-mode matplotlib chart rendering and memory safety."""

from __future__ import annotations

import io
from datetime import datetime, timedelta

import matplotlib
import matplotlib.pyplot as plt

from app.services.charts import (
    generate_allocation_donut_chart,
    generate_daytrade_plan_animation_gif,
    generate_growth_fall_animation_gif,
    generate_growth_fall_chart,
    generate_predict_animation_gif,
    generate_price_forecast_chart,
    generate_scanner_green_red_animation_gif,
    generate_timemachine_animation_gif,
)

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def test_matplotlib_uses_headless_agg_backend():
    assert matplotlib.get_backend().lower() == "agg"


def test_generate_price_forecast_chart_memory_only():
    start = datetime(2026, 1, 1)
    dates = [start + timedelta(days=i) for i in range(60)]
    closes = [1000.0 + i * 2.5 for i in range(60)]
    dma_20 = [c - 10.0 for c in closes]
    dma_50 = [c - 22.0 for c in closes]
    fc_dates = [dates[-1] + timedelta(days=i + 1) for i in range(15)]
    fc_prices = [closes[-1] + (i + 1) * 3.0 for i in range(15)]

    buf = generate_price_forecast_chart(
        symbol="TCS.NS",
        dates=dates,
        closes=closes,
        dma_20=dma_20,
        dma_50=dma_50,
        forecast_dates=fc_dates,
        forecast_prices=fc_prices,
        signal="Buy",
        current_price=closes[-1],
        target_price=fc_prices[-1],
        rsi=58.4,
        support=1080.0,
        resistance=1160.0,
        currency="Rs",
    )

    assert isinstance(buf, io.BytesIO)
    assert buf.tell() == 0
    payload = buf.getvalue()
    assert payload.startswith(PNG_MAGIC)
    assert len(payload) > 10_000
    assert plt.get_fignums() == []


def test_generate_allocation_donut_chart_memory_only():
    allocations = [
        {"label": "Equities", "pct": 60.0, "amount": 60000.0},
        {"label": "Gold/Silver ETFs", "pct": 15.0, "amount": 15000.0},
        {"label": "FD/RD/RBI Bonds", "pct": 25.0, "amount": 25000.0},
    ]
    buf = generate_allocation_donut_chart(
        amount=100000.0,
        risk="moderate",
        allocations=allocations,
        currency="Rs",
    )

    assert isinstance(buf, io.BytesIO)
    assert buf.tell() == 0
    payload = buf.getvalue()
    assert payload.startswith(PNG_MAGIC)
    assert len(payload) > 10_000
    assert plt.get_fignums() == []


def test_generate_growth_fall_and_dedicated_animations_memory_only():
    from PIL import Image

    comp = {
        "symbol": "RELIANCE.NS",
        "currency": "Rs",
        "prev_close": 1240.0,
        "points_change": 18.5,
        "pct_change": 1.49,
        "comparison_summary": "Bullish Reversal",
        "history": [
            {
                "date": f"2026-12-{10 + i:02d}",
                "open": 1220.0 + i * 2.0,
                "high": 1232.0 + i * 2.0,
                "low": 1214.0 + i * 2.0,
                "close": 1224.0 + i * 2.0 + ((-1) ** i) * 4.5,
            }
            for i in range(12)
        ],
    }

    png_buf = generate_growth_fall_chart(comp)
    assert png_buf.getvalue().startswith(PNG_MAGIC)
    assert png_buf.name.endswith(".png")

    search_gif = generate_growth_fall_animation_gif(comp)
    pred_gif = generate_predict_animation_gif(
        symbol="TCS.NS",
        dates=[datetime(2026, 12, 1) + timedelta(days=i) for i in range(25)],
        closes=[4000.0 + i * 4.0 + ((-1) ** i) * 12.0 for i in range(25)],
        forecast_dates=[datetime(2026, 12, 26) + timedelta(days=i) for i in range(15)],
        forecast_prices=[4100.0 + i * 7.0 for i in range(15)],
        signal="Buy",
        current_price=4096.0,
        target_price=4198.0,
        currency="Rs",
    )
    dt_gif = generate_daytrade_plan_animation_gif(
        {
            "symbol": "TSLA",
            "currency": "$",
            "entry_price": 350.0,
            "stop_price": 345.0,
            "target_price": 360.0,
            "or_high": 350.0,
            "or_low": 344.0,
            "entry_status": "TRIGGERED",
            "session_bars": [
                {
                    "time_label": f"09:{30 + i * 5:02d}",
                    "open": 345.0 + i * 0.4,
                    "high": 347.0 + i * 0.4,
                    "low": 343.5 + i * 0.4,
                    "close": 346.2 + i * 0.5,
                }
                for i in range(14)
            ],
        }
    )
    tm_gif = generate_timemachine_animation_gif(
        {
            "symbol": "RELIANCE.NS",
            "currency": "Rs",
            "entry": 1250.0,
            "stop": 1240.0,
            "target": 1270.0,
            "target_first_pct": 48.0,
            "stop_first_pct": 35.0,
            "time_labels": ["10:00", "11:00", "12:00", "13:00", "14:00", "15:00"],
            "bands": {
                "p5": [1250, 1244, 1240, 1236, 1235, 1234],
                "p50": [1250, 1253, 1256, 1260, 1264, 1268],
                "p95": [1250, 1260, 1268, 1275, 1280, 1285],
            },
            "sample_paths": [[1250, 1252, 1258, 1262, 1266, 1271], [1250, 1247, 1244, 1241, 1239, 1238]],
        }
    )
    scan_gif = generate_scanner_green_red_animation_gif(
        {
            "scope": "India NSE",
            "hits": [{"symbol": "TCS.NS", "chg_pct": 2.3}, {"symbol": "INFY.NS", "chg_pct": -1.4}],
        }
    )

    for g_buf in (search_gif, pred_gif, dt_gif, tm_gif, scan_gif):
        raw = g_buf.getvalue()
        assert raw[:6] in {b"GIF87a", b"GIF89a"}
        assert getattr(g_buf, "name", "").endswith(".gif")
        im = Image.open(g_buf)
        assert getattr(im, "n_frames", 1) >= 5
    assert plt.get_fignums() == []

