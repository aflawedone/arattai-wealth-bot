"""Unit tests for headless dark-mode matplotlib chart rendering and memory safety."""

from __future__ import annotations

import io
from datetime import datetime, timedelta

import matplotlib
import matplotlib.pyplot as plt

from app.services.charts import (
    generate_allocation_donut_chart,
    generate_price_forecast_chart,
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
