"""Headless dark-mode PNG chart generators stored purely in memory via io.BytesIO."""

from __future__ import annotations

import io
from datetime import datetime
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Dark-mode palette per PRD specification
BG_COLOR = "#121212"
SURFACE_COLOR = "#1B1B1B"
GRID_COLOR = "#2B2B2B"
TEXT_COLOR = "#F1F5F9"
MUTED_TEXT_COLOR = "#9CA3AF"
PRICE_COLOR = "#00E5FF"
DMA20_COLOR = "#FFD54F"
DMA50_COLOR = "#FF7043"
FORECAST_COLOR = "#69F0AE"
SUPPORT_COLOR = "#4FC3F7"
RESISTANCE_COLOR = "#FF5252"

DONUT_COLORS = [
    "#00E5FF",  # Equities
    "#FFD54F",  # Gold / Silver ETFs
    "#69F0AE",  # FD / RD / RBI Bonds
    "#FF7043",  # Extra fallback slice
]


def _coerce_dates(dates: Sequence[datetime | str]) -> list[datetime]:
    parsed: list[datetime] = []
    for d in dates:
        if isinstance(d, datetime):
            parsed.append(d.replace(tzinfo=None))
        else:
            parsed.append(datetime.fromisoformat(str(d)[:19]))
    return parsed


def generate_price_forecast_chart(
    symbol: str,
    dates: Sequence[datetime | str],
    closes: Sequence[float],
    dma_20: Sequence[float | None],
    dma_50: Sequence[float | None],
    forecast_dates: Sequence[datetime | str],
    forecast_prices: Sequence[float],
    signal: str,
    current_price: float,
    target_price: float,
    rsi: float,
    support: float | None = None,
    resistance: float | None = None,
    currency: str = "Rs",
) -> io.BytesIO:
    """
    Render a high-resolution dark-mode technical + 15-day Ridge forecast PNG into io.BytesIO.

    Memory-safe: always calls plt.close('all') and never writes temporary files to disk.
    """
    hist_dates = _coerce_dates(dates)
    fc_dates = _coerce_dates(forecast_dates)
    hist_closes = [float(x) for x in closes]
    fc_prices = [float(x) for x in forecast_prices]

    if not hist_dates or not hist_closes:
        raise ValueError("Historical dates and closes must be non-empty.")

    # Focus on the last 120 trading sessions for clean readability
    window = min(120, len(hist_dates))
    hist_dates = hist_dates[-window:]
    hist_closes = hist_closes[-window:]
    dma20_slice = [float(v) if v is not None and not np.isnan(v) else np.nan for v in dma_20[-window:]]
    dma50_slice = [float(v) if v is not None and not np.isnan(v) else np.nan for v in dma_50[-window:]]

    buf = io.BytesIO()
    try:
        fig, ax = plt.subplots(figsize=(10.5, 5.8), dpi=150)
        fig.patch.set_facecolor(BG_COLOR)
        ax.set_facecolor(BG_COLOR)

        ax.plot(
            hist_dates,
            hist_closes,
            color=PRICE_COLOR,
            linewidth=2.1,
            label="Close Price",
            zorder=4,
        )
        ax.plot(
            hist_dates,
            dma20_slice,
            color=DMA20_COLOR,
            linewidth=1.35,
            linestyle="-",
            alpha=0.9,
            label="20-DMA",
            zorder=3,
        )
        ax.plot(
            hist_dates,
            dma50_slice,
            color=DMA50_COLOR,
            linewidth=1.35,
            linestyle="-",
            alpha=0.9,
            label="50-DMA",
            zorder=3,
        )

        # Stitch forecast seamlessly from the final historical close
        if fc_dates and fc_prices:
            stitched_dates = [hist_dates[-1]] + fc_dates
            stitched_prices = [hist_closes[-1]] + fc_prices
            ax.plot(
                stitched_dates,
                stitched_prices,
                color=FORECAST_COLOR,
                linewidth=2.2,
                linestyle="--",
                marker="o",
                markersize=3.2,
                label="15D Ridge Forecast",
                zorder=5,
            )
            ax.scatter(
                [fc_dates[-1]],
                [fc_prices[-1]],
                color=FORECAST_COLOR,
                s=52,
                zorder=6,
            )
            ax.annotate(
                f"15D: {currency} {target_price:,.2f}",
                xy=(fc_dates[-1], fc_prices[-1]),
                xytext=(6, 6),
                textcoords="offset points",
                color=FORECAST_COLOR,
                fontsize=8.5,
                fontweight="bold",
            )

        if support is not None:
            ax.axhline(
                support,
                color=SUPPORT_COLOR,
                linestyle=":",
                linewidth=1.0,
                alpha=0.65,
                label=f"Support ({currency} {support:,.2f})",
            )
        if resistance is not None:
            ax.axhline(
                resistance,
                color=RESISTANCE_COLOR,
                linestyle=":",
                linewidth=1.0,
                alpha=0.65,
                label=f"Resistance ({currency} {resistance:,.2f})",
            )

        pct_diff = ((target_price - current_price) / current_price * 100.0) if current_price else 0.0
        title_str = (
            f"{symbol}  |  CMP: {currency} {current_price:,.2f}  |  "
            f"15D Target: {currency} {target_price:,.2f} ({pct_diff:+.2f}%)"
        )
        subtitle_str = f"Signal: {signal.upper()}   •   RSI(14): {rsi:.1f}   •   Arth-AI Quant Engine"

        ax.set_title(title_str, color=TEXT_COLOR, fontsize=12.5, fontweight="bold", pad=22, loc="left")
        ax.text(
            0.0,
            1.02,
            subtitle_str,
            transform=ax.transAxes,
            color=FORECAST_COLOR if signal.lower() in {"buy", "accumulate"} else DMA20_COLOR,
            fontsize=9.2,
            fontweight="bold",
        )

        ax.grid(True, color=GRID_COLOR, linestyle="--", linewidth=0.6, alpha=0.8)
        ax.tick_params(colors=MUTED_TEXT_COLOR, labelsize=8.5)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for spine in ("bottom", "left"):
            ax.spines[spine].set_color(GRID_COLOR)

        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        fig.autofmt_xdate(rotation=25)
        ax.set_ylabel(f"Price ({currency})", color=MUTED_TEXT_COLOR, fontsize=9)

        legend = ax.legend(
            loc="upper left",
            facecolor=SURFACE_COLOR,
            edgecolor=GRID_COLOR,
            fontsize=8.2,
            labelcolor=TEXT_COLOR,
            framealpha=0.92,
        )
        for text_obj in legend.get_texts():
            text_obj.set_color(TEXT_COLOR)

        fig.tight_layout()
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor=BG_COLOR)
        buf.seek(0)
        return buf
    finally:
        plt.close("all")


def generate_allocation_donut_chart(
    amount: float,
    risk: str,
    allocations: Sequence[dict],
    currency: str = "Rs",
) -> io.BytesIO:
    """
    Render a dark-mode asset allocation donut chart PNG into io.BytesIO.

    allocations expects items with keys: {"label": str, "pct": float, "amount": float}.
    """
    if not allocations:
        raise ValueError("allocations must not be empty.")

    labels = [item["label"] for item in allocations]
    sizes = [float(item["pct"]) for item in allocations]
    rupees = [float(item["amount"]) for item in allocations]
    colors = [DONUT_COLORS[i % len(DONUT_COLORS)] for i in range(len(allocations))]

    buf = io.BytesIO()
    try:
        fig, ax = plt.subplots(figsize=(8.6, 5.6), dpi=150)
        fig.patch.set_facecolor(BG_COLOR)
        ax.set_facecolor(BG_COLOR)

        wedges, _, autotexts = ax.pie(
            sizes,
            labels=None,
            colors=colors,
            autopct="%1.0f%%",
            pctdistance=0.79,
            startangle=90,
            wedgeprops=dict(width=0.38, edgecolor=BG_COLOR, linewidth=2.5),
            textprops=dict(color=BG_COLOR, fontweight="bold", fontsize=10.5),
        )
        for autotext in autotexts:
            autotext.set_color("#101010")

        # Center corpus summary
        ax.text(
            0,
            0.08,
            f"{currency} {amount:,.0f}",
            ha="center",
            va="center",
            color=TEXT_COLOR,
            fontsize=15,
            fontweight="bold",
        )
        ax.text(
            0,
            -0.14,
            f"{risk.upper()} RISK",
            ha="center",
            va="center",
            color=PRICE_COLOR,
            fontsize=9.5,
            fontweight="bold",
        )

        legend_labels = [
            f"{lbl}: {pct:.0f}% ({currency} {amt:,.0f})"
            for lbl, pct, amt in zip(labels, sizes, rupees)
        ]
        legend = ax.legend(
            wedges,
            legend_labels,
            title="Asset Buckets",
            loc="lower center",
            bbox_to_anchor=(0.5, -0.20),
            ncol=1,
            facecolor=SURFACE_COLOR,
            edgecolor=GRID_COLOR,
            fontsize=9.5,
        )
        legend.get_title().set_color(MUTED_TEXT_COLOR)
        for text_obj in legend.get_texts():
            text_obj.set_color(TEXT_COLOR)

        ax.set_title(
            f"Arth-AI Asset Allocation Plan  ({risk.title()} Profile)",
            color=TEXT_COLOR,
            fontsize=13,
            fontweight="bold",
            pad=14,
        )
        ax.axis("equal")

        fig.tight_layout()
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor=BG_COLOR)
        buf.seek(0)
        return buf
    finally:
        plt.close("all")


def generate_timemachine_fan_chart(tm_result: dict[str, Any]) -> io.BytesIO:
    """
    Render a dark-mode Time Machine Monte Carlo intraday fan chart (5th-95th bands + sample paths)
    into io.BytesIO without touching disk.
    """
    labels = list(tm_result.get("time_labels") or [])
    bands = tm_result.get("bands") or {}
    p5 = bands.get("p5") or []
    p25 = bands.get("p25") or []
    p50 = bands.get("p50") or []
    p75 = bands.get("p75") or []
    p95 = bands.get("p95") or []

    if not labels or not p50:
        raise ValueError("Time Machine bands must be non-empty.")

    x = np.arange(len(labels))
    sym = str(tm_result.get("symbol") or "")
    cur = str(tm_result.get("currency") or "Rs")
    entry = float(tm_result["entry"])
    stop = float(tm_result["stop"])
    target = float(tm_result["target"])
    sample_paths = tm_result.get("sample_paths") or []

    buf = io.BytesIO()
    try:
        fig, ax = plt.subplots(figsize=(10.5, 5.8), dpi=150)
        fig.patch.set_facecolor(BG_COLOR)
        ax.set_facecolor(BG_COLOR)

        for path in sample_paths[:50]:
            if len(path) == len(x):
                ax.plot(x, path, color="#64748B", linewidth=0.65, alpha=0.14, zorder=1)

        ax.fill_between(x, p5, p95, color=PRICE_COLOR, alpha=0.13, label="5th–95th %ile", zorder=2)
        ax.fill_between(x, p25, p75, color=PRICE_COLOR, alpha=0.25, label="25th–75th %ile", zorder=3)
        ax.plot(x, p50, color=PRICE_COLOR, linewidth=2.2, label="Median Path (p50)", zorder=4)

        ax.axhline(target, color=FORECAST_COLOR, linestyle="--", linewidth=1.6, label=f"Target {cur} {target:,.2f}", zorder=5)
        ax.axhline(entry, color=DMA20_COLOR, linestyle=":", linewidth=1.3, label=f"Entry {cur} {entry:,.2f}", zorder=5)
        ax.axhline(stop, color=RESISTANCE_COLOR, linestyle="--", linewidth=1.6, label=f"Stop {cur} {stop:,.2f}", zorder=5)

        step = max(1, len(labels) // 6)
        tick_idx = list(range(0, len(labels), step))
        if (len(labels) - 1) not in tick_idx:
            tick_idx.append(len(labels) - 1)
        ax.set_xticks(tick_idx)
        ax.set_xticklabels([labels[i] for i in tick_idx], color=MUTED_TEXT_COLOR, fontsize=9)
        ax.tick_params(axis="y", colors=MUTED_TEXT_COLOR, labelsize=9)
        ax.grid(color=GRID_COLOR, linestyle="-", linewidth=0.6, alpha=0.6)
        for spine in ax.spines.values():
            spine.set_color(GRID_COLOR)

        title = (
            f"Time Machine: {sym} ({tm_result.get('replays', 10000):,} Replays from {tm_result.get('sessions_used', 0)}D History)"
        )
        subtitle = (
            f"Target First: {tm_result.get('target_first_pct', 0):.1f}%   |   "
            f"Stop First: {tm_result.get('stop_first_pct', 0):.1f}%   |   "
            f"Avg R: {tm_result.get('avg_r', 0):+.2f}R"
        )
        ax.set_title(title, color=TEXT_COLOR, fontsize=12.5, fontweight="bold", pad=22)
        ax.text(
            0.5,
            1.02,
            subtitle,
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            color=DMA20_COLOR,
            fontsize=10,
            fontweight="bold",
        )
        ax.set_ylabel(f"Price ({cur})", color=MUTED_TEXT_COLOR, fontsize=10)

        legend = ax.legend(
            loc="upper left",
            facecolor=SURFACE_COLOR,
            edgecolor=GRID_COLOR,
            fontsize=8.5,
            ncol=2,
        )
        for txt in legend.get_texts():
            txt.set_color(TEXT_COLOR)

        fig.tight_layout()
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor=BG_COLOR)
        buf.seek(0)
        return buf
    finally:
        plt.close("all")

