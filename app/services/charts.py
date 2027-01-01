"""Headless dark-mode PNG chart and looping GIF animation generators stored purely in memory via io.BytesIO."""

from __future__ import annotations

import io
import threading
from datetime import datetime
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

# Thread lock so concurrent asyncio.to_thread chart calls never clash on matplotlib state
_CHART_LOCK = threading.Lock()

# Dark-mode palette per PRD specification + vivid Green / Red growth-fall colors
BG_COLOR = "#121212"
SURFACE_COLOR = "#1B1B1B"
GRID_COLOR = "#2B2B2B"
TEXT_COLOR = "#F1F5F9"
MUTED_TEXT_COLOR = "#9CA3AF"
PRICE_COLOR = "#00E5FF"
DMA20_COLOR = "#FFD54F"
DMA50_COLOR = "#FF7043"
FORECAST_COLOR = "#00E676"
SUPPORT_COLOR = "#4FC3F7"
RESISTANCE_COLOR = "#FF5252"

UP_GREEN = "#00E676"
UP_GREEN_FILL = "#00C853"
DOWN_RED = "#FF5252"
DOWN_RED_FILL = "#D50000"
FLAT_GRAY = "#94A3B8"

DONUT_COLORS = [
    "#00E5FF",  # Equities
    "#FFD54F",  # Gold / Silver ETFs
    "#00E676",  # FD / RD / RBI Bonds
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


def _plot_green_red_segments(
    ax: plt.Axes,
    x_vals: Sequence[Any],
    y_vals: Sequence[float],
    *,
    linewidth: float = 2.2,
    zorder: int = 4,
) -> None:
    """Plot a price curve colored vivid Green on rising segments and vivid Red on falling segments."""
    if len(x_vals) < 2 or len(y_vals) < 2:
        if x_vals and y_vals:
            ax.scatter(x_vals, y_vals, color=UP_GREEN, s=36, zorder=zorder)
        return
    for i in range(1, len(x_vals)):
        seg_color = UP_GREEN if y_vals[i] >= y_vals[i - 1] else DOWN_RED
        ax.plot(
            [x_vals[i - 1], x_vals[i]],
            [y_vals[i - 1], y_vals[i]],
            color=seg_color,
            linewidth=linewidth,
            solid_capstyle="round",
            zorder=zorder,
        )


def _canvas_to_pil(fig: plt.Figure) -> Image.Image:
    """Capture current matplotlib figure RGBA buffer as a crisp RGB Pillow Image."""
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    return Image.fromarray(rgba).convert("RGB")


def _frames_to_gif(
    frames: list[Image.Image],
    *,
    filename: str,
    frame_ms: int = 115,
    end_pause_ms: int = 1400,
) -> io.BytesIO:
    """Encode identical-size RGB frames into an optimized in-memory looping GIF."""
    if not frames:
        raise ValueError("GIF must contain at least one frame.")
    quantized = [f.quantize(colors=96, method=Image.Quantize.MEDIANCUT) for f in frames]
    durations = [frame_ms] * max(0, len(quantized) - 1) + [end_pause_ms]
    buf = io.BytesIO()
    quantized[0].save(
        buf,
        format="GIF",
        save_all=True,
        append_images=quantized[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    buf.name = filename
    buf.seek(0)
    return buf


def _safe_span_limits(vals: Sequence[float], pad_ratio: float = 0.08) -> tuple[float, float]:
    lo = float(min(vals))
    hi = float(max(vals))
    span = hi - lo
    if span <= 1e-6:
        pad = max(1.0, abs(lo) * 0.02)
    else:
        pad = span * pad_ratio
    return lo - pad, hi + pad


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
    Render a high-resolution dark-mode Green/Red price + 15-day Ridge forecast PNG with
    daily Growth/Fall Green/Red bars into io.BytesIO.
    """
    hist_dates = _coerce_dates(dates)
    fc_dates = _coerce_dates(forecast_dates)
    hist_closes = [float(x) for x in closes]
    fc_prices = [float(x) for x in forecast_prices]

    if not hist_dates or not hist_closes:
        raise ValueError("Historical dates and closes must be non-empty.")

    window = min(120, len(hist_dates))
    hist_dates = hist_dates[-window:]
    hist_closes = hist_closes[-window:]
    dma20_slice = [float(v) if v is not None and not np.isnan(v) else np.nan for v in dma_20[-window:]]
    dma50_slice = [float(v) if v is not None and not np.isnan(v) else np.nan for v in dma_50[-window:]]

    deltas = [0.0] + [hist_closes[i] - hist_closes[i - 1] for i in range(1, len(hist_closes))]
    bar_colors = [UP_GREEN if d >= 0 else DOWN_RED for d in deltas]

    is_bull_fc = target_price >= current_price
    fc_color = UP_GREEN if is_bull_fc else DOWN_RED

    buf = io.BytesIO()
    with _CHART_LOCK:
        try:
            fig, (ax, ax_chg) = plt.subplots(
                2,
                1,
                figsize=(10.5, 6.4),
                dpi=150,
                sharex=True,
                gridspec_kw={"height_ratios": [3.0, 1.0], "hspace": 0.14},
            )
            fig.patch.set_facecolor(BG_COLOR)
            ax.set_facecolor(BG_COLOR)
            ax_chg.set_facecolor(BG_COLOR)

            # Green / Red segment coloring for price movement
            _plot_green_red_segments(ax, hist_dates, hist_closes, linewidth=2.1, zorder=4)
            # Proxy legend entries for Green Up / Red Down
            ax.plot([], [], color=UP_GREEN, linewidth=2.2, label="Price Rising (Green)")
            ax.plot([], [], color=DOWN_RED, linewidth=2.2, label="Price Falling (Red)")

            ax.plot(
                hist_dates,
                dma20_slice,
                color=DMA20_COLOR,
                linewidth=1.25,
                alpha=0.88,
                label="20-DMA",
                zorder=3,
            )
            ax.plot(
                hist_dates,
                dma50_slice,
                color=DMA50_COLOR,
                linewidth=1.25,
                alpha=0.88,
                label="50-DMA",
                zorder=3,
            )

            if fc_dates and fc_prices:
                stitched_dates = [hist_dates[-1]] + fc_dates
                stitched_prices = [hist_closes[-1]] + fc_prices
                ax.plot(
                    stitched_dates,
                    stitched_prices,
                    color=fc_color,
                    linewidth=2.3,
                    linestyle="--",
                    marker="o",
                    markersize=3.2,
                    label="15D Forecast",
                    zorder=5,
                )
                ax.fill_between(
                    stitched_dates,
                    [current_price] * len(stitched_dates),
                    stitched_prices,
                    color=fc_color,
                    alpha=0.14,
                    zorder=2,
                )
                ax.scatter([fc_dates[-1]], [fc_prices[-1]], color=fc_color, s=54, zorder=6)
                ax.annotate(
                    f"15D: {currency} {target_price:,.2f}",
                    xy=(fc_dates[-1], fc_prices[-1]),
                    xytext=(6, 6),
                    textcoords="offset points",
                    color=fc_color,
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
            subtitle_str = f"Signal: {signal.upper()}   •   RSI(14): {rsi:.1f}   •   Green/Red Growth & Fall View"

            ax.set_title(title_str, color=TEXT_COLOR, fontsize=12.5, fontweight="bold", pad=22, loc="left")
            ax.text(
                0.0,
                1.02,
                subtitle_str,
                transform=ax.transAxes,
                color=fc_color,
                fontsize=9.2,
                fontweight="bold",
            )
            ax.grid(True, color=GRID_COLOR, linestyle="--", linewidth=0.6, alpha=0.8)
            ax.tick_params(colors=MUTED_TEXT_COLOR, labelsize=8.5)
            ax.set_ylabel(f"Price ({currency})", color=MUTED_TEXT_COLOR, fontsize=9)
            for spine in ("top", "right"):
                ax.spines[spine].set_visible(False)
            for spine in ("bottom", "left"):
                ax.spines[spine].set_color(GRID_COLOR)

            legend = ax.legend(
                loc="upper left",
                facecolor=SURFACE_COLOR,
                edgecolor=GRID_COLOR,
                fontsize=7.8,
                ncol=2,
                labelcolor=TEXT_COLOR,
                framealpha=0.92,
            )
            for text_obj in legend.get_texts():
                text_obj.set_color(TEXT_COLOR)

            # Bottom subplot: Daily Green/Red Growth & Fall Bars
            ax_chg.axhline(0.0, color=MUTED_TEXT_COLOR, linewidth=0.8, alpha=0.7)
            ax_chg.bar(hist_dates, deltas, color=bar_colors, width=0.72, alpha=0.9)
            if fc_dates and fc_prices:
                fc_deltas = [fc_prices[0] - hist_closes[-1]] + [
                    fc_prices[i] - fc_prices[i - 1] for i in range(1, len(fc_prices))
                ]
                ax_chg.bar(
                    fc_dates,
                    fc_deltas,
                    color=[UP_GREEN if d >= 0 else DOWN_RED for d in fc_deltas],
                    width=0.62,
                    alpha=0.45,
                )
            ax_chg.set_ylabel("Day +/-", color=MUTED_TEXT_COLOR, fontsize=8.5)
            ax_chg.grid(True, color=GRID_COLOR, linestyle="--", linewidth=0.5, alpha=0.6)
            ax_chg.tick_params(colors=MUTED_TEXT_COLOR, labelsize=8)
            for spine in ("top", "right"):
                ax_chg.spines[spine].set_visible(False)
            for spine in ("bottom", "left"):
                ax_chg.spines[spine].set_color(GRID_COLOR)

            ax_chg.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
            fig.autofmt_xdate(rotation=25)

            fig.subplots_adjust(left=0.10, right=0.97, top=0.88, bottom=0.13)
            fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor=BG_COLOR)
            buf.name = f"{symbol}_forecast.png"
            buf.seek(0)
            return buf
        finally:
            plt.close("all")


def generate_growth_fall_chart(
    comparison: dict[str, Any],
    twin: dict[str, Any] | None = None,
) -> io.BytesIO:
    """
    Render a crisp static Green & Red Growth/Fall PNG graph for /search results.
    Shows rising/falling daily candles + price trajectory + daily +/- bars.
    """
    history = list(comparison.get("history") or [])
    if not history:
        raise ValueError("Company comparison history is required to build a Growth/Fall chart.")

    sym = str(comparison.get("symbol") or "STOCK")
    cur = str(comparison.get("currency") or "Rs")
    pts_chg = float(comparison.get("points_change") or 0.0)
    pct_chg = float(comparison.get("pct_change") or 0.0)

    labels = [str(h["date"])[-5:] for h in history]
    opens = [float(h.get("open", h["close"])) for h in history]
    highs = [float(h.get("high", h["close"])) for h in history]
    lows = [float(h.get("low", h["close"])) for h in history]
    closes = [float(h["close"]) for h in history]
    x = np.arange(len(history))
    deltas = [0.0] + [closes[i] - closes[i - 1] for i in range(1, len(closes))]

    overall_color = UP_GREEN if pts_chg >= 0 else DOWN_RED
    buf = io.BytesIO()

    with _CHART_LOCK:
        try:
            fig, (ax, ax_bar) = plt.subplots(
                2,
                1,
                figsize=(10.0, 6.0),
                dpi=145,
                sharex=True,
                gridspec_kw={"height_ratios": [2.8, 1.15], "hspace": 0.14},
            )
            fig.patch.set_facecolor(BG_COLOR)
            ax.set_facecolor(BG_COLOR)
            ax_bar.set_facecolor(BG_COLOR)

            # Plot Green/Red candlestick wicks & bodies + rising/falling connecting line
            for i in range(len(history)):
                is_up = closes[i] >= opens[i]
                col = UP_GREEN if is_up else DOWN_RED
                ax.plot([x[i], x[i]], [lows[i], highs[i]], color=col, linewidth=1.2, alpha=0.85, zorder=2)
                body_lo = min(opens[i], closes[i])
                body_h = max(abs(closes[i] - opens[i]), (max(highs) - min(lows)) * 0.008 or 0.25)
                ax.add_patch(
                    Rectangle((x[i] - 0.26, body_lo), 0.52, body_h, facecolor=col, edgecolor=col, alpha=0.88, zorder=3)
                )

            _plot_green_red_segments(ax, x, closes, linewidth=1.8, zorder=4)
            ax.axhline(float(comparison.get("prev_close") or closes[0]), color=DMA20_COLOR, linestyle=":", linewidth=1.1, alpha=0.8, label="Prev Close")

            if twin and twin.get("history"):
                twin_map = {str(h["date"]): float(h["close"]) for h in twin["history"]}
                twin_y = [twin_map.get(str(h["date"]), np.nan) for h in history]
                if any(not np.isnan(v) for v in twin_y):
                    ax.plot(x, twin_y, color=PRICE_COLOR, linestyle="--", linewidth=1.25, alpha=0.8, label=f"{twin['symbol']} (Twin)", zorder=5)

            ax.plot([], [], color=UP_GREEN, linewidth=4, label="Green = Rise")
            ax.plot([], [], color=DOWN_RED, linewidth=4, label="Red = Fall")

            ax.set_title(
                f"{sym}  |  Latest: {cur} {closes[-1]:,.2f}  ({pts_chg:+,.2f} pts / {pct_chg:+.2f}%)",
                color=TEXT_COLOR,
                fontsize=12.5,
                fontweight="bold",
                pad=20,
                loc="left",
            )
            ax.text(
                0.0,
                1.02,
                str(comparison.get("comparison_summary") or "Growth / Fall Chart"),
                transform=ax.transAxes,
                color=overall_color,
                fontsize=9.5,
                fontweight="bold",
            )
            ax.set_ylabel(f"Price ({cur})", color=MUTED_TEXT_COLOR, fontsize=9)
            ax.grid(True, color=GRID_COLOR, linestyle="--", linewidth=0.55, alpha=0.7)
            ax.tick_params(colors=MUTED_TEXT_COLOR, labelsize=8.5)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            for sp in ("bottom", "left"):
                ax.spines[sp].set_color(GRID_COLOR)

            leg = ax.legend(loc="upper left", facecolor=SURFACE_COLOR, edgecolor=GRID_COLOR, fontsize=8, ncol=2)
            for t in leg.get_texts():
                t.set_color(TEXT_COLOR)

            bar_colors = [UP_GREEN if d >= 0 else DOWN_RED for d in deltas]
            ax_bar.axhline(0.0, color=MUTED_TEXT_COLOR, linewidth=0.8)
            ax_bar.bar(x, deltas, color=bar_colors, width=0.62, alpha=0.9)
            ax_bar.set_ylabel("Daily +/-", color=MUTED_TEXT_COLOR, fontsize=8.5)
            ax_bar.grid(True, color=GRID_COLOR, linestyle="--", linewidth=0.5, alpha=0.6)
            ax_bar.tick_params(colors=MUTED_TEXT_COLOR, labelsize=8)
            for sp in ("top", "right"):
                ax_bar.spines[sp].set_visible(False)
            for sp in ("bottom", "left"):
                ax_bar.spines[sp].set_color(GRID_COLOR)

            step = max(1, len(labels) // 6)
            ticks = list(range(0, len(labels), step))
            if (len(labels) - 1) not in ticks:
                ticks.append(len(labels) - 1)
            ax_bar.set_xticks(ticks)
            ax_bar.set_xticklabels([labels[i] for i in ticks], rotation=20, color=MUTED_TEXT_COLOR, fontsize=8)

            fig.subplots_adjust(left=0.10, right=0.97, top=0.88, bottom=0.13)
            fig.savefig(buf, format="png", dpi=145, bbox_inches="tight", facecolor=BG_COLOR)
            buf.name = f"{sym}_growth_fall.png"
            buf.seek(0)
            return buf
        finally:
            plt.close("all")


def generate_growth_fall_animation_gif(
    comparison: dict[str, Any],
    twin: dict[str, Any] | None = None,
) -> io.BytesIO:
    """
    Render an animated looping GIF showing day-by-day Growth & Fall (Green rising / Red falling)
    curve + daily gain/loss bars for /search and company lookups.
    """
    history = list(comparison.get("history") or [])
    if not history:
        raise ValueError("Company history is required for animation.")

    sym = str(comparison.get("symbol") or "STOCK")
    cur = str(comparison.get("currency") or "Rs")
    prev_close = float(comparison.get("prev_close") or history[0]["close"])

    labels = [str(h["date"])[-5:] for h in history]
    closes = [float(h["close"]) for h in history]
    opens = [float(h.get("open", h["close"])) for h in history]
    n = len(closes)
    x = np.arange(n)
    deltas = [round(closes[0] - opens[0], 2)] + [round(closes[i] - closes[i - 1], 2) for i in range(1, n)]

    twin_closes: list[float] | None = None
    if twin and twin.get("history"):
        tmap = {str(h["date"]): float(h["close"]) for h in twin["history"]}
        mapped = [tmap.get(str(h["date"]), np.nan) for h in history]
        if any(not np.isnan(v) for v in mapped):
            twin_closes = mapped

    all_y = list(closes) + [prev_close]
    if twin_closes:
        all_y.extend([v for v in twin_closes if not np.isnan(v)])
    y_lo, y_hi = _safe_span_limits(all_y, pad_ratio=0.12)
    d_abs = max([abs(d) for d in deltas] + [1.0]) * 1.25

    # Build ~12-14 progressive frames + final highlighted frame
    if n <= 12:
        cutoffs = list(range(1, n + 1))
    else:
        cutoffs = sorted(set(np.linspace(2, n, 12, dtype=int).tolist() + [n]))

    frames: list[Image.Image] = []
    with _CHART_LOCK:
        try:
            fig, (ax, ax_bar) = plt.subplots(
                2,
                1,
                figsize=(7.6, 4.8),
                dpi=96,
                sharex=True,
                gridspec_kw={"height_ratios": [2.7, 1.15], "hspace": 0.16},
            )
            fig.subplots_adjust(left=0.12, right=0.96, top=0.84, bottom=0.13)
            fig.patch.set_facecolor(BG_COLOR)

            step_x = max(1, n // 5)
            ticks = list(range(0, n, step_x))
            if (n - 1) not in ticks:
                ticks.append(n - 1)

            for k in cutoffs:
                ax.clear()
                ax_bar.clear()
                ax.set_facecolor(BG_COLOR)
                ax_bar.set_facecolor(BG_COLOR)

                cur_x = x[:k]
                cur_y = closes[:k]
                cur_val = cur_y[-1]
                ref_prev = cur_y[-2] if k >= 2 else prev_close
                step_pts = cur_val - ref_prev
                step_pct = (step_pts / ref_prev * 100.0) if ref_prev else 0.0
                tip_color = UP_GREEN if step_pts >= 0 else DOWN_RED
                badge = f"GROWTH +{step_pts:,.2f} ({step_pct:+.2f}%)" if step_pts >= 0 else f"FALL {step_pts:,.2f} ({step_pct:+.2f}%)"

                ax.axhline(prev_close, color=DMA20_COLOR, linestyle=":", linewidth=1.0, alpha=0.75)
                if k == 1:
                    ax.plot([0], [cur_y[0]], marker="o", color=tip_color, markersize=7)
                else:
                    _plot_green_red_segments(ax, cur_x, cur_y, linewidth=2.5, zorder=4)
                    ax.fill_between(cur_x, y_lo, cur_y, color=tip_color, alpha=0.10, zorder=1)
                    ax.scatter([cur_x[-1]], [cur_y[-1]], color=tip_color, s=75, edgecolors=TEXT_COLOR, linewidths=1.2, zorder=6)

                if twin_closes and k >= 2:
                    ax.plot(cur_x, twin_closes[:k], color=PRICE_COLOR, linestyle="--", linewidth=1.2, alpha=0.75, zorder=3)

                ax.set_xlim(-0.5, max(1.0, n - 0.5))
                ax.set_ylim(y_lo, y_hi)
                ax.grid(True, color=GRID_COLOR, linestyle="--", linewidth=0.5, alpha=0.65)
                ax.tick_params(colors=MUTED_TEXT_COLOR, labelsize=8)
                ax.set_ylabel(f"Price ({cur})", color=MUTED_TEXT_COLOR, fontsize=8.5)
                for sp in ("top", "right"):
                    ax.spines[sp].set_visible(False)
                for sp in ("bottom", "left"):
                    ax.spines[sp].set_color(GRID_COLOR)

                ax.set_title(
                    f"{sym}  •  {labels[k - 1]}: {cur} {cur_val:,.2f}  |  {badge}",
                    color=tip_color,
                    fontsize=10.5,
                    fontweight="bold",
                    loc="left",
                    pad=10,
                )

                cur_deltas = deltas[:k]
                bcols = [UP_GREEN if d >= 0 else DOWN_RED for d in cur_deltas]
                ax_bar.axhline(0.0, color=MUTED_TEXT_COLOR, linewidth=0.8, alpha=0.7)
                ax_bar.bar(cur_x, cur_deltas, color=bcols, width=0.62, alpha=0.92, zorder=3)
                ax_bar.set_xlim(-0.5, max(1.0, n - 0.5))
                ax_bar.set_ylim(-d_abs, d_abs)
                ax_bar.set_ylabel("Day +/-", color=MUTED_TEXT_COLOR, fontsize=8)
                ax_bar.grid(True, color=GRID_COLOR, linestyle="--", linewidth=0.5, alpha=0.55)
                ax_bar.tick_params(colors=MUTED_TEXT_COLOR, labelsize=8)
                ax_bar.set_xticks(ticks)
                ax_bar.set_xticklabels([labels[i] for i in ticks], color=MUTED_TEXT_COLOR, fontsize=7.8)
                for sp in ("top", "right"):
                    ax_bar.spines[sp].set_visible(False)
                for sp in ("bottom", "left"):
                    ax_bar.spines[sp].set_color(GRID_COLOR)

                frames.append(_canvas_to_pil(fig))

            return _frames_to_gif(frames, filename=f"{sym}_growth_fall.gif", frame_ms=130, end_pause_ms=1500)
        finally:
            plt.close("all")


def generate_predict_animation_gif(
    *,
    symbol: str,
    dates: Sequence[datetime | str],
    closes: Sequence[float],
    forecast_dates: Sequence[datetime | str],
    forecast_prices: Sequence[float],
    signal: str,
    current_price: float,
    target_price: float,
    currency: str = "Rs",
) -> io.BytesIO:
    """
    Render an animated looping GIF for /predict: reveals recent Green/Red price movement
    and projects the 15-day forecast step-by-step.
    """
    hist_dates = _coerce_dates(dates)
    fc_dates = _coerce_dates(forecast_dates)
    hist_closes = [float(x) for x in closes]
    fc_prices = [float(x) for x in forecast_prices]
    if not hist_dates or not hist_closes:
        raise ValueError("Predict history cannot be empty.")

    win = min(45, len(hist_closes))
    h_dates = hist_dates[-win:]
    h_closes = hist_closes[-win:]
    all_dates = h_dates + fc_dates
    n_hist = len(h_dates)
    n_total = len(all_dates)
    x_all = np.arange(n_total)

    all_prices = h_closes + fc_prices
    y_lo, y_hi = _safe_span_limits(all_prices, pad_ratio=0.10)
    hist_deltas = [0.0] + [h_closes[i] - h_closes[i - 1] for i in range(1, n_hist)]
    fc_deltas = (
        [fc_prices[0] - h_closes[-1]] + [fc_prices[i] - fc_prices[i - 1] for i in range(1, len(fc_prices))]
        if fc_prices
        else []
    )
    d_abs = max([abs(d) for d in (hist_deltas + fc_deltas)] + [1.0]) * 1.25

    is_bull = target_price >= current_price
    fc_col = UP_GREEN if is_bull else DOWN_RED
    upside = ((target_price - current_price) / current_price * 100.0) if current_price else 0.0

    hist_cuts = np.linspace(max(2, n_hist // 6), n_hist, 7, dtype=int).tolist()
    fc_cuts = np.linspace(1, max(1, len(fc_prices)), min(6, max(1, len(fc_prices))), dtype=int).tolist() if fc_prices else []
    stage_frames: list[tuple[int, int]] = [(hc, 0) for hc in hist_cuts] + [(n_hist, fcc) for fcc in fc_cuts]

    step_x = max(1, n_total // 6)
    ticks = list(range(0, n_total, step_x))
    if (n_total - 1) not in ticks:
        ticks.append(n_total - 1)
    tick_labels = [all_dates[i].strftime("%d %b") for i in ticks]

    frames: list[Image.Image] = []
    with _CHART_LOCK:
        try:
            fig, (ax, ax_bar) = plt.subplots(
                2,
                1,
                figsize=(7.6, 4.8),
                dpi=96,
                sharex=True,
                gridspec_kw={"height_ratios": [2.7, 1.15], "hspace": 0.16},
            )
            fig.subplots_adjust(left=0.12, right=0.96, top=0.84, bottom=0.13)
            fig.patch.set_facecolor(BG_COLOR)

            for h_k, f_k in stage_frames:
                ax.clear()
                ax_bar.clear()
                ax.set_facecolor(BG_COLOR)
                ax_bar.set_facecolor(BG_COLOR)

                _plot_green_red_segments(ax, x_all[:h_k], h_closes[:h_k], linewidth=2.3, zorder=4)
                ax.axvline(n_hist - 0.5, color=MUTED_TEXT_COLOR, linestyle=":", linewidth=0.9, alpha=0.6)

                if f_k > 0 and fc_prices:
                    sx = [n_hist - 1] + list(range(n_hist, n_hist + f_k))
                    sy = [h_closes[-1]] + fc_prices[:f_k]
                    ax.plot(sx, sy, color=fc_col, linestyle="--", linewidth=2.5, zorder=5)
                    ax.fill_between(sx, [current_price] * len(sx), sy, color=fc_col, alpha=0.18, zorder=2)
                    ax.scatter([sx[-1]], [sy[-1]], color=fc_col, s=75, edgecolors=TEXT_COLOR, linewidths=1.2, zorder=6)
                    header = f"{symbol}  |  15D Forecast: {cur_str(currency)} {sy[-1]:,.2f} ({upside:+.2f}%)  •  {signal.upper()}"
                    h_col = fc_col
                else:
                    cur_v = h_closes[h_k - 1]
                    prev_v = h_closes[h_k - 2] if h_k >= 2 else cur_v
                    h_col = UP_GREEN if cur_v >= prev_v else DOWN_RED
                    ax.scatter([x_all[h_k - 1]], [cur_v], color=h_col, s=65, edgecolors=TEXT_COLOR, zorder=6)
                    header = f"{symbol}  |  History Trend: {cur_str(currency)} {cur_v:,.2f}"

                ax.set_xlim(-0.5, max(1.0, n_total - 0.5))
                ax.set_ylim(y_lo, y_hi)
                ax.grid(True, color=GRID_COLOR, linestyle="--", linewidth=0.5, alpha=0.65)
                ax.tick_params(colors=MUTED_TEXT_COLOR, labelsize=8)
                ax.set_ylabel(f"Price ({currency})", color=MUTED_TEXT_COLOR, fontsize=8.5)
                ax.set_title(header, color=h_col, fontsize=10.5, fontweight="bold", loc="left", pad=10)
                for sp in ("top", "right"):
                    ax.spines[sp].set_visible(False)
                for sp in ("bottom", "left"):
                    ax.spines[sp].set_color(GRID_COLOR)

                # Bottom Green/Red Growth & Fall bars
                ax_bar.axhline(0.0, color=MUTED_TEXT_COLOR, linewidth=0.8)
                d_hist = hist_deltas[:h_k]
                ax_bar.bar(x_all[:h_k], d_hist, color=[UP_GREEN if d >= 0 else DOWN_RED for d in d_hist], width=0.65, alpha=0.9)
                if f_k > 0 and fc_deltas:
                    d_fc = fc_deltas[:f_k]
                    ax_bar.bar(
                        list(range(n_hist, n_hist + f_k)),
                        d_fc,
                        color=[UP_GREEN if d >= 0 else DOWN_RED for d in d_fc],
                        width=0.62,
                        alpha=0.55,
                    )
                ax_bar.set_xlim(-0.5, max(1.0, n_total - 0.5))
                ax_bar.set_ylim(-d_abs, d_abs)
                ax_bar.set_ylabel("Day +/-", color=MUTED_TEXT_COLOR, fontsize=8)
                ax_bar.set_xticks(ticks)
                ax_bar.set_xticklabels(tick_labels, color=MUTED_TEXT_COLOR, fontsize=7.8)
                ax_bar.grid(True, color=GRID_COLOR, linestyle="--", linewidth=0.5, alpha=0.55)
                ax_bar.tick_params(colors=MUTED_TEXT_COLOR, labelsize=8)
                for sp in ("top", "right"):
                    ax_bar.spines[sp].set_visible(False)
                for sp in ("bottom", "left"):
                    ax_bar.spines[sp].set_color(GRID_COLOR)

                frames.append(_canvas_to_pil(fig))

            return _frames_to_gif(frames, filename=f"{symbol}_predict.gif", frame_ms=125, end_pause_ms=1500)
        finally:
            plt.close("all")


def cur_str(currency: str) -> str:
    return currency or "Rs"


def generate_daytrade_plan_animation_gif(plan: dict[str, Any]) -> io.BytesIO:
    """
    Render an animated looping GIF of 5-minute Green & Red candlesticks, Opening Range band,
    Green Profit Target Zone, and Red Stop-Loss Zone for /tradeplan day trades.
    """
    bars = list(plan.get("session_bars") or [])
    if not bars:
        raise ValueError("session_bars must be non-empty for day-trade animation.")

    sym = str(plan.get("symbol") or "STOCK")
    cur = str(plan.get("currency") or "Rs")
    entry = float(plan["entry_price"])
    stop = float(plan["stop_price"])
    target = float(plan["target_price"])
    or_high = float(plan.get("or_high") or entry)
    or_low = float(plan.get("or_low") or stop)
    status = str(plan.get("entry_status") or "PLAN")

    # Subsample slightly if > 48 candles so candlesticks stay legible on mobile screens
    if len(bars) > 48:
        step = max(1, len(bars) // 48)
        bars = bars[::step]
    n = len(bars)
    x = np.arange(n)

    all_y = [b["high"] for b in bars] + [b["low"] for b in bars] + [entry, stop, target, or_high, or_low]
    y_lo, y_hi = _safe_span_limits(all_y, pad_ratio=0.08)

    cutoffs = sorted(set(np.linspace(max(2, min(n, 3)), n, min(12, n), dtype=int).tolist() + [n]))
    step_x = max(1, n // 5)
    ticks = list(range(0, n, step_x))
    if (n - 1) not in ticks:
        ticks.append(n - 1)
    tick_labels = [str(bars[i].get("time_label") or i) for i in ticks]

    frames: list[Image.Image] = []
    with _CHART_LOCK:
        try:
            fig, ax = plt.subplots(figsize=(7.6, 4.6), dpi=96)
            fig.subplots_adjust(left=0.12, right=0.96, top=0.84, bottom=0.14)
            fig.patch.set_facecolor(BG_COLOR)

            for k in cutoffs:
                ax.clear()
                ax.set_facecolor(BG_COLOR)

                # Profit zone (Green) & Risk zone (Red) + OR band
                ax.axhspan(entry, target, color=UP_GREEN, alpha=0.09, zorder=1)
                ax.axhspan(stop, entry, color=DOWN_RED, alpha=0.09, zorder=1)
                ax.axhspan(or_low, or_high, color=DMA20_COLOR, alpha=0.08, zorder=1)

                ax.axhline(target, color=UP_GREEN, linestyle="--", linewidth=1.4, label=f"Target: {cur} {target:,.2f}", zorder=3)
                ax.axhline(entry, color=DMA20_COLOR, linestyle=":", linewidth=1.3, label=f"Entry: {cur} {entry:,.2f}", zorder=3)
                ax.axhline(stop, color=DOWN_RED, linestyle="--", linewidth=1.4, label=f"Stop: {cur} {stop:,.2f}", zorder=3)

                for i in range(k):
                    b = bars[i]
                    o, h, l, c = float(b["open"]), float(b["high"]), float(b["low"]), float(b["close"])
                    col = UP_GREEN if c >= o else DOWN_RED
                    ax.plot([i, i], [l, h], color=col, linewidth=1.1, zorder=4)
                    body_lo = min(o, c)
                    body_h = max(abs(c - o), (y_hi - y_lo) * 0.009)
                    ax.add_patch(Rectangle((i - 0.30, body_lo), 0.60, body_h, facecolor=col, edgecolor=col, alpha=0.92, zorder=5))

                last_b = bars[k - 1]
                cur_c = float(last_b["close"])
                h_col = UP_GREEN if cur_c >= entry else DOWN_RED
                ax.scatter([k - 1], [cur_c], color=h_col, s=55, edgecolors=TEXT_COLOR, zorder=6)

                ax.set_xlim(-0.7, max(1.0, n - 0.3))
                ax.set_ylim(y_lo, y_hi)
                ax.grid(True, color=GRID_COLOR, linestyle="--", linewidth=0.5, alpha=0.65)
                ax.set_xticks(ticks)
                ax.set_xticklabels(tick_labels, color=MUTED_TEXT_COLOR, fontsize=8)
                ax.tick_params(colors=MUTED_TEXT_COLOR, labelsize=8)
                ax.set_ylabel(f"Price ({cur})", color=MUTED_TEXT_COLOR, fontsize=8.5)
                ax.set_title(
                    f"Day Trade: {sym} ({status})  •  {last_b.get('time_label', '')}: {cur} {cur_c:,.2f}",
                    color=h_col,
                    fontsize=10.5,
                    fontweight="bold",
                    loc="left",
                    pad=12,
                )
                for sp in ("top", "right"):
                    ax.spines[sp].set_visible(False)
                for sp in ("bottom", "left"):
                    ax.spines[sp].set_color(GRID_COLOR)

                leg = ax.legend(loc="upper left", facecolor=SURFACE_COLOR, edgecolor=GRID_COLOR, fontsize=7.6)
                for t in leg.get_texts():
                    t.set_color(TEXT_COLOR)

                frames.append(_canvas_to_pil(fig))

            return _frames_to_gif(frames, filename=f"{sym}_daytrade.gif", frame_ms=130, end_pause_ms=1500)
        finally:
            plt.close("all")


def generate_timemachine_fan_chart(tm_result: dict[str, Any]) -> io.BytesIO:
    """
    Render a dark-mode Time Machine Monte Carlo intraday fan chart (with Green winners &
    Red losers plus Profit/Risk zones) into io.BytesIO without touching disk.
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
    med_color = UP_GREEN if p50[-1] >= entry else DOWN_RED

    buf = io.BytesIO()
    with _CHART_LOCK:
        try:
            fig, ax = plt.subplots(figsize=(10.5, 5.8), dpi=150)
            fig.patch.set_facecolor(BG_COLOR)
            ax.set_facecolor(BG_COLOR)

            # Profit (Green) and Stop (Red) target zones
            ax.axhspan(entry, target, color=UP_GREEN, alpha=0.06, zorder=0)
            ax.axhspan(stop, entry, color=DOWN_RED, alpha=0.06, zorder=0)

            for path in sample_paths[:50]:
                if len(path) == len(x):
                    p_col = UP_GREEN if path[-1] >= entry else DOWN_RED
                    ax.plot(x, path, color=p_col, linewidth=0.75, alpha=0.22, zorder=1)

            ax.fill_between(x, p5, p95, color=PRICE_COLOR, alpha=0.10, label="5th–95th %ile", zorder=2)
            ax.fill_between(x, p25, p75, color=PRICE_COLOR, alpha=0.20, label="25th–75th %ile", zorder=3)
            ax.plot(x, p50, color=med_color, linewidth=2.4, label="Median Path (Green/Red)", zorder=4)

            ax.axhline(target, color=UP_GREEN, linestyle="--", linewidth=1.6, label=f"Target {cur} {target:,.2f}", zorder=5)
            ax.axhline(entry, color=DMA20_COLOR, linestyle=":", linewidth=1.3, label=f"Entry {cur} {entry:,.2f}", zorder=5)
            ax.axhline(stop, color=DOWN_RED, linestyle="--", linewidth=1.6, label=f"Stop {cur} {stop:,.2f}", zorder=5)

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
                color=med_color,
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
            buf.name = f"{sym}_timemachine.png"
            buf.seek(0)
            return buf
        finally:
            plt.close("all")


def generate_timemachine_animation_gif(tm_result: dict[str, Any]) -> io.BytesIO:
    """
    Render an animated looping GIF of 10,000-replay Time Machine paths racing across the day
    in vivid Green (in profit) and Red (in loss).
    """
    labels = list(tm_result.get("time_labels") or [])
    bands = tm_result.get("bands") or {}
    p50 = bands.get("p50") or []
    if not labels or not p50:
        raise ValueError("Time Machine bands must be non-empty.")

    sym = str(tm_result.get("symbol") or "STOCK")
    cur = str(tm_result.get("currency") or "Rs")
    entry = float(tm_result["entry"])
    stop = float(tm_result["stop"])
    target = float(tm_result["target"])
    sample_paths = [p for p in (tm_result.get("sample_paths") or []) if len(p) == len(labels)][:30]

    n = len(labels)
    x = np.arange(n)
    all_y = [entry, stop, target] + list(bands.get("p5") or [stop]) + list(bands.get("p95") or [target])
    y_lo, y_hi = _safe_span_limits(all_y, pad_ratio=0.08)

    start_k = 2 if n <= 8 else min(n, 3)
    cutoffs = sorted(set(np.linspace(min(n, start_k), n, 12, dtype=int).tolist() + [n]))
    step_x = max(1, n // 5)
    ticks = list(range(0, n, step_x))
    if (n - 1) not in ticks:
        ticks.append(n - 1)

    t_pct = float(tm_result.get("target_first_pct") or 0.0)
    s_pct = float(tm_result.get("stop_first_pct") or 0.0)

    frames: list[Image.Image] = []
    with _CHART_LOCK:
        try:
            fig, ax = plt.subplots(figsize=(7.6, 4.6), dpi=96)
            fig.subplots_adjust(left=0.12, right=0.96, top=0.83, bottom=0.14)
            fig.patch.set_facecolor(BG_COLOR)

            for k in cutoffs:
                ax.clear()
                ax.set_facecolor(BG_COLOR)
                ax.axhspan(entry, target, color=UP_GREEN, alpha=0.07, zorder=0)
                ax.axhspan(stop, entry, color=DOWN_RED, alpha=0.07, zorder=0)

                cur_x = x[:k]
                green_now = 0
                for path in sample_paths:
                    cur_v = path[k - 1]
                    is_g = cur_v >= entry
                    if is_g:
                        green_now += 1
                    ax.plot(cur_x, path[:k], color=UP_GREEN if is_g else DOWN_RED, linewidth=0.95, alpha=0.35, zorder=2)

                med_y = p50[:k]
                med_col = UP_GREEN if med_y[-1] >= entry else DOWN_RED
                ax.plot(cur_x, med_y, color=med_col, linewidth=2.6, zorder=4)
                ax.scatter([cur_x[-1]], [med_y[-1]], color=med_col, s=65, edgecolors=TEXT_COLOR, zorder=5)

                ax.axhline(target, color=UP_GREEN, linestyle="--", linewidth=1.4, label=f"Target ({t_pct:.1f}%)", zorder=3)
                ax.axhline(entry, color=DMA20_COLOR, linestyle=":", linewidth=1.2, label=f"Entry {cur} {entry:,.2f}", zorder=3)
                ax.axhline(stop, color=DOWN_RED, linestyle="--", linewidth=1.4, label=f"Stop ({s_pct:.1f}%)", zorder=3)

                ax.set_xlim(0, max(1, n - 1))
                ax.set_ylim(y_lo, y_hi)
                ax.set_xticks(ticks)
                ax.set_xticklabels([labels[i] for i in ticks], color=MUTED_TEXT_COLOR, fontsize=8)
                ax.tick_params(colors=MUTED_TEXT_COLOR, labelsize=8)
                ax.grid(True, color=GRID_COLOR, linestyle="--", linewidth=0.5, alpha=0.6)
                ax.set_ylabel(f"Price ({cur})", color=MUTED_TEXT_COLOR, fontsize=8.5)
                ax.set_title(
                    f"Time Machine {sym} ({labels[k - 1]})  •  Target {t_pct:.1f}% (Green) vs Stop {s_pct:.1f}% (Red)",
                    color=med_col,
                    fontsize=10.2,
                    fontweight="bold",
                    loc="left",
                    pad=12,
                )
                for sp in ("top", "right"):
                    ax.spines[sp].set_visible(False)
                for sp in ("bottom", "left"):
                    ax.spines[sp].set_color(GRID_COLOR)

                leg = ax.legend(loc="upper left", facecolor=SURFACE_COLOR, edgecolor=GRID_COLOR, fontsize=7.6)
                for t in leg.get_texts():
                    t.set_color(TEXT_COLOR)

                frames.append(_canvas_to_pil(fig))

            return _frames_to_gif(frames, filename=f"{sym}_timemachine.gif", frame_ms=130, end_pause_ms=1500)
        finally:
            plt.close("all")


def generate_scanner_green_red_animation_gif(scan_res: dict[str, Any]) -> io.BytesIO:
    """
    Render an animated looping GIF of Green (Gainers) vs Red (Fallers) percentage bars
    for /scan day-trade scanner results.
    """
    combined: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in list(scan_res.get("hits") or []) + list(scan_res.get("top_movers") or []):
        sym = str(item.get("symbol") or "")
        if not sym or sym in seen:
            continue
        seen.add(sym)
        chg = item.get("chg_pct")
        if chg is None and item.get("pct_over") is not None:
            chg = item.get("pct_over")
        combined.append({"symbol": sym, "chg": float(chg or 0.0)})
        if len(combined) >= 8:
            break

    if not combined:
        raise ValueError("Scan result contains no symbols to chart.")

    combined.sort(key=lambda r: r["chg"])
    syms = [r["symbol"] for r in combined]
    vals = [r["chg"] for r in combined]
    x_abs = max([abs(v) for v in vals] + [1.0]) * 1.32
    y_pos = np.arange(len(syms))

    frames: list[Image.Image] = []
    n_steps = 10
    with _CHART_LOCK:
        try:
            fig, ax = plt.subplots(figsize=(7.6, 4.4), dpi=96)
            fig.subplots_adjust(left=0.22, right=0.95, top=0.83, bottom=0.14)
            fig.patch.set_facecolor(BG_COLOR)

            for step_i in range(1, n_steps + 1):
                frac = step_i / n_steps
                cur_vals = [v * frac for v in vals]
                cols = [UP_GREEN if v >= 0 else DOWN_RED for v in cur_vals]

                ax.clear()
                ax.set_facecolor(BG_COLOR)
                ax.axvline(0.0, color=MUTED_TEXT_COLOR, linewidth=0.9)
                ax.barh(y_pos, cur_vals, color=cols, height=0.58, alpha=0.92, zorder=3)

                for yi, cv in zip(y_pos, cur_vals):
                    offset = x_abs * 0.02 if cv >= 0 else -x_abs * 0.02
                    ha = "left" if cv >= 0 else "right"
                    ax.text(
                        cv + offset,
                        yi,
                        f"{cv:+.2f}%",
                        va="center",
                        ha=ha,
                        color=UP_GREEN if cv >= 0 else DOWN_RED,
                        fontsize=8.3,
                        fontweight="bold",
                    )

                ax.set_xlim(-x_abs, x_abs)
                ax.set_yticks(y_pos)
                ax.set_yticklabels(syms, color=TEXT_COLOR, fontsize=8.8, fontweight="bold")
                ax.set_xlabel("% Move Today (Red = Fall | Green = Growth)", color=MUTED_TEXT_COLOR, fontsize=8.5)
                ax.set_title(
                    f"Day-Trade Scanner — {scan_res.get('scope', 'Market')} (Green vs Red Movers)",
                    color=TEXT_COLOR,
                    fontsize=10.5,
                    fontweight="bold",
                    loc="left",
                    pad=12,
                )
                ax.grid(True, axis="x", color=GRID_COLOR, linestyle="--", linewidth=0.5, alpha=0.6)
                ax.tick_params(colors=MUTED_TEXT_COLOR, labelsize=8)
                for sp in ("top", "right"):
                    ax.spines[sp].set_visible(False)
                for sp in ("bottom", "left"):
                    ax.spines[sp].set_color(GRID_COLOR)

                frames.append(_canvas_to_pil(fig))

            return _frames_to_gif(frames, filename="scanner_movers.gif", frame_ms=105, end_pause_ms=1600)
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
    with _CHART_LOCK:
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
            buf.name = "allocation_plan.png"
            buf.seek(0)
            return buf
        finally:
            plt.close("all")
