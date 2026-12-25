"""Indian post-Budget 2024 capital gains and fixed-income liquidation tax engine."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Optional
from zoneinfo import ZoneInfo

from app.config import settings

EQUITY_STCG_RATE = 0.20
EQUITY_LTCG_RATE = 0.125
EQUITY_LTCG_EXEMPTION = 125_000.0

GOLD_ETF_STCG_RATE = 0.30
GOLD_ETF_LTCG_RATE = 0.125

FD_RD_SLAB_RATE = 0.30
FD_TDS_ANNUAL_THRESHOLD = 40_000.0

LTCG_HOLDING_DAYS_THRESHOLD = 365  # > 12 months (> 365 days)


def normalize_asset_type(asset_type: str) -> str:
    """Normalize user-provided asset type strings into canonical buckets: equity | gold | fd."""
    cleaned = (asset_type or "equity").strip().lower()
    if cleaned in {"equity", "eq", "stock", "stocks", "share", "shares", "equity_mf"}:
        return "equity"
    if cleaned in {"gold", "silver", "gold_etf", "silver_etf", "etf", "goldetf", "silveretf"}:
        return "gold"
    if cleaned in {"fd", "rd", "bond", "bonds", "debt", "fixed_deposit", "recurring_deposit"}:
        return "fd"
    raise ValueError(
        f"Unsupported asset_type '{asset_type}'. Choose one of: equity, gold, fd."
    )


def infer_asset_type(symbol: str, db_asset_type: Optional[str] = None) -> str:
    """Infer tax asset category from DB field or ticker symbol."""
    if db_asset_type:
        try:
            return normalize_asset_type(db_asset_type)
        except ValueError:
            pass
    upper = (symbol or "").upper()
    if any(tag in upper for tag in ("GOLDBEES", "SILVERBEES", "GOLD", "SILVER")):
        return "gold"
    if any(tag in upper for tag in ("FD", "RD", "BOND", "RBI")):
        return "fd"
    return "equity"


@dataclass(frozen=True)
class TaxResult:
    """Structured output for Indian liquidation tax computation."""

    asset_type: str
    buy_price: float
    sell_price: float
    quantity: float
    holding_days: int
    invested_amount: float
    sale_value: float
    gross_profit: float
    gain_type: str
    tax_rate_pct: float
    exemption_applied: float
    taxable_gain: float
    tax_amount: float
    net_profit: float
    net_take_home_value: float
    tds_warning: bool
    tds_message: Optional[str]
    notes: str


def calculate_tax(
    buy_price: float,
    sell_price: float,
    quantity: float,
    holding_days: int,
    asset_type: str = "equity",
    ltcg_exemption_remaining: float = EQUITY_LTCG_EXEMPTION,
    slab_rate: float = FD_RD_SLAB_RATE,
) -> TaxResult:
    """
    Compute exact post-Budget 2024 Indian liquidation tax & net take-home profit.

    Rules implemented:
    - Listed Equity: STCG (<=365d) @ 20%; LTCG (>365d) @ 12.5% above Rs 1.25L annual exemption.
    - Gold/Silver ETF: STCG (<=365d) @ slab (30% est.); LTCG (>365d) @ 12.5%.
    - FD/RD: Interest/gain taxed at slab rate (30% est.) + TDS warning if annual interest > Rs 40,000.
    """
    if buy_price <= 0:
        raise ValueError("buy_price must be greater than 0.")
    if sell_price < 0:
        raise ValueError("sell_price cannot be negative.")
    if quantity <= 0:
        raise ValueError("quantity must be greater than 0.")
    if holding_days < 0:
        raise ValueError("holding_days cannot be negative.")

    canonical_asset = normalize_asset_type(asset_type)
    invested_amount = round(buy_price * quantity, 2)
    sale_value = round(sell_price * quantity, 2)
    gross_profit = round(sale_value - invested_amount, 2)

    exemption_applied = 0.0
    taxable_gain = 0.0
    tax_amount = 0.0
    tax_rate_pct = 0.0
    tds_warning = False
    tds_message: Optional[str] = None
    notes = ""

    if gross_profit <= 0:
        gain_type = "CAPITAL_LOSS" if canonical_asset != "fd" else "NO_GAIN"
        net_profit = gross_profit
        net_take_home_value = round(sale_value, 2)
        notes = (
            "No tax payable on a loss/zero-gain exit. Capital losses can be set off against "
            "eligible gains under Indian IT rules."
        )
        return TaxResult(
            asset_type=canonical_asset,
            buy_price=buy_price,
            sell_price=sell_price,
            quantity=quantity,
            holding_days=holding_days,
            invested_amount=invested_amount,
            sale_value=sale_value,
            gross_profit=gross_profit,
            gain_type=gain_type,
            tax_rate_pct=0.0,
            exemption_applied=0.0,
            taxable_gain=0.0,
            tax_amount=0.0,
            net_profit=net_profit,
            net_take_home_value=net_take_home_value,
            tds_warning=False,
            tds_message=None,
            notes=notes,
        )

    is_long_term = holding_days > LTCG_HOLDING_DAYS_THRESHOLD

    if canonical_asset == "equity":
        if is_long_term:
            gain_type = "LTCG"
            tax_rate_pct = EQUITY_LTCG_RATE * 100.0
            exemption_applied = round(min(gross_profit, max(0.0, ltcg_exemption_remaining)), 2)
            taxable_gain = round(max(0.0, gross_profit - exemption_applied), 2)
            tax_amount = round(taxable_gain * EQUITY_LTCG_RATE, 2)
            notes = (
                f"Post-Budget 2024 Equity LTCG (>365d): 12.5% above Rs 1,25,000 annual exemption "
                f"(Exemption used: Rs {exemption_applied:,.2f})."
            )
        else:
            gain_type = "STCG"
            tax_rate_pct = EQUITY_STCG_RATE * 100.0
            taxable_gain = gross_profit
            tax_amount = round(taxable_gain * EQUITY_STCG_RATE, 2)
            notes = "Post-Budget 2024 Equity STCG (<=365d): Flat 20% under Sec 111A."

    elif canonical_asset == "gold":
        if is_long_term:
            gain_type = "LTCG"
            tax_rate_pct = GOLD_ETF_LTCG_RATE * 100.0
            taxable_gain = gross_profit
            tax_amount = round(taxable_gain * GOLD_ETF_LTCG_RATE, 2)
            notes = "Post-Budget 2024 Listed Gold/Silver ETF LTCG (>365d): 12.5% without indexation."
        else:
            gain_type = "STCG"
            tax_rate_pct = slab_rate * 100.0
            taxable_gain = gross_profit
            tax_amount = round(taxable_gain * slab_rate, 2)
            notes = f"Gold/Silver ETF STCG (<=365d): Taxed at estimated slab rate ({tax_rate_pct:.0f}%)."

    else:  # canonical_asset == "fd"
        gain_type = "INTEREST"
        tax_rate_pct = slab_rate * 100.0
        taxable_gain = gross_profit
        tax_amount = round(taxable_gain * slab_rate, 2)

        effective_days = max(1, holding_days)
        annualized_interest = (
            gross_profit if effective_days <= 365 else gross_profit * (365.0 / effective_days)
        )
        if annualized_interest > FD_TDS_ANNUAL_THRESHOLD:
            tds_warning = True
            tds_message = (
                f"TDS Warning: Estimated annual interest (Rs {annualized_interest:,.2f}/yr) exceeds "
                f"Rs {FD_TDS_ANNUAL_THRESHOLD:,.0f} (10% TDS u/s 194A; Rs 50,000 limit for seniors)."
            )
        notes = f"FD/RD Interest Income: Taxed at estimated slab rate ({tax_rate_pct:.0f}%)."

    net_profit = round(gross_profit - tax_amount, 2)
    net_take_home_value = round(sale_value - tax_amount, 2)

    return TaxResult(
        asset_type=canonical_asset,
        buy_price=buy_price,
        sell_price=sell_price,
        quantity=quantity,
        holding_days=holding_days,
        invested_amount=invested_amount,
        sale_value=sale_value,
        gross_profit=gross_profit,
        gain_type=gain_type,
        tax_rate_pct=tax_rate_pct,
        exemption_applied=exemption_applied,
        taxable_gain=taxable_gain,
        tax_amount=tax_amount,
        net_profit=net_profit,
        net_take_home_value=net_take_home_value,
        tds_warning=tds_warning,
        tds_message=tds_message,
        notes=notes,
    )


def calculate_portfolio_symbol_tax(
    holdings: list[Any],
    current_price: float,
    as_of_date: Optional[date] = None,
) -> dict[str, Any]:
    """
    Compute lot-by-lot and aggregate liquidation tax for saved holdings of a symbol.

    Shares the Rs 1,25,000 annual Equity LTCG exemption across LTCG equity lots.
    """
    if as_of_date is None:
        as_of_date = datetime.now(ZoneInfo(settings.TIMEZONE)).date()

    exemption_remaining = EQUITY_LTCG_EXEMPTION
    lot_results: list[dict[str, Any]] = []

    total_invested = 0.0
    total_sale_value = 0.0
    total_gross_profit = 0.0
    total_tax = 0.0
    total_exemption_used = 0.0
    tds_warnings: list[str] = []

    for h in holdings:
        buy_price = float(h.buy_price if hasattr(h, "buy_price") else h["buy_price"])
        quantity = float(h.quantity if hasattr(h, "quantity") else h["quantity"])
        buy_date_val = h.buy_date if hasattr(h, "buy_date") else h["buy_date"]
        if isinstance(buy_date_val, str):
            buy_date_val = date.fromisoformat(buy_date_val)
        symbol = h.symbol if hasattr(h, "symbol") else h.get("symbol", "")
        raw_type = h.asset_type if hasattr(h, "asset_type") else h.get("asset_type")
        asset_cat = infer_asset_type(symbol, raw_type)

        days = max(0, (as_of_date - buy_date_val).days)
        res = calculate_tax(
            buy_price=buy_price,
            sell_price=current_price,
            quantity=quantity,
            holding_days=days,
            asset_type=asset_cat,
            ltcg_exemption_remaining=exemption_remaining,
        )
        if asset_cat == "equity" and res.gain_type == "LTCG":
            exemption_remaining = max(0.0, exemption_remaining - res.exemption_applied)

        total_invested += res.invested_amount
        total_sale_value += res.sale_value
        total_gross_profit += res.gross_profit
        total_tax += res.tax_amount
        total_exemption_used += res.exemption_applied
        if res.tds_warning and res.tds_message:
            tds_warnings.append(res.tds_message)

        lot_results.append(
            {
                "buy_date": buy_date_val.isoformat(),
                "holding_days": days,
                "quantity": quantity,
                "buy_price": buy_price,
                "result": res,
            }
        )

    total_net_profit = round(total_gross_profit - total_tax, 2)
    return {
        "current_price": current_price,
        "lots": lot_results,
        "total_invested": round(total_invested, 2),
        "total_sale_value": round(total_sale_value, 2),
        "total_gross_profit": round(total_gross_profit, 2),
        "total_exemption_used": round(total_exemption_used, 2),
        "total_tax": round(total_tax, 2),
        "total_net_profit": total_net_profit,
        "net_take_home_value": round(total_sale_value - total_tax, 2),
        "tds_warnings": tds_warnings,
    }
