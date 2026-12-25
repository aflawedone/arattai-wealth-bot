"""Unit tests for post-Budget 2024 Indian capital gains & FD/RD tax engine."""

from __future__ import annotations

from datetime import date

import pytest

from app.services.tax_engine import (
    calculate_portfolio_symbol_tax,
    calculate_tax,
    infer_asset_type,
)


def test_equity_stcg_20_percent():
    res = calculate_tax(buy_price=1000, sell_price=1500, quantity=10, holding_days=200, asset_type="equity")
    assert res.gain_type == "STCG"
    assert res.gross_profit == 5000.0
    assert res.tax_rate_pct == 20.0
    assert res.exemption_applied == 0.0
    assert res.tax_amount == 1000.0
    assert res.net_profit == 4000.0
    assert res.net_take_home_value == 14000.0


def test_equity_ltcg_within_1_25L_exemption():
    # Gain = (2100 - 1500) * 50 = 30,000 <= 125,000 => 0 tax
    res = calculate_tax(buy_price=1500, sell_price=2100, quantity=50, holding_days=400, asset_type="equity")
    assert res.gain_type == "LTCG"
    assert res.gross_profit == 30000.0
    assert res.exemption_applied == 30000.0
    assert res.taxable_gain == 0.0
    assert res.tax_amount == 0.0
    assert res.net_profit == 30000.0


def test_equity_ltcg_above_1_25L_exemption():
    # Gain = (2000 - 1000) * 225 = 2,25,000 => taxable = 1,00,000 @ 12.5% = 12,500
    res = calculate_tax(buy_price=1000, sell_price=2000, quantity=225, holding_days=500, asset_type="equity")
    assert res.gain_type == "LTCG"
    assert res.gross_profit == 225000.0
    assert res.exemption_applied == 125000.0
    assert res.taxable_gain == 100000.0
    assert res.tax_rate_pct == 12.5
    assert res.tax_amount == 12500.0
    assert res.net_profit == 212500.0


def test_gold_etf_stcg_and_ltcg():
    stcg = calculate_tax(buy_price=50, sell_price=70, quantity=100, holding_days=180, asset_type="gold")
    assert stcg.gain_type == "STCG"
    assert stcg.tax_rate_pct == 30.0
    assert stcg.tax_amount == 600.0

    ltcg = calculate_tax(buy_price=50, sell_price=70, quantity=100, holding_days=400, asset_type="gold")
    assert ltcg.gain_type == "LTCG"
    assert ltcg.tax_rate_pct == 12.5
    assert ltcg.exemption_applied == 0.0
    assert ltcg.tax_amount == 250.0


def test_fd_interest_tax_and_tds_warning():
    high_fd = calculate_tax(buy_price=100, sell_price=150, quantity=1000, holding_days=365, asset_type="fd")
    assert high_fd.gain_type == "INTEREST"
    assert high_fd.gross_profit == 50000.0
    assert high_fd.tax_amount == 15000.0
    assert high_fd.tds_warning is True
    assert high_fd.tds_message is not None and "40,000" in high_fd.tds_message

    low_fd = calculate_tax(buy_price=100, sell_price=120, quantity=1000, holding_days=365, asset_type="fd")
    assert low_fd.gross_profit == 20000.0
    assert low_fd.tds_warning is False


def test_capital_loss_has_zero_tax():
    res = calculate_tax(buy_price=500, sell_price=400, quantity=10, holding_days=100, asset_type="equity")
    assert res.gain_type == "CAPITAL_LOSS"
    assert res.gross_profit == -1000.0
    assert res.tax_amount == 0.0
    assert res.net_profit == -1000.0


def test_portfolio_symbol_tax_shares_ltcg_exemption():
    holdings = [
        {"symbol": "INFY.NS", "asset_type": "equity", "buy_price": 1000.0, "quantity": 100.0, "buy_date": date(2023, 1, 1)},
        {"symbol": "INFY.NS", "asset_type": "equity", "buy_price": 1000.0, "quantity": 100.0, "buy_date": date(2023, 6, 1)},
    ]
    summary = calculate_portfolio_symbol_tax(holdings, current_price=2000.0, as_of_date=date(2025, 1, 1))
    # Total gain = 2,00,000; 1,25,000 exemption shared once => taxable = 75,000 @ 12.5% = 9,375
    assert summary["total_gross_profit"] == 200000.0
    assert summary["total_exemption_used"] == 125000.0
    assert summary["total_tax"] == 9375.0
    assert summary["total_net_profit"] == 190625.0


def test_infer_asset_type_and_validation():
    assert infer_asset_type("GOLDBEES.NS") == "gold"
    assert infer_asset_type("TCS.NS") == "equity"
    with pytest.raises(ValueError):
        calculate_tax(buy_price=0, sell_price=100, quantity=10, holding_days=10)
