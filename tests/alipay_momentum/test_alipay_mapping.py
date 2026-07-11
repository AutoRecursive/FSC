from datetime import date

import pandas as pd

from fully_self_capitalism.alipay_momentum.execution import plan_alipay_orders
from fully_self_capitalism.alipay_momentum.recommendation import build_action_sheet


def test_monthly_strategy_does_not_redeem_under_thirty_days_without_risk_exit():
    positions = pd.DataFrame(
        {"direction": ["a_share:沪深300"], "value": [60_000.0], "holding_days": [20]}
    )
    targets = pd.DataFrame({"direction": ["a_share:沪深300"], "target_weight": [0.3]})
    result = plan_alipay_orders(positions, targets, portfolio_value=100_000, risk_exit=False)
    assert result.loc[0, "action"] == "hold_fee_block"
    assert result.loc[0, "amount"] == 0


def test_risk_exit_pays_actual_short_holding_redemption_fee():
    positions = pd.DataFrame(
        {"direction": ["a_share:沪深300"], "value": [60_000.0], "holding_days": [5]}
    )
    targets = pd.DataFrame({"direction": ["a_share:沪深300"], "target_weight": [0.0]})
    result = plan_alipay_orders(positions, targets, portfolio_value=100_000, risk_exit=True)
    assert result.loc[0, "action"] == "redeem"
    assert result.loc[0, "estimated_redemption_fee"] == 900.0
    assert result.loc[0, "settlement_days"] == 2


def test_recommendation_contains_direction_not_unverified_product_name():
    targets = pd.DataFrame(
        {
            "direction": ["a_share:沪深300"],
            "mapping_class": ["沪深300指数/ETF联接"],
            "target_weight": [0.5],
            "reason": ["60日相对动量进入Top-2"],
        }
    )
    positions = pd.DataFrame(
        {"direction": ["a_share:沪深300"], "value": [30_000.0], "holding_days": [45]}
    )
    sheet = build_action_sheet(
        targets, positions, portfolio_value=100_000, as_of=date(2026, 7, 10)
    )
    assert sheet.loc[0, "mapping_class"] == "沪深300指数/ETF联接"
    assert sheet.loc[0, "action"] == "subscribe"
    assert sheet.loc[0, "amount"] == 20_000.0
    assert "product_name" not in sheet
