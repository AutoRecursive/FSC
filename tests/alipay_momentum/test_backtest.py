import pandas as pd

from fully_self_capitalism.alipay_momentum.backtest import (
    apply_minimum_holding_period,
    backtest_static,
)
from fully_self_capitalism.research.fund_execution import FundFeeModel


def test_static_allocation_drifts_as_buy_and_hold_without_daily_rebalancing():
    dates = pd.bdate_range("2024-01-02", periods=2)
    features = pd.DataFrame(
        [
            {"date": day, "direction": direction, "direction_return": value}
            for day in dates
            for direction, value in (("stock", 0.10), ("bond", 0.0))
        ]
    )
    result = backtest_static(
        features,
        {"stock": 0.5, "bond": 0.5},
        start=dates[0],
        end=dates[-1],
        fees=FundFeeModel(annual_service_rate=0),
    )
    assert result.equity.iloc[-1].equity == 1.105


def test_target_keeps_under_thirty_day_position_and_scales_new_buys():
    adjusted = apply_minimum_holding_period(
        {"old": 0.6, "money:cash": 0.4},
        {"new": 1.0},
        {"old": 20, "money:cash": 20},
    )
    assert adjusted == {"old": 0.6, "new": 0.4}


def test_target_can_replace_position_after_thirty_calendar_days():
    adjusted = apply_minimum_holding_period(
        {"old": 1.0},
        {"new": 1.0},
        {"old": 22},
    )
    assert adjusted == {"new": 1.0}
