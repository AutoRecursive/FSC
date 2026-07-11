import numpy as np
import pandas as pd

from fully_self_capitalism.research.fund_allocation_backtest import backtest_funds


def _prices() -> pd.DataFrame:
    dates = pd.date_range("2018-01-01", periods=700, freq="B")
    return pd.DataFrame(
        {
            "stock": 100 * np.exp(np.arange(700) * 0.0003),
            "bond": 100 * np.exp(np.arange(700) * 0.0001),
            "gold": 100 * np.exp(np.arange(700) * 0.00015),
            "money": 100 * np.exp(np.arange(700) * 0.00005),
        },
        index=dates,
    )


def test_monthly_and_weekly_modes_use_expected_signal_dates() -> None:
    prices = _prices()
    monthly = backtest_funds(prices, "monthly")
    weekly = backtest_funds(prices, "weekly")
    month_ends = set(
        prices.groupby(prices.index.to_period("M")).apply(lambda frame: frame.index.max())
    )
    week_ends = set(
        prices.groupby(prices.index.to_period("W-FRI")).apply(lambda frame: frame.index.max())
    )

    assert set(monthly.signals) <= month_ends
    assert set(weekly.signals) <= week_ends


def test_buffered_weekly_mode_trades_no_more_than_two_assets_per_signal() -> None:
    result = backtest_funds(_prices(), "weekly_buffered")

    assert result.signal_log["changed_assets"].max() <= 2
    assert result.equity["equity"].notna().all()
