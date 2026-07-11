import numpy as np
import pandas as pd

from fully_self_capitalism.research.multi_asset import DefensiveSettings, trend_eligibility


def test_trend_eligibility_requires_history_and_uses_hysteresis() -> None:
    dates = pd.date_range("2020-01-01", periods=250, freq="B")
    values = [100.0] * 215 + [103.0] * 15 + [100.0] * 10 + [95.0] * 10
    prices = pd.DataFrame({"stock": values}, index=dates)
    settings = DefensiveSettings(trend_days=200)

    eligible = trend_eligibility(prices, settings)["stock"]

    assert not bool(eligible.iloc[199])
    assert bool(eligible.iloc[220])
    assert bool(eligible.iloc[235])
    assert not bool(eligible.iloc[-1])


def test_future_price_does_not_change_past_eligibility() -> None:
    dates = pd.date_range("2020-01-01", periods=230, freq="B")
    prices = pd.DataFrame({"stock": 100 + np.arange(230) * 0.1}, index=dates)
    baseline = trend_eligibility(prices, DefensiveSettings(trend_days=200))
    prices.iloc[-1, 0] *= 0.2

    changed = trend_eligibility(prices, DefensiveSettings(trend_days=200))

    pd.testing.assert_frame_equal(baseline.iloc[:-1], changed.iloc[:-1])
