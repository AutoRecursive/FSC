import numpy as np
import pandas as pd
import pytest

from fully_self_capitalism.research.multi_asset import (
    AssetSpec,
    DefensiveSettings,
    allocate_risk_budget,
    trend_eligibility,
)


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


def test_risk_budget_respects_caps_and_target_volatility() -> None:
    rng = np.random.default_rng(8)
    returns = pd.DataFrame(
        {
            "broad": rng.normal(0, 0.018, 180),
            "industry": rng.normal(0, 0.025, 180),
            "bond": rng.normal(0, 0.004, 180),
            "gold": rng.normal(0, 0.012, 180),
        }
    )
    specs = {
        "broad": AssetSpec("broad", "宽基", "stock"),
        "industry": AssetSpec("industry", "芯片", "stock", industry=True),
        "bond": AssetSpec("bond", "国债", "bond"),
        "gold": AssetSpec("gold", "黄金", "gold"),
    }

    weights = allocate_risk_budget(
        returns,
        pd.Series(True, index=returns.columns),
        specs,
        DefensiveSettings(target_volatility=0.5),
    )

    assert weights.drop("cash").max() <= 0.3 + 1e-12
    assert weights[["broad", "industry"]].sum() <= 0.6 + 1e-12
    assert weights["industry"] <= 0.2 + 1e-12
    assert 0.2 - 1e-12 <= weights["bond"] <= 0.8 + 1e-12
    assert weights["gold"] <= 0.2 + 1e-12
    assert weights["cash"] < 0.25
    assert weights.sum() == pytest.approx(1.0)
    covariance = returns.cov() * 252
    risky = weights.drop("cash")
    volatility = float(np.sqrt(risky @ covariance.loc[risky.index, risky.index] @ risky))
    assert volatility <= 0.5 + 1e-12
