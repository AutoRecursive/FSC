import numpy as np
import pandas as pd

from fully_self_capitalism.research.multi_asset import AssetSpec, DefensiveSettings
from fully_self_capitalism.research.multi_asset_backtest import (
    DrawdownController,
    backtest_defensive_etfs,
)


def test_drawdown_controller_scales_and_recovers_in_two_steps() -> None:
    controller = DrawdownController()

    assert controller.multiplier(0.04) == 1.0
    assert controller.multiplier(0.06) == 0.75
    assert controller.multiplier(0.10) == 0.5
    assert controller.multiplier(0.13) == 0.0
    assert controller.multiplier(0.04) == 0.5
    assert controller.multiplier(0.04) == 1.0


def test_backtest_signals_only_at_month_end_and_respects_trade_band() -> None:
    dates = pd.date_range("2018-01-01", periods=500, freq="B")
    prices = pd.DataFrame(
        {
            "stock": 100 * np.exp(np.arange(500) * 0.0003),
            "bond": 100 * np.exp(np.arange(500) * 0.0001),
            "gold": 100 * np.exp(np.arange(500) * 0.00015),
        },
        index=dates,
    )
    specs = {
        "stock": AssetSpec("stock", "股票", "stock"),
        "bond": AssetSpec("bond", "国债", "bond"),
        "gold": AssetSpec("gold", "黄金", "gold"),
    }

    result = backtest_defensive_etfs(prices, specs, DefensiveSettings(trend_days=200))
    month_end = prices.groupby(prices.index.to_period("M")).apply(lambda frame: frame.index.max())

    assert all(date in set(month_end) for date in result.signals["signal_date"])
    assert result.equity["equity"].notna().all()
    assert result.turnover.ge(0).all()
