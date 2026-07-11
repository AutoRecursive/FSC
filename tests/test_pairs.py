import numpy as np
import pandas as pd

from fully_self_capitalism.research.pairs import PairSettings, backtest_pair, summarize


def test_pair_backtest_is_lagged_and_finite() -> None:
    rng = np.random.default_rng(7)
    index = pd.date_range("2020-01-01", periods=400, freq="B")
    common = np.cumsum(rng.normal(0, 0.01, len(index)))
    residual = rng.normal(0, 0.015, len(index))
    prices = pd.DataFrame(
        {"left": 100 * np.exp(common + residual), "right": 100 * np.exp(common)}, index=index
    )
    settings = PairSettings(hedge_window=60, zscore_window=20)

    result = backtest_pair(prices, "left", "right", settings)
    metrics = summarize(result, settings)

    assert result["equity"].notna().all()
    assert np.isfinite(result["net_return"]).all()
    assert metrics["observations"] == len(prices)
    assert result.loc[result.index[0], "left_weight"] == 0


def test_future_price_change_does_not_change_past_signals() -> None:
    index = pd.date_range("2022-01-01", periods=220, freq="B")
    prices = pd.DataFrame(
        {
            "left": 100 + np.sin(np.arange(len(index)) / 4),
            "right": 100 + np.cos(np.arange(len(index)) / 6),
        },
        index=index,
    )
    settings = PairSettings(hedge_window=60, zscore_window=20)
    baseline = backtest_pair(prices, "left", "right", settings)
    changed = prices.copy()
    changed.iloc[-1, 0] *= 3
    rerun = backtest_pair(changed, "left", "right", settings)

    pd.testing.assert_series_equal(baseline["signal"].iloc[:-1], rerun["signal"].iloc[:-1])


def test_open_execution_uses_board_lots() -> None:
    rng = np.random.default_rng(11)
    index = pd.date_range("2021-01-01", periods=300, freq="B")
    common = np.cumsum(rng.normal(0, 0.005, len(index)))
    close = pd.DataFrame(
        {
            "left": 4 * np.exp(common + rng.normal(0, 0.02, len(index))),
            "right": 4 * np.exp(common),
        },
        index=index,
    )
    open_ = close * (1 + rng.normal(0, 0.001, close.shape))
    settings = PairSettings(hedge_window=60, zscore_window=20, lot_size=100)

    result = backtest_pair(close, "left", "right", settings, open_prices=open_)
    left_shares = result["left_weight"] * settings.capital / open_["left"]
    right_shares = result["right_weight"] * settings.capital / open_["right"]

    assert np.allclose(left_shares / settings.lot_size, np.round(left_shares / settings.lot_size))
    assert np.allclose(right_shares / settings.lot_size, np.round(right_shares / settings.lot_size))
