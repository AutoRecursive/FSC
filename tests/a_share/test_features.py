import numpy as np
import pandas as pd

from fully_self_capitalism.a_share.features import (
    compute_features,
    compute_market_regime,
    compute_risk_exposure,
)
from fully_self_capitalism.a_share.models import StrategySettings


def _market_frame() -> pd.DataFrame:
    dates = pd.date_range("2020-01-01", periods=260, freq="B")
    frames = []
    for number, slope in enumerate((0.05, 0.03, -0.01)):
        close = 10 + number + np.arange(len(dates)) * slope
        frames.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "code": f"sh.60000{number}",
                    "close": close,
                    "volume": 1_000_000 + number * 100_000,
                    "industry": "汽车" if number == 0 else "银行",
                    "tradable": True,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def test_future_prices_do_not_change_past_scores() -> None:
    frame = _market_frame()
    settings = StrategySettings()
    baseline = compute_features(frame, settings)
    changed = frame.copy()
    last_date = changed["date"].max()
    changed.loc[changed["date"] == last_date, "close"] *= 10
    actual = compute_features(changed, settings)

    columns = ["date", "code", "momentum", "volatility", "score"]
    pd.testing.assert_frame_equal(
        baseline.loc[baseline["date"] < last_date, columns].reset_index(drop=True),
        actual.loc[actual["date"] < last_date, columns].reset_index(drop=True),
    )


def test_future_prices_do_not_change_past_industry_strength() -> None:
    frame = _market_frame()
    baseline = compute_features(frame, StrategySettings())
    changed = frame.copy()
    last_date = changed["date"].max()
    changed.loc[changed["date"] == last_date, "close"] *= 4

    actual = compute_features(changed, StrategySettings())

    columns = ["date", "code", "industry_strength_rank"]
    pd.testing.assert_frame_equal(
        baseline.loc[baseline["date"] < last_date, columns].reset_index(drop=True),
        actual.loc[actual["date"] < last_date, columns].reset_index(drop=True),
    )


def test_market_regime_uses_only_prices_before_signal_date() -> None:
    dates = pd.date_range("2022-01-01", periods=220, freq="B")
    index_close = pd.Series(np.arange(220) + 100.0, index=dates)
    baseline = compute_market_regime(index_close, 200)
    changed = index_close.copy()
    changed.iloc[-1] = 1.0

    changed_regime = compute_market_regime(changed, 200)
    pd.testing.assert_series_equal(baseline.iloc[:-1], changed_regime.iloc[:-1])
    assert bool(baseline.iloc[-1])


def test_listing_age_filters_new_stocks() -> None:
    frame = _market_frame().loc[lambda value: value["code"] == "sh.600000"]

    result = compute_features(frame, StrategySettings())

    assert result.iloc[248]["listing_days"] == 249
    assert not bool(result.iloc[248]["tradable"])
    assert result.iloc[249]["listing_days"] == 250
    assert bool(result.iloc[249]["tradable"])


def test_three_level_risk_exposure() -> None:
    dates = pd.date_range("2019-01-01", periods=330, freq="B")
    settings = StrategySettings()

    def frame_with_slope(slope: float) -> pd.DataFrame:
        return pd.concat(
            [
                pd.DataFrame(
                    {
                        "date": dates,
                        "code": f"sh.600{number:03d}",
                        "close": 20 + number + np.arange(len(dates)) * slope,
                    }
                )
                for number in range(20)
            ],
            ignore_index=True,
        )

    rising_index = pd.Series(100 + np.arange(len(dates)) * 0.1, index=dates)
    falling_index = pd.Series(200 - np.arange(len(dates)) * 0.1, index=dates)

    strong = compute_risk_exposure(frame_with_slope(0.02), rising_index, settings)
    neutral = compute_risk_exposure(frame_with_slope(-0.02), rising_index, settings)
    weak = compute_risk_exposure(frame_with_slope(-0.02), falling_index, settings)

    assert strong.iloc[-1] == 1.0
    assert neutral.iloc[-1] == 0.5
    assert weak.iloc[-1] == 0.0
