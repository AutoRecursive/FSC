"""Lag-safe sector predictors, forward labels, and deterministic time splits."""

from collections.abc import Iterable

import numpy as np
import pandas as pd

from .models import TimeSplit


def make_time_split(dates: Iterable[pd.Timestamp]) -> TimeSplit:
    """Split common trading dates into chronological 60/20/20 partitions."""
    index = pd.DatetimeIndex(dates).drop_duplicates().sort_values()
    if len(index) < 5:
        raise ValueError("at least five dates are required")
    train_position = max(int(len(index) * 0.60) - 1, 0)
    validation_position = max(int(len(index) * 0.80) - 1, train_position + 1)
    return TimeSplit(
        train_end=index[train_position].date(),
        validation_end=index[validation_position].date(),
        test_end=index[-1].date(),
    )


def _compounded(values: pd.Series, window: int) -> pd.Series:
    return (1 + values).rolling(window, min_periods=window).apply(np.prod, raw=True) - 1


def _forward_compounded(values: pd.Series, horizon: int) -> pd.Series:
    shifted = pd.concat([values.shift(-offset) for offset in range(1, horizon + 1)], axis=1)
    return (1 + shifted).prod(axis=1, min_count=horizon) - 1


def build_features(
    proxies: pd.DataFrame, market_returns: pd.Series, horizons: tuple[int, ...]
) -> pd.DataFrame:
    """Build predictors through date t and labels strictly after date t."""
    required = {"date", "sector", "sector_return"}
    missing = required.difference(proxies.columns)
    if missing:
        raise ValueError(f"missing feature columns: {sorted(missing)}")
    frame = proxies.copy().sort_values(["sector", "date"]).reset_index(drop=True)
    market = market_returns.copy()
    market.index = pd.to_datetime(market.index)
    frame["market_return"] = frame["date"].map(market)
    frame["relative_daily"] = frame["sector_return"] - frame["market_return"]
    market_volatility = market.rolling(20, min_periods=20).std()
    frame["market_volatility"] = frame["date"].map(market_volatility)

    grouped = frame.groupby("sector", group_keys=False)["relative_daily"]
    for horizon in horizons:
        frame[f"relative_return_{horizon}"] = grouped.transform(
            lambda values, window=horizon: _compounded(values, window)
        )
        frame[f"forward_relative_{horizon}"] = grouped.transform(
            lambda values, window=horizon: _forward_compounded(values, window)
        )
    return frame.sort_values(["date", "sector"]).reset_index(drop=True)


def split_masks(frame: pd.DataFrame, split: TimeSplit, purge: int = 20) -> dict[str, pd.Series]:
    """Return split masks with a date purge before train and validation boundaries."""
    dates = pd.DatetimeIndex(frame["date"].drop_duplicates()).sort_values()
    train_end = pd.Timestamp(split.train_end)
    validation_end = pd.Timestamp(split.validation_end)
    train_dates = dates[dates <= train_end]
    validation_dates = dates[(dates > train_end) & (dates <= validation_end)]
    test_dates = dates[dates > validation_end]
    return {
        "train": frame["date"].isin(train_dates[:-purge] if len(train_dates) > purge else []),
        "validation": frame["date"].isin(
            validation_dates[:-purge] if len(validation_dates) > purge else []
        ),
        "test": frame["date"].isin(test_dates),
    }
