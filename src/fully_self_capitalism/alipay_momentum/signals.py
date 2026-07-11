"""Lag-safe multi-horizon direction momentum signals."""

import numpy as np
import pandas as pd


def _compound(values: pd.Series, window: int) -> pd.Series:
    return (1 + values).rolling(window, min_periods=window).apply(np.prod, raw=True) - 1


def build_momentum_features(
    history: pd.DataFrame, horizons: tuple[int, ...] = (5, 10, 20, 40, 60, 120)
) -> pd.DataFrame:
    """Build group-relative and absolute signals using returns through date t."""
    required = {"date", "direction", "asset_group", "direction_return"}
    missing = required.difference(history.columns)
    if missing:
        raise ValueError(f"missing momentum columns: {sorted(missing)}")
    if not horizons or any(value <= 0 for value in horizons):
        raise ValueError("horizons must be positive")
    frame = history.copy().sort_values(["direction", "date"]).reset_index(drop=True)
    benchmark = frame.groupby(["date", "asset_group"])["direction_return"].transform("mean")
    frame["relative_daily"] = frame["direction_return"] - benchmark
    for horizon in horizons:
        frame[f"relative_momentum_{horizon}"] = frame.groupby("direction", group_keys=False)[
            "relative_daily"
        ].transform(lambda values, window=horizon: _compound(values, window))
        frame[f"absolute_momentum_{horizon}"] = frame.groupby("direction", group_keys=False)[
            "direction_return"
        ].transform(lambda values, window=horizon: _compound(values, window))
    frame["synthetic_nav"] = frame.groupby("direction")["direction_return"].transform(
        lambda values: (1 + values).cumprod()
    )
    for window in (120, 200):
        average = frame.groupby("direction", group_keys=False)["synthetic_nav"].transform(
            lambda values, size=window: values.rolling(size, min_periods=size).mean()
        )
        frame[f"above_ma_{window}"] = frame["synthetic_nav"] > average
    return frame.sort_values(["date", "asset_group", "direction"]).reset_index(drop=True)
