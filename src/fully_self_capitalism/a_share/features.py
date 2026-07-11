"""Look-ahead-safe price features for cross-sectional ranking."""

import numpy as np
import pandas as pd

from .models import StrategySettings


def compute_market_regime(index_close: pd.Series, window: int) -> pd.Series:
    """Return whether the index was above its moving average before each signal date."""
    if window <= 0:
        raise ValueError("window must be positive")
    close = pd.to_numeric(index_close, errors="coerce")
    previous_close = close.shift(1)
    previous_average = close.rolling(window, min_periods=window).mean().shift(1)
    return (previous_close > previous_average).fillna(False).astype(bool)


def compute_features(frame: pd.DataFrame, settings: StrategySettings) -> pd.DataFrame:
    """Compute lagged momentum, risk, liquidity, and their daily cross-sectional score."""
    required = {"date", "code", "close", "volume"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")

    result = frame.copy()
    result["date"] = pd.to_datetime(result["date"])
    result["close"] = pd.to_numeric(result["close"], errors="coerce")
    result["volume"] = pd.to_numeric(result["volume"], errors="coerce")
    result = result.sort_values(["code", "date"]).reset_index(drop=True)
    grouped_close = result.groupby("code", sort=False)["close"]

    recent = grouped_close.shift(settings.skip_days + 1)
    past = grouped_close.shift(settings.lookback_days + 1)
    result["momentum"] = recent / past - 1

    returns = grouped_close.pct_change(fill_method=None)
    lagged_returns = returns.groupby(result["code"], sort=False).shift(1)
    result["volatility"] = (
        lagged_returns.groupby(result["code"], sort=False)
        .rolling(settings.volatility_days, min_periods=settings.volatility_days)
        .std()
        .reset_index(level=0, drop=True)
    )

    lagged_amount = (result["close"] * result["volume"]).groupby(
        result["code"], sort=False
    ).shift(1)
    result["average_amount"] = (
        lagged_amount.groupby(result["code"], sort=False)
        .rolling(settings.liquidity_days, min_periods=settings.liquidity_days)
        .mean()
        .reset_index(level=0, drop=True)
    )

    daily = result.groupby("date", sort=False)
    result["momentum_rank"] = daily["momentum"].rank(pct=True, method="average")
    result["volatility_rank"] = daily["volatility"].rank(pct=True, method="average")
    result["liquidity_rank"] = daily["average_amount"].rank(pct=True, method="average")
    result["score"] = 0.6 * result["momentum_rank"] + 0.4 * (
        1 - result["volatility_rank"]
    )
    valid = np.isfinite(result[["momentum", "volatility", "average_amount"]]).all(axis=1)
    source_tradable = result.get("tradable", pd.Series(True, index=result.index)).astype(bool)
    result["tradable"] = source_tradable & valid
    return result.sort_values(["date", "code"]).reset_index(drop=True)
