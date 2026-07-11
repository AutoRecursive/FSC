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


def compute_risk_exposure(
    frame: pd.DataFrame, index_close: pd.Series, settings: StrategySettings
) -> pd.Series:
    """Map lagged trend, breadth, and volatility conditions to 100/50/0% exposure."""
    required = {"date", "code", "close"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    bars = frame.loc[:, ["date", "code", "close"]].copy()
    bars["date"] = pd.to_datetime(bars["date"])
    bars = bars.sort_values(["code", "date"])
    grouped = bars.groupby("code", sort=False)["close"]
    previous = grouped.shift(1)
    average = (
        grouped.rolling(settings.breadth_window, min_periods=settings.breadth_window)
        .mean()
        .reset_index(level=0, drop=True)
        .groupby(bars["code"], sort=False)
        .shift(1)
    )
    bars["above_average"] = previous > average
    breadth = bars.groupby("date")["above_average"].mean()

    index = pd.to_numeric(index_close, errors="coerce").sort_index()
    trend = compute_market_regime(index, settings.market_ma_days)
    lagged_returns = index.pct_change().shift(1)
    volatility = lagged_returns.rolling(
        settings.risk_volatility_window,
        min_periods=settings.risk_volatility_window,
    ).std()
    threshold = volatility.rolling(
        settings.risk_percentile_window,
        min_periods=settings.risk_percentile_window,
    ).quantile(settings.risk_volatility_quantile)
    volatility_ok = volatility <= threshold

    dates = index.index
    conditions = trend.reindex(dates, fill_value=False).astype(int)
    conditions += breadth.reindex(dates, fill_value=0).ge(0.5).astype(int)
    conditions += volatility_ok.reindex(dates, fill_value=False).astype(int)
    return conditions.map({0: 0.0, 1: 0.0, 2: 0.5, 3: 1.0}).astype(float)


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
    if "listing_days" in frame:
        result["listing_days"] = pd.to_numeric(result["listing_days"], errors="coerce")
    else:
        result["listing_days"] = result.groupby("code").cumcount() + 1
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
    if "industry" not in result:
        result["industry"] = "未知"
    industry_strength = (
        result.groupby(["date", "industry"], as_index=False)["momentum"]
        .median()
        .rename(columns={"momentum": "industry_strength"})
    )
    industry_strength["industry_strength_rank"] = industry_strength.groupby("date")[
        "industry_strength"
    ].rank(pct=True, method="average")
    result = result.merge(industry_strength, on=["date", "industry"], how="left")
    valid = np.isfinite(result[["momentum", "volatility", "average_amount"]]).all(axis=1)
    source_tradable = result.get("tradable", pd.Series(True, index=result.index)).astype(bool)
    old_enough = result["listing_days"].ge(settings.minimum_listing_days)
    result["tradable"] = source_tradable & valid & old_enough
    return result.sort_values(["date", "code"]).reset_index(drop=True)
