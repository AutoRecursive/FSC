"""Look-ahead-safe signals and allocation for defensive ETF portfolios."""

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class AssetSpec:
    code: str
    name: str
    category: str
    industry: bool = False


@dataclass(frozen=True)
class DefensiveSettings:
    trend_days: int = 210
    enter_buffer: float = 0.01
    exit_buffer: float = -0.01
    volatility_days: int = 60
    covariance_days: int = 120
    target_volatility: float = 0.08
    correlation_limit: float = 0.6
    rebalance_band: float = 0.05

    def __post_init__(self) -> None:
        if self.trend_days <= 0 or self.volatility_days <= 1 or self.covariance_days <= 1:
            raise ValueError("lookback windows must be positive")
        if self.exit_buffer >= self.enter_buffer:
            raise ValueError("exit_buffer must be below enter_buffer")
        if not 0 < self.target_volatility < 1:
            raise ValueError("target_volatility must be in (0, 1)")


def trend_eligibility(prices: pd.DataFrame, settings: DefensiveSettings) -> pd.DataFrame:
    """Apply a lagged moving-average signal with entry/exit hysteresis."""
    if prices.empty:
        return pd.DataFrame(index=prices.index, columns=prices.columns, dtype=bool)
    numeric = prices.apply(pd.to_numeric, errors="coerce").sort_index()
    previous = numeric.shift(1)
    average = numeric.rolling(
        settings.trend_days, min_periods=settings.trend_days
    ).mean().shift(1)
    relative = previous / average - 1
    result = pd.DataFrame(False, index=numeric.index, columns=numeric.columns)
    for column in numeric:
        active = False
        states: list[bool] = []
        for value in relative[column]:
            if pd.isna(value):
                active = False
            elif not active and value > settings.enter_buffer:
                active = True
            elif active and value < settings.exit_buffer:
                active = False
            states.append(active)
        result[column] = states
    return result
