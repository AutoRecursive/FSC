"""Look-ahead-safe signals and allocation for defensive ETF portfolios."""

from dataclasses import dataclass

import numpy as np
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


def _scale_group(weights: pd.Series, members: list[str], cap: float) -> None:
    total = float(weights.reindex(members, fill_value=0).sum())
    if total > cap and total > 0:
        weights.loc[members] *= cap / total


def allocate_risk_budget(
    returns: pd.DataFrame,
    eligible: pd.Series,
    specs: dict[str, AssetSpec],
    settings: DefensiveSettings,
) -> pd.Series:
    """Allocate inverse-volatility weights under category and portfolio-risk caps."""
    columns = [code for code in returns.columns if bool(eligible.get(code, False))]
    weights = pd.Series(0.0, index=[*returns.columns, "cash"])
    if not columns:
        weights["cash"] = 1.0
        return weights
    sample = returns[columns].tail(max(settings.volatility_days, settings.covariance_days))
    volatility = sample.tail(settings.volatility_days).std() * np.sqrt(252)
    valid = volatility.loc[lambda values: values.gt(0) & values.notna()]
    if valid.empty:
        weights["cash"] = 1.0
        return weights
    inverse = 1 / valid
    weights.loc[valid.index] = (inverse / inverse.sum()).clip(upper=0.3)

    stock = [code for code in valid.index if specs[code].category == "stock"]
    bonds = [code for code in valid.index if specs[code].category == "bond"]
    gold = [code for code in valid.index if specs[code].category == "gold"]
    industry = [code for code in stock if specs[code].industry]
    _scale_group(weights, industry, 0.2)
    _scale_group(weights, stock, 0.6)
    _scale_group(weights, bonds, 0.8)
    _scale_group(weights, gold, 0.2)

    bond_total = float(weights[bonds].sum())
    if bonds and bond_total < 0.2:
        for code in bonds:
            addition = min(0.2 - bond_total, 0.3 - weights[code])
            weights[code] += max(addition, 0)
            bond_total = float(weights[bonds].sum())
            if bond_total >= 0.2:
                break

    # Redistribute weight clipped by asset/category caps instead of silently turning it into cash.
    for _ in range(20):
        remaining = 1 - float(weights.drop("cash").sum())
        if remaining <= 1e-10:
            break
        capacities: dict[str, float] = {}
        for code in valid.index:
            spec = specs[code]
            category_members = {
                "stock": stock,
                "bond": bonds,
                "gold": gold,
            }[spec.category]
            category_cap = {"stock": 0.6, "bond": 0.8, "gold": 0.2}[spec.category]
            capacity = min(
                0.3 - weights[code],
                category_cap - float(weights[category_members].sum()),
            )
            if spec.industry:
                capacity = min(capacity, 0.2 - float(weights[industry].sum()))
            if capacity > 1e-10:
                capacities[code] = capacity
        if not capacities:
            break
        preference = inverse.reindex(capacities).clip(lower=0)
        proposed = remaining * preference / preference.sum()
        for code, amount in proposed.items():
            weights[code] += min(float(amount), capacities[code])

    active = weights.drop("cash").loc[lambda values: values.gt(0)]
    covariance = sample[active.index].tail(settings.covariance_days).cov() * 252
    portfolio_volatility = float(np.sqrt(active @ covariance @ active))
    if portfolio_volatility > settings.target_volatility:
        risk_assets = [code for code in active.index if specs[code].category in {"stock", "gold"}]
        weights.loc[risk_assets] *= settings.target_volatility / portfolio_volatility
        active = weights.drop("cash").loc[lambda values: values.gt(0)]
        covariance = sample[active.index].tail(settings.covariance_days).cov() * 252
        revised = float(np.sqrt(active @ covariance @ active))
        if revised > settings.target_volatility:
            weights.loc[active.index] *= settings.target_volatility / revised

    weights["cash"] = max(1 - float(weights.drop("cash").sum()), 0.0)
    total = float(weights.sum())
    if total > 1 + 1e-12:
        weights /= total
    return weights
