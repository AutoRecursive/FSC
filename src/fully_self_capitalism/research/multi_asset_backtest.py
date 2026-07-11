"""Monthly close-to-close research backtest for defensive ETF allocation."""

from dataclasses import dataclass

import pandas as pd

from .multi_asset import AssetSpec, DefensiveSettings, allocate_risk_budget, trend_eligibility


class DrawdownController:
    def __init__(self) -> None:
        self._recovery_steps = 0

    def multiplier(self, drawdown: float) -> float:
        if drawdown > 0.12:
            self._recovery_steps = 2
            return 0.0
        if drawdown >= 0.08:
            return 0.5
        if drawdown >= 0.05:
            return 0.75
        if self._recovery_steps:
            self._recovery_steps -= 1
            return 0.5 if self._recovery_steps else 1.0
        return 1.0


@dataclass(frozen=True)
class MultiAssetResult:
    equity: pd.DataFrame
    weights: pd.DataFrame
    signals: pd.DataFrame
    turnover: pd.Series


def backtest_defensive_etfs(
    prices: pd.DataFrame,
    specs: dict[str, AssetSpec],
    settings: DefensiveSettings,
    *,
    cost_rate: float = 0.0006,
) -> MultiAssetResult:
    """Backtest monthly target weights; signals execute on the next observed session."""
    prices = prices.sort_index().apply(pd.to_numeric, errors="coerce")
    returns = prices.pct_change(fill_method=None).fillna(0)
    eligibility = trend_eligibility(prices, settings)
    signal_dates = set(
        pd.Series(prices.index, index=prices.index)
        .groupby(prices.index.to_period("M"))
        .max()
    )
    codes = list(prices.columns)
    current = pd.Series(0.0, index=[*codes, "cash"])
    current["cash"] = 1.0
    pending: pd.Series | None = None
    controller = DrawdownController()
    equity = 1.0
    peak = 1.0
    equity_rows: list[dict] = []
    weight_rows: list[dict] = []
    signal_rows: list[dict] = []
    turnover_values: list[float] = []

    for date in prices.index:
        turnover = 0.0
        if pending is not None:
            turnover = float((pending[codes] - current[codes]).abs().sum())
            current = pending
            pending = None
        daily_return = float((current[codes] * returns.loc[date, codes]).sum())
        equity *= 1 + daily_return - turnover * cost_rate
        peak = max(peak, equity)
        drawdown = 1 - equity / peak
        equity_rows.append({"date": date, "equity": equity, "drawdown": -drawdown})
        weight_rows.append({"date": date, **current.to_dict()})
        turnover_values.append(turnover)

        if date in signal_dates:
            target = allocate_risk_budget(
                returns.loc[:date], eligibility.loc[date], specs, settings
            )
            multiplier = controller.multiplier(drawdown)
            risk_codes = [
                code for code in codes if specs[code].category in {"stock", "gold"}
            ]
            released = float((target[risk_codes] * (1 - multiplier)).sum())
            target.loc[risk_codes] *= multiplier
            target["cash"] += released
            for code in codes:
                if abs(target[code] - current[code]) < settings.rebalance_band:
                    target[code] = current[code]
            target["cash"] = max(1 - float(target[codes].sum()), 0.0)
            pending = target
            signal_rows.append(
                {"signal_date": date, "drawdown": drawdown, "risk_multiplier": multiplier}
            )

    return MultiAssetResult(
        equity=pd.DataFrame(equity_rows),
        weights=pd.DataFrame(weight_rows),
        signals=pd.DataFrame(signal_rows),
        turnover=pd.Series(turnover_values, index=prices.index, name="turnover"),
    )
