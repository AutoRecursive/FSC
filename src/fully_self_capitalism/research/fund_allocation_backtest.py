"""Comparison backtest for low-maintenance four-slot retail fund portfolios."""

from dataclasses import dataclass

import pandas as pd

from .fund_execution import FundFeeModel
from .multi_asset import DefensiveSettings, trend_eligibility
from .simple_fund_allocation import ASSETS, dynamic_target, fixed_target


@dataclass(frozen=True)
class FundBacktestResult:
    equity: pd.DataFrame
    weights: pd.DataFrame
    signals: list[pd.Timestamp]
    signal_log: pd.DataFrame


def _signal_dates(index: pd.DatetimeIndex, mode: str) -> set[pd.Timestamp]:
    periods = index.to_period("Q" if mode == "fixed" else "M" if mode == "monthly" else "W-FRI")
    return set(pd.Series(index, index=index).groupby(periods).max())


def backtest_funds(
    prices: pd.DataFrame,
    mode: str,
    *,
    fees: FundFeeModel | None = None,
) -> FundBacktestResult:
    if mode not in {"fixed", "monthly", "weekly", "weekly_buffered"}:
        raise ValueError("unsupported mode")
    fees = fees or FundFeeModel()
    prices = prices[ASSETS].sort_index().apply(pd.to_numeric, errors="coerce")
    returns = prices.pct_change(fill_method=None).fillna(0)
    eligibility = trend_eligibility(prices, DefensiveSettings())
    dates = _signal_dates(prices.index, mode)
    current = pd.Series({"stock": 0.0, "bond": 0.0, "gold": 0.0, "money": 1.0})
    pending: pd.Series | None = None
    holding_days = {asset: 0 for asset in ASSETS}
    equity = 1.0
    peak = 1.0
    equity_rows: list[dict] = []
    weight_rows: list[dict] = []
    logs: list[dict] = []

    for date in prices.index:
        transaction_fee = 0.0
        if pending is not None:
            for asset in ASSETS:
                reduction = max(current[asset] - pending[asset], 0.0)
                transaction_fee += reduction * fees.redemption_rate(holding_days[asset])
                if pending[asset] > current[asset]:
                    holding_days[asset] = 0
            current = pending
            pending = None
        service_fee = fees.daily_service_fee(equity * float(current.drop("money").sum()))
        equity *= 1 + float((current * returns.loc[date]).sum()) - transaction_fee
        equity -= service_fee
        peak = max(peak, equity)
        drawdown = 1 - equity / peak
        for asset in ASSETS:
            if current[asset] > 0:
                holding_days[asset] += 1
        equity_rows.append({"date": date, "equity": equity, "drawdown": -drawdown})
        weight_rows.append({"date": date, **current.to_dict()})

        if date not in dates:
            continue
        target = fixed_target() if mode == "fixed" else dynamic_target(
            returns.loc[:date], eligibility.loc[date]
        )
        if drawdown >= 0.10:
            multiplier = 0.0
        elif drawdown >= 0.08:
            multiplier = 0.5
        elif drawdown >= 0.05:
            multiplier = 0.75
        else:
            multiplier = 1.0
        released = float(target[["stock", "gold"]].sum() * (1 - multiplier))
        target[["stock", "gold"]] *= multiplier
        target["money"] += released
        changed = 0
        if mode == "weekly_buffered":
            desired = target.copy()
            target = current.copy()
            differences = (desired - current).abs().sort_values(ascending=False)
            for asset in differences.index:
                forced = drawdown >= 0.10
                can_sell = desired[asset] >= current[asset] or holding_days[asset] >= 14 or forced
                if differences[asset] >= 0.10 and can_sell and changed < 2:
                    target[asset] = desired[asset]
                    changed += 1
            target["money"] += 1 - float(target.sum())
        else:
            changed = int(((target - current).abs() > 1e-12).sum())
        pending = target
        logs.append({"signal_date": date, "changed_assets": changed, "drawdown": drawdown})

    return FundBacktestResult(
        equity=pd.DataFrame(equity_rows),
        weights=pd.DataFrame(weight_rows),
        signals=[row["signal_date"] for row in logs],
        signal_log=pd.DataFrame(logs),
    )
