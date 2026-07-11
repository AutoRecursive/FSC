"""Low-frequency direction backtest with conservative off-exchange fund fees."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from fully_self_capitalism.research.fund_execution import FundFeeModel

from .strategy import MomentumCandidate


@dataclass(frozen=True)
class MomentumBacktestResult:
    equity: pd.DataFrame
    targets: pd.DataFrame
    turnover: float
    fees: float


def apply_minimum_holding_period(
    current: dict[str, float],
    target: dict[str, float],
    holding_sessions: dict[str, int],
) -> dict[str, float]:
    """Keep under-30-day reductions and fit new targets into the remaining budget."""
    blocked = {
        direction: weight
        for direction, weight in current.items()
        if weight > target.get(direction, 0.0)
        and not direction.startswith("money:")
        and int(holding_sessions.get(direction, 0) * 7 / 5) < 30
    }
    available = max(1 - sum(blocked.values()), 0.0)
    desired = {
        direction: weight
        for direction, weight in target.items()
        if direction not in blocked and weight > 0
    }
    desired_total = sum(desired.values())
    scaled = (
        {direction: weight * available / desired_total for direction, weight in desired.items()}
        if desired_total
        else {}
    )
    return {**blocked, **scaled}


def _signal_dates(dates: pd.DatetimeIndex, frequency: str) -> set[pd.Timestamp]:
    period = dates.to_period("M" if frequency == "monthly" else "2M")
    return set(pd.Series(dates, index=dates).groupby(period).max())


def _target_weights(
    day: pd.DataFrame,
    candidate: MomentumCandidate,
    current: dict[str, float],
    drawdown: float,
) -> dict[str, float]:
    signal = f"relative_momentum_{candidate.lookback}"
    absolute = f"absolute_momentum_{candidate.lookback}"
    stocks = day.loc[day["asset_group"].eq("a_share")].dropna(subset=[signal])
    if candidate.trend_window:
        stocks = stocks.loc[stocks[f"above_ma_{candidate.trend_window}"]]
    stocks = stocks.loc[stocks[absolute].gt(0)].sort_values(signal, ascending=False)
    ranking = stocks["direction"].tolist()
    retained = [
        direction
        for direction in current
        if direction in ranking[: candidate.top_k + candidate.buffer]
        and direction.startswith("a_share:")
    ][: candidate.top_k]
    selected = (
        retained
        + [direction for direction in ranking if direction not in retained][
            : max(candidate.top_k - len(retained), 0)
        ]
    )

    stock_budget = candidate.stock_budget
    if candidate.risk_reduction and drawdown <= -0.10:
        stock_budget *= 0.5
    if not selected:
        stock_budget = 0.0
    target = {direction: stock_budget / len(selected) for direction in selected}
    defensive_budget = 1 - stock_budget
    for group, fraction in (("bond", 0.75), ("gold_commodity", 0.15)):
        choices = day.loc[day["asset_group"].eq(group)].dropna(subset=[absolute])
        if not choices.empty:
            leader = choices.nlargest(1, absolute).iloc[0]["direction"]
            target[leader] = target.get(leader, 0.0) + defensive_budget * fraction
    unallocated = 1 - sum(target.values())
    money = day.loc[day["asset_group"].eq("money")]
    if unallocated > 0:
        money_direction = money.iloc[0]["direction"] if not money.empty else "money:cash"
        target[money_direction] = unallocated
    return target


def backtest_candidate(
    features: pd.DataFrame,
    candidate: MomentumCandidate,
    *,
    start: pd.Timestamp,
    end: pd.Timestamp,
    fees: FundFeeModel | None = None,
) -> MomentumBacktestResult:
    """Apply month-end signals on the following NAV session and charge holding fees."""
    fees = fees or FundFeeModel()
    frame = features.loc[features["date"].between(start, end)].copy()
    dates = pd.DatetimeIndex(frame["date"].unique()).sort_values()
    if len(dates) < 2:
        raise ValueError("backtest range is too short")
    signal_dates = _signal_dates(dates, candidate.frequency)
    current: dict[str, float] = {}
    holding_sessions: dict[str, int] = {}
    pending: dict[str, float] | None = None
    equity = 1.0
    peak = 1.0
    total_turnover = 0.0
    total_fees = 0.0
    equity_rows = []
    target_rows = []
    for day in dates:
        daily = frame.loc[frame["date"].eq(day)]
        if pending is not None:
            pending = apply_minimum_holding_period(current, pending, holding_sessions)
            directions = set(current).union(pending)
            transaction_fee = 0.0
            for direction in directions:
                reduction = max(current.get(direction, 0.0) - pending.get(direction, 0.0), 0.0)
                increase = max(pending.get(direction, 0.0) - current.get(direction, 0.0), 0.0)
                total_turnover += reduction + increase
                if reduction:
                    calendar_days = int(holding_sessions.get(direction, 0) * 7 / 5)
                    transaction_fee += reduction * fees.redemption_rate(calendar_days)
                if increase:
                    holding_sessions[direction] = 0
            total_fees += transaction_fee * equity
            equity *= 1 - transaction_fee
            current = pending
            pending = None
        returns = daily.set_index("direction")["direction_return"].to_dict()
        portfolio_return = sum(
            weight * returns.get(direction, 0.0) for direction, weight in current.items()
        )
        service_fee = fees.daily_service_fee(equity * sum(current.values()))
        total_fees += service_fee
        equity = equity * (1 + portfolio_return) - service_fee
        peak = max(peak, equity)
        drawdown = equity / peak - 1
        for direction, weight in current.items():
            if weight > 0:
                holding_sessions[direction] = holding_sessions.get(direction, 0) + 1
        equity_rows.append({"date": day, "equity": equity, "drawdown": drawdown})
        if day in signal_dates:
            pending = _target_weights(daily, candidate, current, drawdown)
            for direction, weight in pending.items():
                rows = daily.loc[daily["direction"].eq(direction)]
                asset_group = "money" if rows.empty else rows.iloc[0].asset_group
                mapping_class = (
                    "货币基金/余额宝"
                    if rows.empty
                    else rows.iloc[0].get("mapping_class", direction)
                )
                target_rows.append(
                    {
                        "signal_date": day,
                        "direction": direction,
                        "asset_group": asset_group,
                        "mapping_class": mapping_class,
                        "target_weight": weight,
                    }
                )
    return MomentumBacktestResult(
        equity=pd.DataFrame(equity_rows),
        targets=pd.DataFrame(target_rows),
        turnover=total_turnover,
        fees=total_fees,
    )


def backtest_static(
    features: pd.DataFrame,
    weights: dict[str, float],
    *,
    start: pd.Timestamp,
    end: pd.Timestamp,
    fees: FundFeeModel | None = None,
) -> MomentumBacktestResult:
    """Buy and hold a fixed, direction-level fund allocation over one window."""
    if sum(weights.values()) > 1 + 1e-12 or any(value < 0 for value in weights.values()):
        raise ValueError("static weights must be non-negative and sum to at most one")
    fees = fees or FundFeeModel()
    frame = features.loc[features["date"].between(start, end)]
    dates = pd.DatetimeIndex(frame["date"].unique()).sort_values()
    component_values = dict(weights)
    cash = 1 - sum(weights.values())
    peak = 1.0
    total_fees = 0.0
    rows = []
    for day in dates:
        returns = (
            frame.loc[frame["date"].eq(day)].set_index("direction")["direction_return"].to_dict()
        )
        for direction in component_values:
            component_values[direction] *= 1 + returns.get(direction, 0.0)
        invested = sum(component_values.values())
        service_fee = fees.daily_service_fee(invested)
        total_fees += service_fee
        if invested > 0:
            fee_multiplier = 1 - service_fee / invested
            component_values = {
                direction: value * fee_multiplier for direction, value in component_values.items()
            }
        equity = cash + sum(component_values.values())
        peak = max(peak, equity)
        rows.append({"date": day, "equity": equity, "drawdown": equity / peak - 1})
    return MomentumBacktestResult(
        equity=pd.DataFrame(rows),
        targets=pd.DataFrame(),
        turnover=float(sum(weights.values())),
        fees=total_fees,
    )


def summarize_backtest(result: MomentumBacktestResult) -> dict[str, float]:
    values = result.equity.set_index("date")["equity"]
    returns = values.pct_change().dropna()
    years = max((values.index[-1] - values.index[0]).days / 365.25, 1 / 365.25)
    annual_return = float(values.iloc[-1] ** (1 / years) - 1)
    max_drawdown = float((values / values.cummax() - 1).min())
    volatility = float(returns.std() * np.sqrt(252)) if len(returns) > 1 else 0.0
    sharpe = float(returns.mean() / returns.std() * np.sqrt(252)) if returns.std() else 0.0
    calmar = annual_return / abs(max_drawdown) if max_drawdown else 0.0
    return {
        "annual_return": annual_return,
        "annual_volatility": volatility,
        "max_drawdown": max_drawdown,
        "calmar": calmar,
        "sharpe": sharpe,
        "turnover": result.turnover,
        "fees": result.fees,
        "total_return": float(values.iloc[-1] - 1),
    }
