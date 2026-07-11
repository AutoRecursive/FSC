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
                row = daily.loc[daily["direction"].eq(direction)].iloc[0]
                target_rows.append(
                    {
                        "signal_date": day,
                        "direction": direction,
                        "asset_group": row.asset_group,
                        "mapping_class": row.get("mapping_class", direction),
                        "target_weight": weight,
                    }
                )
    return MomentumBacktestResult(
        equity=pd.DataFrame(equity_rows),
        targets=pd.DataFrame(target_rows),
        turnover=total_turnover,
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
