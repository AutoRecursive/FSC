"""Next-open, whole-lot ETF sector-rotation backtest."""

from dataclasses import dataclass

import pandas as pd

from fully_self_capitalism.a_share.execution import Broker
from fully_self_capitalism.a_share.models import CostModel


@dataclass(frozen=True)
class RotationBacktestResult:
    equity: pd.DataFrame
    fills: pd.DataFrame
    holdings: pd.DataFrame


def backtest_rotation(
    bars: pd.DataFrame,
    scores: pd.DataFrame,
    model: str,
    *,
    horizon: int,
    capital: float,
    top_k: int = 3,
    costs: CostModel | None = None,
) -> RotationBacktestResult:
    """Rebalance Top-K signals no earlier than the following available open."""
    del horizon
    score_column = f"{model}_score"
    market = bars.copy().sort_values(["date", "symbol"])
    dates = pd.DatetimeIndex(market["date"].unique()).sort_values()
    next_date = {dates[index]: dates[index + 1] for index in range(len(dates) - 1)}
    orders: dict[pd.Timestamp, list[str]] = {}
    for signal_date, group in scores.dropna(subset=[score_column]).groupby("date"):
        execution_date = next_date.get(pd.Timestamp(signal_date))
        if execution_date is not None:
            leaders = group.nlargest(top_k, score_column)["representative_symbol"].tolist()
            orders[execution_date] = leaders

    broker = Broker(
        capital,
        costs or CostModel(sell_stamp_tax=0.0),
        lot_size=100,
    )
    fill_rows: list[dict[str, object]] = []
    equity_rows: list[dict[str, object]] = []
    holding_rows: list[dict[str, object]] = []
    last_close: dict[str, float] = {}
    for day in dates:
        broker.start_day()
        daily = market.loc[market["date"].eq(day)].set_index("symbol")
        if day in orders:
            targets = set(orders[day])
            for symbol, position in list(broker.positions.items()):
                if position.total and symbol not in targets and symbol in daily.index:
                    row = daily.loc[symbol]
                    fill = broker.sell(symbol, position.total, row.open, bool(row.tradable))
                    fill_rows.append(
                        {
                            "date": day,
                            "symbol": symbol,
                            "side": fill.side,
                            "quantity": fill.shares,
                            "price": fill.price,
                            "fee": fill.fee,
                            "reason": fill.reason,
                        }
                    )
            marked = broker.cash + sum(
                position.total * last_close.get(symbol, 0.0)
                for symbol, position in broker.positions.items()
            )
            target_value = marked / max(len(targets), 1)
            for symbol in targets:
                if symbol not in daily.index:
                    continue
                current = broker.positions.get(symbol)
                current_value = (current.total if current else 0) * float(daily.loc[symbol, "open"])
                fill = broker.buy(
                    symbol,
                    max(target_value - current_value, 0),
                    float(daily.loc[symbol, "open"]),
                    bool(daily.loc[symbol, "tradable"]),
                )
                if fill.shares or fill.reason != "invalid_order":
                    fill_rows.append(
                        {
                            "date": day,
                            "symbol": symbol,
                            "side": fill.side,
                            "quantity": fill.shares,
                            "price": fill.price,
                            "fee": fill.fee,
                            "reason": fill.reason,
                        }
                    )
        last_close.update(daily["close"].astype(float).to_dict())
        holdings_value = 0.0
        for symbol, position in broker.positions.items():
            value = position.total * last_close.get(symbol, 0.0)
            holdings_value += value
            if position.total:
                holding_rows.append(
                    {"date": day, "symbol": symbol, "quantity": position.total, "value": value}
                )
        equity_rows.append(
            {
                "date": day,
                "cash": broker.cash,
                "holdings_value": holdings_value,
                "equity": broker.cash + holdings_value,
            }
        )
    return RotationBacktestResult(
        equity=pd.DataFrame(equity_rows),
        fills=pd.DataFrame(fill_rows),
        holdings=pd.DataFrame(holding_rows),
    )
