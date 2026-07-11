"""Weekly event-driven backtest for a long-only A-share cash account."""

from dataclasses import dataclass

import pandas as pd

from .execution import Broker, Fill
from .features import compute_features, compute_risk_exposure
from .models import CostModel, StrategySettings
from .portfolio import select_buffered_targets


@dataclass(frozen=True)
class BacktestResult:
    equity: pd.DataFrame
    fills: pd.DataFrame
    holdings: pd.DataFrame


def _index_proxy(frame: pd.DataFrame) -> pd.Series:
    closes = frame.pivot(index="date", columns="code", values="close").sort_index()
    median_return = closes.pct_change(fill_method=None).median(axis=1).fillna(0)
    return (1 + median_return).cumprod()


def _is_tradable(row: pd.Series, side: str) -> bool:
    if not bool(row.get("tradable", True)):
        return False
    if side == "buy" and bool(row.get("at_limit_up", False)):
        return False
    if side == "sell" and bool(row.get("at_limit_down", False)):
        return False
    return True


def _fill_record(
    fill: Fill, date: pd.Timestamp, signal_date: pd.Timestamp, reason: str
) -> dict:
    return {
        "date": date,
        "signal_date": signal_date,
        "code": fill.code,
        "side": fill.side,
        "shares": fill.shares,
        "price": fill.price,
        "fee": fill.fee,
        "value": fill.value,
        "reason": reason,
    }


def run_backtest(
    market: pd.DataFrame,
    settings: StrategySettings,
    costs: CostModel,
    initial_cash: float,
    *,
    index_close: pd.Series | None = None,
) -> BacktestResult:
    required = {"date", "code", "open", "close", "volume"}
    missing = required.difference(market.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    if market.empty:
        raise ValueError("market must not be empty")

    bars = market.copy()
    bars["date"] = pd.to_datetime(bars["date"])
    bars = bars.sort_values(["date", "code"]).reset_index(drop=True)
    if "industry" not in bars:
        bars["industry"] = "未知"
    if "tradable" not in bars:
        bars["tradable"] = True
    features = compute_features(bars, settings)
    proxy = _index_proxy(bars) if index_close is None else index_close.sort_index()
    risk_exposure = compute_risk_exposure(bars, proxy, settings)

    dates = pd.DatetimeIndex(bars["date"].drop_duplicates().sort_values())
    date_frame = pd.DataFrame({"date": dates})
    signal_dates = set(date_frame.groupby(dates.to_period("M"))["date"].max())
    broker = Broker(initial_cash, costs, settings.lot_size)
    pending: tuple[pd.Timestamp, pd.DataFrame, str] | None = None
    holding_days: dict[str, int] = {}
    last_close: dict[str, float] = {}
    equity_rows: list[dict] = []
    fill_rows: list[dict] = []
    holding_rows: list[dict] = []

    for date in dates:
        broker.start_day()
        today = bars.loc[bars["date"] == date].set_index("code", drop=False)
        open_values = {
            code: float(today.loc[code, "open"]) if code in today.index else last_close.get(code, 0)
            for code in broker.positions
        }
        open_equity = broker.cash + sum(
            position.total * open_values.get(code, 0)
            for code, position in broker.positions.items()
        )

        if pending is not None:
            signal_date, targets, order_reason = pending
            weights = dict(zip(targets["code"], targets["weight"], strict=True))
            for code, position in list(broker.positions.items()):
                if position.total <= 0 or code not in today.index:
                    continue
                row = today.loc[code]
                target_shares = int(
                    open_equity * weights.get(code, 0) / float(row["open"]) / settings.lot_size
                ) * settings.lot_size
                excess = max(position.total - target_shares, 0)
                if excess:
                    fill = broker.sell(
                        code, excess, float(row["open"]), _is_tradable(row, "sell")
                    )
                    if fill.shares:
                        fill_rows.append(_fill_record(fill, date, signal_date, order_reason))

            for row in targets.itertuples(index=False):
                if row.code not in today.index:
                    continue
                bar = today.loc[row.code]
                current = broker.positions.get(row.code)
                current_value = (current.total if current else 0) * float(bar["open"])
                desired_value = open_equity * float(row.weight)
                additional_value = max(desired_value - current_value, 0)
                if additional_value:
                    fill = broker.buy(
                        row.code,
                        additional_value,
                        float(bar["open"]),
                        _is_tradable(bar, "buy"),
                    )
                    if fill.shares:
                        fill_rows.append(_fill_record(fill, date, signal_date, order_reason))
                        holding_days.setdefault(row.code, 0)
            pending = None

        for row in today.itertuples():
            last_close[row.code] = float(row.close)
        holdings_value = 0.0
        for code, position in broker.positions.items():
            if position.total <= 0:
                continue
            value = position.total * last_close[code]
            holdings_value += value
            holding_rows.append(
                {"date": date, "code": code, "shares": position.total, "value": value}
            )
        equity_rows.append(
            {
                "date": date,
                "cash": broker.cash,
                "holdings_value": holdings_value,
                "equity": broker.cash + holdings_value,
                "risk_exposure": float(risk_exposure.get(date, 0.0)),
            }
        )

        active_codes = {
            code for code, position in broker.positions.items() if position.total > 0
        }
        for code in list(holding_days):
            if code not in active_codes:
                del holding_days[code]
        for code in active_codes:
            holding_days[code] = holding_days.get(code, 0) + 1

        exposure = float(risk_exposure.get(date, 0.0))
        if exposure == 0 and active_codes:
            pending = (
                date,
                pd.DataFrame(columns=["code", "industry", "score", "final_score", "weight"]),
                "risk_off",
            )
        elif date in signal_dates:
            candidates = features.loc[features["date"] == date]
            targets = select_buffered_targets(
                candidates,
                settings,
                risk_exposure=exposure,
                current_holdings=active_codes,
                holding_days=holding_days,
            )
            pending = (date, targets, "monthly_rebalance")

    fill_columns = [
        "date",
        "signal_date",
        "code",
        "side",
        "shares",
        "price",
        "fee",
        "value",
        "reason",
    ]
    holding_columns = ["date", "code", "shares", "value"]
    return BacktestResult(
        equity=pd.DataFrame(equity_rows),
        fills=pd.DataFrame(fill_rows, columns=fill_columns),
        holdings=pd.DataFrame(holding_rows, columns=holding_columns),
    )
