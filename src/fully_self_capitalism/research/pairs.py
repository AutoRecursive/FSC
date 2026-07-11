"""Look-ahead-safe relative-value backtesting primitives."""

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PairSettings:
    hedge_window: int = 120
    zscore_window: int = 20
    entry_z: float = 2.0
    exit_z: float = 0.5
    stop_z: float = 4.0
    cost_bps: float = 5.0
    capital: float = 1_000_000
    lot_size: int = 100


def _position_state(zscore: pd.Series, settings: PairSettings) -> pd.Series:
    state = 0
    positions: list[int] = []
    for value in zscore:
        if np.isnan(value):
            state = 0
        elif state == 0 and abs(value) < settings.stop_z:
            if value >= settings.entry_z:
                state = -1
            elif value <= -settings.entry_z:
                state = 1
        elif state != 0 and (abs(value) <= settings.exit_z or abs(value) >= settings.stop_z):
            state = 0
        positions.append(state)
    return pd.Series(positions, index=zscore.index, dtype=float)


def _lock_beta_for_trade(signal: pd.Series, beta: pd.Series) -> pd.Series:
    active_beta = np.nan
    previous_signal = 0.0
    values: list[float] = []
    for current_signal, current_beta in zip(signal, beta, strict=True):
        if current_signal == 0:
            active_beta = np.nan
        elif previous_signal == 0 and np.isfinite(current_beta):
            active_beta = current_beta
        values.append(active_beta)
        previous_signal = current_signal
    return pd.Series(values, index=signal.index, dtype=float)


def backtest_pair(
    prices: pd.DataFrame,
    left: str,
    right: str,
    settings: PairSettings,
    open_prices: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Backtest a rolling log-price residual with next-session execution."""
    log_left = np.log(prices[left])
    log_right = np.log(prices[right])

    # All regression inputs are shifted: today's close never estimates today's hedge ratio.
    lag_left = log_left.shift(1)
    lag_right = log_right.shift(1)
    covariance = lag_left.rolling(settings.hedge_window).cov(lag_right)
    variance = lag_right.rolling(settings.hedge_window).var()
    beta = covariance / variance
    alpha = lag_left.rolling(settings.hedge_window).mean() - (
        beta * lag_right.rolling(settings.hedge_window).mean()
    )
    spread = log_left - alpha - beta * log_right

    historical_spread = spread.shift(1)
    spread_mean = historical_spread.rolling(settings.zscore_window).mean()
    spread_std = historical_spread.rolling(settings.zscore_window).std()
    zscore = (spread - spread_mean) / spread_std
    signal = _position_state(zscore, settings)
    trade_beta = _lock_beta_for_trade(signal, beta)

    # Signal is formed at close t and is executed no earlier than t+1.
    execution_signal = signal.shift(1).fillna(0)
    execution_beta = trade_beta.shift(1)
    gross = 1 + execution_beta.abs()
    target_left_weight = (execution_signal / gross).fillna(0)
    target_right_weight = (-execution_signal * execution_beta / gross).fillna(0)

    if open_prices is None:
        left_weight = target_left_weight
        right_weight = target_right_weight
        left_return = prices[left].pct_change().fillna(0)
        right_return = prices[right].pct_change().fillna(0)
        gross_return = left_weight * left_return + right_weight * right_return
        turnover = left_weight.diff().abs().fillna(left_weight.abs())
        turnover += right_weight.diff().abs().fillna(right_weight.abs())
    else:
        open_prices = open_prices.reindex(prices.index)
        lot = settings.lot_size
        current_left_shares = 0.0
        current_right_shares = 0.0
        previous_execution_signal = 0.0
        left_share_values: list[float] = []
        right_share_values: list[float] = []
        for index in prices.index:
            current_signal = execution_signal.loc[index]
            if current_signal == 0:
                current_left_shares = 0.0
                current_right_shares = 0.0
            elif previous_execution_signal == 0 or current_signal != previous_execution_signal:
                current_left_shares = (
                    np.trunc(
                        target_left_weight.loc[index]
                        * settings.capital
                        / open_prices.loc[index, left]
                        / lot
                    )
                    * lot
                )
                current_right_shares = (
                    np.trunc(
                        target_right_weight.loc[index]
                        * settings.capital
                        / open_prices.loc[index, right]
                        / lot
                    )
                    * lot
                )
            left_share_values.append(current_left_shares)
            right_share_values.append(current_right_shares)
            previous_execution_signal = current_signal

        left_shares = pd.Series(left_share_values, index=prices.index)
        right_shares = pd.Series(right_share_values, index=prices.index)
        previous_left_shares = left_shares.shift(1).fillna(0)
        previous_right_shares = right_shares.shift(1).fillna(0)

        overnight_pnl = previous_left_shares * (open_prices[left] - prices[left].shift(1))
        overnight_pnl += previous_right_shares * (open_prices[right] - prices[right].shift(1))
        intraday_pnl = left_shares * (prices[left] - open_prices[left])
        intraday_pnl += right_shares * (prices[right] - open_prices[right])
        gross_return = ((overnight_pnl + intraday_pnl) / settings.capital).fillna(0)

        turnover = (left_shares - previous_left_shares).abs() * open_prices[left]
        turnover += (right_shares - previous_right_shares).abs() * open_prices[right]
        turnover = (turnover / settings.capital).fillna(0)
        left_weight = left_shares * open_prices[left] / settings.capital
        right_weight = right_shares * open_prices[right] / settings.capital
    cost = turnover * settings.cost_bps / 10_000
    net_return = gross_return - cost

    result = prices.copy()
    result["alpha"] = alpha
    result["beta"] = beta
    result["spread"] = spread
    result["zscore"] = zscore
    result["signal"] = signal
    result["trade_beta"] = trade_beta
    result["left_weight"] = left_weight
    result["right_weight"] = right_weight
    result["turnover"] = turnover
    result["gross_return"] = gross_return
    result["cost"] = cost
    result["net_return"] = net_return
    result["equity"] = (1 + net_return).cumprod()
    return result


def summarize(result: pd.DataFrame, settings: PairSettings) -> dict[str, float | int | dict]:
    returns = result["net_return"].dropna()
    equity = (1 + returns).cumprod()
    elapsed_years = max((returns.index[-1] - returns.index[0]).days / 365.25, 1 / 365.25)
    annual_return = float(equity.iloc[-1] ** (1 / elapsed_years) - 1)
    annual_volatility = float(returns.std() * np.sqrt(252))
    sharpe = float(returns.mean() / returns.std() * np.sqrt(252)) if returns.std() else 0.0
    drawdown = equity / equity.cummax() - 1
    entries = ((result["signal"] != 0) & (result["signal"].shift(1).fillna(0) == 0)).sum()

    return {
        "settings": asdict(settings),
        "start": str(returns.index.min().date()),
        "end": str(returns.index.max().date()),
        "observations": int(len(returns)),
        "total_return": float(equity.iloc[-1] - 1),
        "annual_return": annual_return,
        "annual_volatility": annual_volatility,
        "sharpe_zero_rate": sharpe,
        "max_drawdown": float(drawdown.min()),
        "entries": int(entries),
        "time_in_market": float((result["signal"] != 0).mean()),
        "total_cost": float(result["cost"].sum()),
    }
