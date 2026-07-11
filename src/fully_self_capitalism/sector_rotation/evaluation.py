"""Comparable net performance metrics for ETF rotation experiments."""

import numpy as np
import pandas as pd


def summarize_equity(
    equity: pd.DataFrame, fills: pd.DataFrame, *, initial_capital: float
) -> dict[str, float]:
    """Summarize one executable portfolio path."""
    values = equity.set_index("date")["equity"].astype(float)
    returns = values.pct_change().dropna()
    total_return = float(values.iloc[-1] / initial_capital - 1)
    elapsed_days = max((values.index[-1] - values.index[0]).days, 1)
    annual_return = float((1 + total_return) ** (365.25 / elapsed_days) - 1)
    volatility = float(returns.std() * np.sqrt(252)) if len(returns) > 1 else 0.0
    sharpe = float(returns.mean() / returns.std() * np.sqrt(252)) if returns.std() else 0.0
    drawdown = values / values.cummax() - 1
    traded = (fills["quantity"].abs() * fills["price"]).sum() if not fills.empty else 0.0
    fees = float(fills["fee"].sum()) if not fills.empty else 0.0
    return {
        "total_return": round(total_return, 12),
        "annual_return": annual_return,
        "annual_volatility": volatility,
        "sharpe": sharpe,
        "max_drawdown": float(drawdown.min()),
        "turnover": float(traded / initial_capital),
        "fees": fees,
    }
