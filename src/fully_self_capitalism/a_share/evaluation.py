"""Performance metrics and explicit research acceptance rules."""

import numpy as np
import pandas as pd


def evaluate(equity: pd.DataFrame) -> dict[str, float | bool | int]:
    required = {"date", "equity"}
    missing = required.difference(equity.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    if equity.empty:
        raise ValueError("equity must not be empty")

    frame = equity.sort_values("date").copy()
    frame["date"] = pd.to_datetime(frame["date"])
    values = pd.to_numeric(frame["equity"], errors="raise")
    if (values <= 0).any():
        raise ValueError("equity must stay positive")

    returns = values.pct_change().dropna()
    elapsed_days = max((frame["date"].iloc[-1] - frame["date"].iloc[0]).days, 1)
    annual_return = float((values.iloc[-1] / values.iloc[0]) ** (365.25 / elapsed_days) - 1)
    annual_volatility = float(returns.std() * np.sqrt(252)) if len(returns) else 0.0
    drawdown = values / values.cummax() - 1
    max_drawdown = float(drawdown.min())
    ratio = float(annual_return / abs(max_drawdown)) if max_drawdown < 0 else float("inf")
    passed = annual_return >= 0.08 and max_drawdown >= -0.20 and ratio >= 0.5
    return {
        "observations": int(len(frame)),
        "total_return": float(values.iloc[-1] / values.iloc[0] - 1),
        "annual_return": annual_return,
        "annual_volatility": annual_volatility,
        "max_drawdown": max_drawdown,
        "return_drawdown_ratio": ratio,
        "passed": bool(passed),
    }
