"""Four-slot targets for low-maintenance retail fund portfolios."""

import numpy as np
import pandas as pd

ASSETS = ["stock", "bond", "gold", "money"]


def fixed_target() -> pd.Series:
    return pd.Series({"stock": 0.30, "bond": 0.45, "gold": 0.15, "money": 0.10})


def dynamic_target(returns: pd.DataFrame, eligible: pd.Series) -> pd.Series:
    """Allocate inverse volatility under simple category caps; remainder goes to money."""
    target = pd.Series(0.0, index=ASSETS)
    candidates = [name for name in ("stock", "bond", "gold") if bool(eligible.get(name))]
    volatility = returns[candidates].tail(60).std() * np.sqrt(252) if candidates else pd.Series()
    valid = volatility.loc[lambda values: values.gt(0) & values.notna()]
    if not valid.empty:
        raw = (1 / valid) / (1 / valid).sum()
        caps = {"stock": 0.50, "bond": 0.70, "gold": 0.20}
        target.loc[raw.index] = [min(float(raw[name]), caps[name]) for name in raw.index]
    target["money"] = 1 - float(target.drop("money").sum())
    return target
