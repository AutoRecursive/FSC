"""Conservative direction-level order planning for Alipay funds."""

import pandas as pd

from fully_self_capitalism.research.fund_execution import FundFeeModel


def plan_alipay_orders(
    positions: pd.DataFrame,
    targets: pd.DataFrame,
    *,
    portfolio_value: float,
    risk_exit: bool = False,
    fees: FundFeeModel | None = None,
) -> pd.DataFrame:
    """Translate target weights without evading holding-period redemption fees."""
    if portfolio_value <= 0:
        raise ValueError("portfolio_value must be positive")
    fees = fees or FundFeeModel()
    current = positions[["direction", "value", "holding_days"]].copy()
    desired = targets[["direction", "target_weight"]].copy()
    frame = current.merge(desired, on="direction", how="outer")
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce").astype("Float64").fillna(0.0)
    frame["holding_days"] = (
        pd.to_numeric(frame["holding_days"], errors="coerce").astype("Int64").fillna(0)
    )
    frame["target_weight"] = frame["target_weight"].fillna(0.0)
    rows = []
    for row in frame.itertuples():
        target_value = row.target_weight * portfolio_value
        difference = target_value - row.value
        action = "no_action"
        amount = 0.0
        redemption_fee = 0.0
        settlement_days = 0
        if difference > 1e-9:
            action = "subscribe"
            amount = difference
        elif difference < -1e-9:
            requested = -difference
            if row.holding_days < 30 and not risk_exit:
                action = "hold_fee_block"
            else:
                action = "redeem"
                amount = requested
                redemption_fee = requested * fees.redemption_rate(row.holding_days)
                settlement_days = 2
        rows.append(
            {
                "direction": row.direction,
                "current_value": row.value,
                "current_weight": row.value / portfolio_value,
                "target_weight": row.target_weight,
                "holding_days": row.holding_days,
                "action": action,
                "amount": amount,
                "estimated_redemption_fee": redemption_fee,
                "confirmation_days": 1 if action == "subscribe" else 0,
                "settlement_days": settlement_days,
            }
        )
    return pd.DataFrame(rows).sort_values("direction").reset_index(drop=True)
