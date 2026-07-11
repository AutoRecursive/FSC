"""Human-readable Alipay direction mapping and monthly action sheets."""

from datetime import date

import pandas as pd

from .execution import plan_alipay_orders


def build_action_sheet(
    targets: pd.DataFrame,
    positions: pd.DataFrame,
    *,
    portfolio_value: float,
    as_of: date,
    risk_exit: bool = False,
) -> pd.DataFrame:
    """Render directions without claiming an unverified product is available."""
    orders = plan_alipay_orders(
        positions,
        targets,
        portfolio_value=portfolio_value,
        risk_exit=risk_exit,
    )
    metadata = targets[["direction", "mapping_class", "reason"]].drop_duplicates("direction")
    result = orders.merge(metadata, on="direction", how="left", validate="one_to_one")
    result["as_of"] = pd.Timestamp(as_of)
    result["no_action_condition"] = result["action"].map(
        {
            "hold_fee_block": "持有不足30日，非风险退出不赎回",
            "no_action": "当前比例已接近目标",
            "subscribe": "等待下一确认日净值",
            "redeem": "赎回款预计两个交易日后可用",
        }
    )
    return result
