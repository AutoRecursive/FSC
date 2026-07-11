"""Point-in-time long-history investment-direction proxies."""

from dataclasses import dataclass

import pandas as pd


class InsufficientCoverage(RuntimeError):
    """Raised when history cannot support the declared bull/bear study."""


@dataclass(frozen=True)
class DirectionHistory:
    eligibility: pd.DataFrame
    proxies: pd.DataFrame


def build_direction_history(
    bars: pd.DataFrame,
    *,
    minimum_history: int = 120,
    liquidity_window: int = 20,
    minimum_amount: float = 20_000_000,
) -> DirectionHistory:
    """Create direction returns without future listings or same-day liquidity."""
    required = {
        "date",
        "symbol",
        "direction",
        "asset_group",
        "mapping_class",
        "close",
        "amount",
    }
    missing = required.difference(bars.columns)
    if missing:
        raise ValueError(f"missing direction-history columns: {sorted(missing)}")
    frame = bars.copy().sort_values(["symbol", "date"]).reset_index(drop=True)
    if frame.duplicated(["date", "symbol"]).any():
        raise ValueError("duplicate date/symbol bars")
    frame["prior_observations"] = frame.groupby("symbol").cumcount()
    frame["lagged_average_amount"] = frame.groupby("symbol", group_keys=False)["amount"].transform(
        lambda values: (
            values.shift(1).rolling(liquidity_window, min_periods=liquidity_window).mean()
        )
    )
    frame["eligible"] = (
        frame["prior_observations"].ge(minimum_history)
        & frame["lagged_average_amount"].ge(minimum_amount)
        & frame["close"].gt(0)
    )
    frame["product_return"] = frame.groupby("symbol")["close"].pct_change()
    if "source_type" not in frame:
        frame["source_type"] = "etf"

    rows: list[dict[str, object]] = []
    eligible = frame.loc[frame["eligible"]]
    keys = ["date", "direction", "asset_group", "mapping_class"]
    for key, group in eligible.groupby(keys, sort=True):
        date, direction, asset_group, mapping_class = key
        representative = group.loc[group["lagged_average_amount"].idxmax(), "symbol"]
        returns = group["product_return"].dropna()
        rows.append(
            {
                "date": date,
                "direction": direction,
                "asset_group": asset_group,
                "mapping_class": mapping_class,
                "direction_return": returns.mean() if not returns.empty else float("nan"),
                "representative_symbol": representative,
                "product_count": len(group),
                "source_type": (
                    "index_proxy" if group["source_type"].eq("index_proxy").all() else "etf"
                ),
            }
        )
    proxies = pd.DataFrame(rows)
    if not proxies.empty:
        proxies = proxies.sort_values(["date", "asset_group", "direction"]).reset_index(drop=True)
    return DirectionHistory(eligibility=frame, proxies=proxies)


def require_regime_coverage(
    proxies: pd.DataFrame, *, start_year: int = 2015, minimum_directions: int = 6
) -> None:
    """Fail rather than silently dropping an early bull or bear regime."""
    start = pd.Timestamp(f"{start_year}-01-01")
    relevant = proxies.loc[proxies["date"].ge(start)]
    counts = relevant.groupby("date")["direction"].nunique()
    if counts.empty or counts.min() < minimum_directions:
        observed = int(counts.min()) if not counts.empty else 0
        raise InsufficientCoverage(
            f"{start_year} regime requires {minimum_directions} directions; observed {observed}"
        )
