"""Point-in-time ETF eligibility and equal-weight sector proxies."""

from dataclasses import dataclass

import pandas as pd

from .models import RotationSettings


@dataclass(frozen=True)
class ProxyResult:
    eligibility: pd.DataFrame
    proxies: pd.DataFrame


def build_sector_proxies(bars: pd.DataFrame, settings: RotationSettings) -> ProxyResult:
    """Build proxies without using future history or same-day liquidity."""
    required = {"date", "symbol", "sector", "close", "amount"}
    missing = required.difference(bars.columns)
    if missing:
        raise ValueError(f"missing proxy columns: {sorted(missing)}")
    frame = bars.copy().sort_values(["symbol", "date"]).reset_index(drop=True)
    if frame.duplicated(["date", "symbol"]).any():
        raise ValueError("duplicate date/symbol bars")
    frame["prior_observations"] = frame.groupby("symbol").cumcount()
    frame["lagged_average_amount"] = frame.groupby("symbol", group_keys=False)["amount"].transform(
        lambda values: values.shift(1).rolling(
            settings.liquidity_window, min_periods=settings.liquidity_window
        ).mean()
    )
    frame["eligible"] = (
        frame["prior_observations"].ge(settings.minimum_history)
        & frame["lagged_average_amount"].ge(settings.minimum_average_amount)
        & frame["close"].gt(0)
    )
    frame["etf_return"] = frame.groupby("symbol")["close"].pct_change()

    eligible = frame.loc[frame["eligible"]].copy()
    proxy_rows: list[dict[str, object]] = []
    for (date, sector), group in eligible.groupby(["date", "sector"], sort=True):
        representative = group.loc[group["lagged_average_amount"].idxmax(), "symbol"]
        returns = group["etf_return"].dropna()
        proxy_rows.append(
            {
                "date": date,
                "sector": sector,
                "sector_return": returns.mean() if not returns.empty else float("nan"),
                "constituent_count": len(group),
                "single_etf_proxy": len(group) == 1,
                "representative_symbol": representative,
            }
        )
    proxies = pd.DataFrame(proxy_rows)
    if not proxies.empty:
        proxies = proxies.sort_values(["date", "sector"]).reset_index(drop=True)
    return ProxyResult(eligibility=frame, proxies=proxies)
