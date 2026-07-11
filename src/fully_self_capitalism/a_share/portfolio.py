"""Deterministic portfolio construction with retail-friendly concentration limits."""

from collections import defaultdict

import pandas as pd

from .models import StrategySettings


def _industry_bonus(industry: object, tilt: float) -> float:
    name = str(industry)
    if "汽车" in name:
        return tilt
    if "半导体" in name or "芯片" in name:
        return tilt * 0.6
    if "电子" in name:
        return tilt * 0.2
    return 0.0


def select_targets(
    candidates: pd.DataFrame,
    settings: StrategySettings,
    *,
    market_strong: bool,
) -> pd.DataFrame:
    """Select ranked securities without exceeding stock or industry caps."""
    required = {"code", "industry", "score", "tradable"}
    missing = required.difference(candidates.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")

    eligible = candidates.loc[candidates["tradable"].astype(bool)].copy()
    if eligible.empty:
        return pd.DataFrame(columns=["code", "industry", "score", "final_score", "weight"])

    strength = eligible.get("industry_strength_rank", pd.Series(0.0, index=eligible.index))
    bonus = eligible["industry"].map(lambda value: _industry_bonus(value, settings.industry_tilt))
    eligible["final_score"] = (eligible["score"] + bonus.where(strength.ge(0.5), 0.0)).clip(
        0, 1 + settings.industry_tilt
    )
    eligible = eligible.sort_values(["final_score", "code"], ascending=[False, True])

    exposure = 1.0 if market_strong else settings.defensive_exposure
    weight = min(settings.max_stock_weight, exposure / settings.holdings)
    industry_weights: defaultdict[str, float] = defaultdict(float)
    selected: list[pd.Series] = []
    for _, row in eligible.iterrows():
        industry = str(row["industry"])
        if industry_weights[industry] + weight > settings.max_industry_weight + 1e-12:
            continue
        selected.append(row)
        industry_weights[industry] += weight
        if len(selected) == settings.holdings:
            break

    if not selected:
        return pd.DataFrame(columns=["code", "industry", "score", "final_score", "weight"])
    result = pd.DataFrame(selected)
    result["weight"] = weight
    return result[["code", "industry", "score", "final_score", "weight"]].reset_index(
        drop=True
    )


def select_buffered_targets(
    candidates: pd.DataFrame,
    settings: StrategySettings,
    *,
    risk_exposure: float,
    current_holdings: set[str],
    holding_days: dict[str, int],
) -> pd.DataFrame:
    """Keep buffered holdings, then fill vacancies from the strict buy list."""
    columns = ["code", "industry", "score", "final_score", "weight"]
    if risk_exposure not in {0.0, 0.5, 1.0}:
        raise ValueError("risk_exposure must be 0, 0.5, or 1")
    if risk_exposure == 0:
        return pd.DataFrame(columns=columns)
    required = {"code", "industry", "score", "tradable"}
    missing = required.difference(candidates.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")

    eligible = candidates.loc[candidates["tradable"].astype(bool)].copy()
    if eligible.empty:
        return pd.DataFrame(columns=columns)
    strength = eligible.get("industry_strength_rank", pd.Series(0.0, index=eligible.index))
    bonus = eligible["industry"].map(lambda value: _industry_bonus(value, settings.industry_tilt))
    eligible["final_score"] = (eligible["score"] + bonus.where(strength.ge(0.5), 0.0)).clip(
        0, 1 + settings.industry_tilt
    )
    eligible = eligible.sort_values(["final_score", "code"], ascending=[False, True]).reset_index(
        drop=True
    )
    eligible["rank"] = eligible.index + 1
    by_code = eligible.set_index("code", drop=False)

    retained: list[str] = []
    for code in current_holdings:
        if code not in by_code.index:
            continue
        rank = int(by_code.loc[code, "rank"])
        if rank <= settings.hold_rank or holding_days.get(code, 0) < settings.minimum_holding_days:
            retained.append(code)
    retained.sort(key=lambda code: (int(by_code.loc[code, "rank"]), code))

    ordered = retained.copy()
    buy_candidates = eligible.loc[eligible["rank"] <= settings.buy_rank, "code"]
    for code in buy_candidates:
        if code not in ordered:
            ordered.append(code)
        if len(ordered) == settings.holdings:
            break

    weight = min(settings.max_stock_weight, risk_exposure / settings.holdings)
    industry_weights: defaultdict[str, float] = defaultdict(float)
    selected: list[pd.Series] = []
    for code in ordered:
        row = by_code.loc[code]
        industry = str(row["industry"])
        if industry_weights[industry] + weight > settings.max_industry_weight + 1e-12:
            continue
        selected.append(row)
        industry_weights[industry] += weight
        if len(selected) == settings.holdings:
            break
    if not selected:
        return pd.DataFrame(columns=columns)
    result = pd.DataFrame(selected)
    result["weight"] = weight
    return result[columns].reset_index(drop=True)
