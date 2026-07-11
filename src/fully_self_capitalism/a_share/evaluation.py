"""Performance metrics and explicit research acceptance rules."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Period:
    start: str
    end: str


@dataclass(frozen=True)
class ResearchPeriods:
    train: Period
    validation: Period
    test: Period


def split_periods(start: str, end: str) -> ResearchPeriods:
    """Return the pre-registered train, validation, and locked test intervals."""
    start_time = pd.Timestamp(start)
    end_time = pd.Timestamp(end)
    if start_time > pd.Timestamp("2018-12-31"):
        raise ValueError("data must begin no later than 2018")
    if end_time < pd.Timestamp("2023-01-01"):
        raise ValueError("data must include the locked test period beginning in 2023")
    return ResearchPeriods(
        train=Period(str(start_time.date()), "2018-12-31"),
        validation=Period("2019-01-01", "2022-12-31"),
        test=Period("2023-01-01", str(end_time.date())),
    )


def evaluate_periods(
    equity: pd.DataFrame, periods: ResearchPeriods
) -> dict[str, dict[str, float | bool | int]]:
    """Evaluate each pre-registered interval independently."""
    results: dict[str, dict[str, float | bool | int]] = {}
    dates = pd.to_datetime(equity["date"])
    for name in ("train", "validation", "test"):
        period = getattr(periods, name)
        subset = equity.loc[dates.between(period.start, period.end)]
        if subset.empty:
            raise ValueError(f"equity has no observations for {name}")
        results[name] = evaluate(subset)
    return results


def render_report(
    metrics: dict[str, dict[str, float | bool | int]], metadata: dict[str, object]
) -> str:
    """Render a compact research report with an unavoidable data-quality warning."""
    complete = bool(metadata.get("universe_complete")) and bool(
        metadata.get("industry_history_complete")
    )
    status = "可进入进一步复核" if complete else "探索性结果（数据覆盖不完整）"
    labels = {"train": "训练期", "validation": "验证期", "test": "诊断复核"}
    lines = ["# A 股只做多策略研究", "", f"> 结论等级：**{status}**", ""]
    lines.extend(
        [
            "| 区间 | 年化收益 | 最大回撤 | 收益/回撤 | 通过 |",
            "| --- | ---: | ---: | ---: | :---: |",
        ]
    )
    for name, label in labels.items():
        values = metrics[name]
        ratio = float(values["return_drawdown_ratio"])
        ratio_text = "∞" if np.isinf(ratio) else f"{ratio:.2f}"
        lines.append(
            f"| {label} | {float(values['annual_return']):.2%} | "
            f"{float(values['max_drawdown']):.2%} | {ratio_text} | "
            f"{'是' if values['passed'] else '否'} |"
        )
    if "trading" in metrics:
        trading = metrics["trading"]
        lines.extend(
            [
                "",
                "## 交易与仓位",
                "",
                f"- 成交笔数：{int(trading['fills']):,}",
                f"- 成交额：{float(trading['traded_value']):,.2f} 元",
                f"- 费用：{float(trading['fees']):,.2f} 元",
                f"- 年化成交额/平均净值：{float(trading['annual_turnover']):.2f}",
            ]
        )
    if "risk_state_shares" in metrics:
        shares = metrics["risk_state_shares"]
        lines.extend(
            [
                f"- 0% 仓位占比：{float(shares.get('0.0', 0)):.2%}",
                f"- 50% 仓位占比：{float(shares.get('0.5', 0)):.2%}",
                f"- 100% 仓位占比：{float(shares.get('1.0', 0)):.2%}",
            ]
        )
    if not complete:
        lines.extend(
            [
                "",
                "当前数据不包含可证明完整的历史退市证券及历史行业映射，",
                "因此结果不能标记为最终验收通过，也不能视为未来收益承诺。",
            ]
        )
    return "\n".join(lines) + "\n"


def summarize_trading(fills: pd.DataFrame, equity: pd.DataFrame) -> dict[str, float | int]:
    """Summarize actual fills and scale traded value by time and account size."""
    required_fills = {"value", "fee"}
    missing_fills = required_fills.difference(fills.columns)
    if missing_fills:
        raise ValueError(f"missing fill columns: {sorted(missing_fills)}")
    if equity.empty or "equity" not in equity:
        raise ValueError("equity must contain observations")
    traded_value = float(fills["value"].sum())
    fees = float(fills["fee"].sum())
    years = max(len(equity) / 252, 1 / 252)
    average_equity = float(equity["equity"].mean())
    annual_turnover = traded_value / average_equity / years if average_equity else 0.0
    return {
        "fills": int(len(fills)),
        "traded_value": traded_value,
        "fees": fees,
        "annual_turnover": float(annual_turnover),
    }


def risk_state_shares(equity: pd.DataFrame) -> dict[str, float]:
    """Return the fraction of observations spent at each allowed risk exposure."""
    if "risk_exposure" not in equity or equity.empty:
        raise ValueError("equity must contain risk_exposure observations")
    invalid = set(equity["risk_exposure"].dropna().unique()).difference({0.0, 0.5, 1.0})
    if invalid:
        raise ValueError(f"invalid risk exposure values: {sorted(invalid)}")
    shares = equity["risk_exposure"].value_counts(normalize=True)
    return {str(value): float(shares.get(value, 0.0)) for value in (0.0, 0.5, 1.0)}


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
