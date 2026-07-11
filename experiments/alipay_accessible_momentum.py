"""Optimize and lock a long-history momentum strategy for Alipay fund directions."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mode

import pandas as pd

from fully_self_capitalism.alipay_momentum.backtest import (
    backtest_candidate,
    summarize_backtest,
)
from fully_self_capitalism.alipay_momentum.evaluation import (
    OptimizationResult,
    optimization_stop_decision,
)
from fully_self_capitalism.alipay_momentum.recommendation import build_action_sheet
from fully_self_capitalism.alipay_momentum.signals import build_momentum_features
from fully_self_capitalism.alipay_momentum.strategy import MomentumCandidate
from fully_self_capitalism.alipay_momentum.walk_forward import (
    WalkForwardWindow,
    build_walk_forward_windows,
)

LOCKED_START = pd.Timestamp("2025-01-01")


def _round_candidates(base: MomentumCandidate, dimension: str) -> tuple[MomentumCandidate, ...]:
    values = {
        "lookback": (20, 40, 60, 120),
        "top_k": (1, 2, 3, 4),
        "trend_window": (0, 120, 200),
        "buffer": (0, 2, 5),
        "stock_budget": (0.3, 0.4, 0.5, 0.6),
        "execution": (
            ("monthly", False),
            ("monthly", True),
            ("bimonthly", False),
            ("bimonthly", True),
        ),
    }
    if dimension == "execution":
        return tuple(
            replace(base, frequency=frequency, risk_reduction=risk)
            for frequency, risk in values[dimension]
        )
    return tuple(replace(base, **{dimension: value}) for value in values[dimension])


def _validation_score(metrics: dict[str, float]) -> tuple[float, float, float]:
    drawdown_gate = 1.0 if metrics["max_drawdown"] >= -0.30 else 0.0
    return drawdown_gate, metrics["calmar"], -metrics["turnover"]


def _evaluate_family(
    features: pd.DataFrame,
    windows: tuple[WalkForwardWindow, ...],
    candidates: tuple[MomentumCandidate, ...],
    round_name: str,
) -> tuple[pd.DataFrame, list[MomentumCandidate]]:
    rows = []
    selected = []
    for window in windows:
        scored = []
        for candidate in candidates:
            validation = backtest_candidate(
                features,
                candidate,
                start=window.validation_start,
                end=window.validation_end,
            )
            metrics = summarize_backtest(validation)
            scored.append((_validation_score(metrics), candidate, metrics))
        _, winner, validation_metrics = max(scored, key=lambda item: item[0])
        selected.append(winner)
        outer = backtest_candidate(
            features,
            winner,
            start=window.test_start,
            end=window.test_end,
        )
        rows.append(
            {
                "round": round_name,
                "window_id": window.window_id,
                "test_start": window.test_start,
                "test_end": window.test_end,
                **asdict(winner),
                **{f"validation_{key}": value for key, value in validation_metrics.items()},
                **summarize_backtest(outer),
            }
        )
    return pd.DataFrame(rows), selected


def _aggregate(metrics: pd.DataFrame) -> dict[str, float]:
    return {
        "median_excess": float(metrics["annual_return"].median()),
        "calmar": float(metrics["calmar"].median()),
        "worst_drawdown": float(metrics["max_drawdown"].min()),
        "turnover": float(metrics["turnover"].median()),
        "annual_return": float(metrics["annual_return"].median()),
    }


def _regime(year: int) -> str:
    if year <= 2018:
        return "2015-2018_high_volatility_and_bear"
    if year <= 2020:
        return "2019-2020_rally_and_pandemic"
    if year == 2021:
        return "2021_style_rotation"
    if year == 2022:
        return "2022_bear"
    return "2023-2024_structural"


def run_experiment(
    history: pd.DataFrame,
    output: Path,
    *,
    fast: bool = False,
) -> dict[str, Path]:
    """Optimize only before 2025, then run the locked Alipay-mapped test once."""
    output.mkdir(parents=True, exist_ok=True)
    features = build_momentum_features(history)
    development_dates = pd.DatetimeIndex(
        features.loc[features["date"].lt(LOCKED_START), "date"].unique()
    ).sort_values()
    initial_train = 504 if fast else 756
    validation_days = 126 if fast else 252
    windows = build_walk_forward_windows(
        development_dates,
        initial_train_days=initial_train,
        validation_days=validation_days,
        test_days=252,
    )
    windows = tuple(window for window in windows if window.test_start.year >= 2015)
    if not windows:
        raise RuntimeError("no pre-2025 walk-forward windows")

    base = MomentumCandidate(60, 2, "monthly", 0, 0, 0.4, False)
    dimensions = ["lookback", "top_k", "trend_window", "buffer", "stock_budget", "execution"]
    if fast:
        dimensions = dimensions[:3]
    all_window_metrics = []
    ledger_rows = []
    stop_inputs: list[OptimizationResult] = []
    previous: dict[str, float] | None = None
    for round_number, dimension in enumerate(dimensions):
        family = _round_candidates(base, dimension)
        metrics, selected = _evaluate_family(features, windows, family, dimension)
        all_window_metrics.append(metrics)
        aggregate = _aggregate(metrics)
        if previous is None:
            improvement = OptimizationResult(1.0, 1.0, 0.0, 0.0, 1.0)
        else:
            turnover_increase = (
                (aggregate["turnover"] - previous["turnover"]) / previous["turnover"]
                if previous["turnover"]
                else 0.0
            )
            improvement = OptimizationResult(
                aggregate["median_excess"] - previous["median_excess"],
                aggregate["calmar"] - previous["calmar"],
                aggregate["worst_drawdown"] - previous["worst_drawdown"],
                turnover_increase,
                aggregate["annual_return"] - previous["annual_return"],
            )
        stop_inputs.append(improvement)
        decision = optimization_stop_decision(tuple(stop_inputs))
        winner_value = (
            mode(getattr(candidate, dimension) for candidate in selected)
            if dimension != "execution"
            else None
        )
        if improvement.material:
            if dimension == "execution":
                pairs = [(candidate.frequency, candidate.risk_reduction) for candidate in selected]
                frequency, risk = mode(pairs)
                base = replace(base, frequency=frequency, risk_reduction=risk)
            else:
                base = replace(base, **{dimension: winner_value})
            previous = aggregate
        ledger_rows.append(
            {
                "round": round_number,
                "dimension": dimension,
                **asdict(improvement),
                "material": improvement.material,
                "stop": decision.stop,
                "reason": decision.reason,
                "champion": json.dumps(asdict(base), ensure_ascii=False),
            }
        )
        if decision.stop:
            break

    locked = backtest_candidate(
        features,
        base,
        start=LOCKED_START,
        end=pd.Timestamp(features["date"].max()),
    )
    locked_metrics = pd.DataFrame([{**asdict(base), **summarize_backtest(locked)}])
    latest_targets = locked.targets.loc[
        locked.targets["signal_date"].eq(locked.targets["signal_date"].max())
    ].copy()
    latest_targets["reason"] = f"{base.lookback}日相对动量，{base.frequency}检查，Top-{base.top_k}"
    positions = pd.DataFrame(columns=["direction", "value", "holding_days"])
    actions = build_action_sheet(
        latest_targets,
        positions,
        portfolio_value=100_000,
        as_of=pd.Timestamp(features["date"].max()).date(),
    )

    window_metrics = pd.concat(all_window_metrics, ignore_index=True)
    regime_metrics = window_metrics.copy()
    regime_metrics["regime"] = regime_metrics["test_start"].dt.year.map(_regime)
    paths = {
        "window_metrics": output / "window_metrics.parquet",
        "regime_metrics": output / "regime_metrics.parquet",
        "optimization_ledger": output / "optimization_ledger.parquet",
        "locked_metrics": output / "locked_metrics.parquet",
        "actions": output / "actions.parquet",
        "manifest": output / "manifest.json",
    }
    window_metrics.to_parquet(paths["window_metrics"], index=False)
    regime_metrics.to_parquet(paths["regime_metrics"], index=False)
    pd.DataFrame(ledger_rows).to_parquet(paths["optimization_ledger"], index=False)
    locked_metrics.to_parquet(paths["locked_metrics"], index=False)
    actions.to_parquet(paths["actions"], index=False)
    paths["manifest"].write_text(
        json.dumps(
            {
                "locked_start": str(LOCKED_START.date()),
                "optimization_uses_locked_data": False,
                "history_start": str(pd.Timestamp(features["date"].min()).date()),
                "history_end": str(pd.Timestamp(features["date"].max()).date()),
                "champion": asdict(base),
                "survivorship_warning": "Current-listed public ETF universe is exploratory.",
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, default=Path("experiments/results/alipay-accessible-momentum")
    )
    arguments = parser.parse_args()
    run_experiment(pd.read_parquet(arguments.data), arguments.output)
    print(arguments.output)


if __name__ == "__main__":
    main()
