"""Run the pre-registered weekly A-share long-only research experiment."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import pandas as pd

from fully_self_capitalism.a_share.backtest import run_backtest
from fully_self_capitalism.a_share.evaluation import (
    evaluate_periods,
    render_report,
    risk_state_shares,
    split_periods,
    summarize_trading,
)
from fully_self_capitalism.a_share.models import CostModel, StrategySettings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--capital", type=float, action="append")
    arguments = parser.parse_args()

    market = pd.read_parquet(arguments.data)
    metadata_path = arguments.data.with_suffix(".metadata.json")
    metadata = (
        json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata_path.exists()
        else {"universe_complete": False, "industry_history_complete": False}
    )
    periods = split_periods(str(market["date"].min().date()), str(market["date"].max().date()))
    capitals = arguments.capital or [100_000.0, 300_000.0, 500_000.0]
    settings = StrategySettings()
    costs = CostModel()
    scenarios = {
        "base": costs,
        "double_cost": replace(
            costs,
            commission_rate=costs.commission_rate * 2,
            minimum_commission=costs.minimum_commission * 2,
            sell_stamp_tax=costs.sell_stamp_tax * 2,
            transfer_fee=costs.transfer_fee * 2,
            slippage_bps=costs.slippage_bps * 2,
        ),
    }

    arguments.output.mkdir(parents=True, exist_ok=True)
    all_metrics: dict[str, dict] = {}
    for capital in capitals:
        capital_key = str(int(capital))
        all_metrics[capital_key] = {}
        for scenario_name, scenario_costs in scenarios.items():
            result = run_backtest(market, settings, scenario_costs, capital)
            metrics = evaluate_periods(result.equity, periods)
            yearly = result.equity.assign(year=result.equity["date"].dt.year).groupby("year")
            metrics["annual_returns"] = {
                str(year): float(group["equity"].iloc[-1] / group["equity"].iloc[0] - 1)
                for year, group in yearly
            }
            metrics["trading"] = summarize_trading(result.fills, result.equity)
            metrics["risk_state_shares"] = risk_state_shares(result.equity)
            all_metrics[capital_key][scenario_name] = metrics
            stem = f"{capital_key}-{scenario_name}"
            result.equity.to_parquet(arguments.output / f"equity-{stem}.parquet", index=False)
            result.fills.to_parquet(arguments.output / f"fills-{stem}.parquet", index=False)
            result.holdings.to_parquet(arguments.output / f"holdings-{stem}.parquet", index=False)

    manifest = {
        "settings": asdict(settings),
        "costs": {name: asdict(value) for name, value in scenarios.items()},
        "data_metadata": metadata,
        "metrics": all_metrics,
    }
    (arguments.output / "metrics.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    report_capital = "300000" if "300000" in all_metrics else next(iter(all_metrics))
    report = render_report(all_metrics[report_capital]["base"], metadata)
    (arguments.output / "report.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
