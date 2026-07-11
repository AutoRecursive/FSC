"""Backtest a 510300/159919 CSI 300 ETF relative-value strategy."""

import json
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt

from fully_self_capitalism.research.pairs import PairSettings, backtest_pair, summarize
from fully_self_capitalism.research.tencent import (
    Instrument,
    align_pair,
    download_daily,
    load_daily,
)

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "tencent"
RESULT_DIR = ROOT / "experiments" / "results" / "csi300_etf_pairs"


def main() -> None:
    left_path = download_daily(Instrument("510300", "sh"), RAW_DIR / "510300.qfq.json")
    right_path = download_daily(Instrument("159919", "sz"), RAW_DIR / "159919.qfq.json")
    close, open_ = align_pair(load_daily(left_path), load_daily(right_path), "510300", "159919")

    settings = PairSettings()
    result = backtest_pair(close, "510300", "159919", settings, open_prices=open_)
    metrics: dict = {
        "full_period": summarize(result, settings),
        "2021_plus": summarize(result.loc["2021-01-01":], settings),
    }
    metrics["cost_sensitivity"] = {}
    for cost_bps in (0, 1, 2, 3, 5, 10):
        scenario = replace(settings, cost_bps=cost_bps)
        scenario_result = backtest_pair(
            close, "510300", "159919", scenario, open_prices=open_
        )
        summary = summarize(scenario_result, scenario)
        metrics["cost_sensitivity"][str(cost_bps)] = {
            key: summary[key]
            for key in ("total_return", "annual_return", "sharpe_zero_rate", "max_drawdown")
        }

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    result.to_parquet(RESULT_DIR / "daily.parquet")
    (RESULT_DIR / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    figure, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    result["equity"].plot(ax=axes[0], title="510300/159919 relative-value equity")
    result["zscore"].plot(ax=axes[1], title="Rolling residual z-score", linewidth=0.8)
    axes[1].axhline(settings.entry_z, color="tab:red", linestyle="--", linewidth=0.8)
    axes[1].axhline(-settings.entry_z, color="tab:green", linestyle="--", linewidth=0.8)
    figure.tight_layout()
    figure.savefig(RESULT_DIR / "backtest.png", dpi=150)
    plt.close(figure)

    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
