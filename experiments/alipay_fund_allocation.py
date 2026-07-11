"""Run the frozen Alipay-style four-fund allocation comparison."""

import json
from pathlib import Path

import pandas as pd

from fully_self_capitalism.a_share.evaluation import evaluate
from fully_self_capitalism.research.fund_allocation_backtest import backtest_funds
from fully_self_capitalism.research.fund_execution import FundFeeModel
from fully_self_capitalism.research.tencent import load_daily

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "tencent-alipay-proxies"
OUTPUT = ROOT / "experiments" / "results" / "alipay-fund-allocation"


def main() -> None:
    source = {
        code: load_daily(RAW / f"{code}.qfq.json")["close"]
        for code in ("510300", "510880", "511010", "518880", "511880")
    }
    results: dict = {}
    for stock in ("510880", "510300"):
        prices = pd.DataFrame(
            {
                "stock": source[stock],
                "bond": source["511010"],
                "gold": source["518880"],
                "money": source["511880"],
            }
        ).loc["2014-01-01":].dropna()
        results[stock] = {}
        for mode in ("fixed", "monthly", "weekly", "weekly_buffered"):
            results[stock][mode] = {}
            scenarios = {
                "base": FundFeeModel(),
                "double": FundFeeModel(annual_service_rate=0.008, redemption_multiplier=2),
            }
            for name, fees in scenarios.items():
                backtest = backtest_funds(prices, mode, fees=fees)
                diagnostic = backtest.equity.loc[backtest.equity["date"] >= "2023-01-01"]
                results[stock][mode][name] = {
                    "full": evaluate(backtest.equity[["date", "equity"]]),
                    "diagnostic": evaluate(diagnostic[["date", "equity"]]),
                    "signals": len(backtest.signals),
                    "average_weights": backtest.weights.drop(columns="date").mean().to_dict(),
                }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "metrics.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
