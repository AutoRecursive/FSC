"""Run the frozen ordinary-ETF defensive allocation experiment."""

import json
from pathlib import Path

import pandas as pd

from fully_self_capitalism.a_share.evaluation import evaluate
from fully_self_capitalism.research.multi_asset import AssetSpec, DefensiveSettings
from fully_self_capitalism.research.multi_asset_backtest import backtest_defensive_etfs
from fully_self_capitalism.research.tencent import load_daily

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "tencent-etf-defensive"
OUTPUT = ROOT / "experiments" / "results" / "multi-asset-defensive"
SPECS = {
    "510300": AssetSpec("510300", "沪深300", "stock"),
    "510880": AssetSpec("510880", "红利", "stock"),
    "510500": AssetSpec("510500", "中证500", "stock"),
    "515030": AssetSpec("515030", "新能源车", "stock", industry=True),
    "512480": AssetSpec("512480", "半导体", "stock", industry=True),
    "512760": AssetSpec("512760", "芯片", "stock", industry=True),
    "511010": AssetSpec("511010", "国债", "bond"),
    "511260": AssetSpec("511260", "十年国债", "bond"),
    "511880": AssetSpec("511880", "货币", "bond"),
    "518880": AssetSpec("518880", "黄金", "gold"),
}


def main() -> None:
    prices = pd.DataFrame(
        {code: load_daily(RAW / f"{code}.qfq.json")["close"] for code in SPECS}
    ).loc["2014-01-01":]
    result = backtest_defensive_etfs(prices, SPECS, DefensiveSettings())
    validation = result.equity.loc[
        result.equity["date"] >= "2019-01-01", ["date", "equity"]
    ]
    diagnostic = result.equity.loc[
        result.equity["date"] >= "2023-01-01", ["date", "equity"]
    ]
    metrics = {
        "full": evaluate(result.equity[["date", "equity"]]),
        "validation": evaluate(validation),
        "diagnostic": evaluate(diagnostic),
        "turnover": float(result.turnover.sum()),
        "average_weights": result.weights.drop(columns="date").mean().to_dict(),
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    result.equity.to_parquet(OUTPUT / "equity.parquet", index=False)
    result.weights.to_parquet(OUTPUT / "weights.parquet", index=False)
    (OUTPUT / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
