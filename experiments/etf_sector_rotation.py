"""Run the pre-registered broad ETF sector-rotation study."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from fully_self_capitalism.sector_rotation.backtest import backtest_rotation
from fully_self_capitalism.sector_rotation.catalog import DEFAULT_CATALOG
from fully_self_capitalism.sector_rotation.data import load_or_download_catalog
from fully_self_capitalism.sector_rotation.evaluation import summarize_equity
from fully_self_capitalism.sector_rotation.features import (
    build_features,
    make_time_split,
    split_masks,
)
from fully_self_capitalism.sector_rotation.models import RotationSettings
from fully_self_capitalism.sector_rotation.proxies import build_sector_proxies
from fully_self_capitalism.sector_rotation.relationships import discover_relationships
from fully_self_capitalism.sector_rotation.scoring import score_sectors


def run_study(
    bars: pd.DataFrame,
    output: Path,
    settings: RotationSettings,
    *,
    capital: float,
) -> dict[str, Path]:
    """Freeze relationships before running all locked-test portfolios."""
    output.mkdir(parents=True, exist_ok=True)
    proxy_result = build_sector_proxies(bars, settings)
    proxies = proxy_result.proxies
    counts = proxies.groupby("date")["sector"].nunique()
    valid_dates = counts[counts >= settings.minimum_sectors].index
    proxies = proxies.loc[proxies["date"].isin(valid_dates)].copy()
    if proxies.empty:
        raise RuntimeError("fewer than minimum sectors survive point-in-time rules")
    market = proxies.groupby("date")["sector_return"].mean()
    features = build_features(proxies, market, settings.horizons)
    split = make_time_split(features["date"])
    masks = split_masks(features, split, purge=max(settings.horizons))
    relationships = discover_relationships(
        features.loc[masks["train"]], features.loc[masks["validation"]], settings
    )
    test_features = features.loc[masks["test"]].copy()
    representatives = proxies[["date", "sector", "representative_symbol"]]
    locked_bars = bars.loc[bars["date"].ge(test_features["date"].min())].copy()

    metric_rows: list[dict[str, object]] = []
    equity_outputs: list[pd.DataFrame] = []
    fill_outputs: list[pd.DataFrame] = []
    for horizon in settings.horizons:
        scored = score_sectors(test_features, relationships, horizon=horizon)
        scored = scored.merge(representatives, on=["date", "sector"], how="left")
        rebalance_dates = pd.DatetimeIndex(scored["date"].unique()).sort_values()[::horizon]
        scored = scored.loc[scored["date"].isin(rebalance_dates)]
        for model in ("momentum", "transmission", "combined"):
            result = backtest_rotation(
                locked_bars,
                scored,
                model,
                horizon=horizon,
                capital=capital,
                top_k=settings.top_k,
            )
            metrics = summarize_equity(result.equity, result.fills, initial_capital=capital)
            metric_rows.append({"horizon": horizon, "model": model, **metrics})
            equity_outputs.append(result.equity.assign(horizon=horizon, model=model))
            fill_outputs.append(result.fills.assign(horizon=horizon, model=model))

    paths = {
        "metrics": output / "metrics.parquet",
        "relationships": output / "relationships.parquet",
        "equity": output / "equity.parquet",
        "fills": output / "fills.parquet",
        "manifest": output / "manifest.json",
    }
    pd.DataFrame(metric_rows).to_parquet(paths["metrics"], index=False)
    relationships.to_parquet(paths["relationships"], index=False)
    pd.concat(equity_outputs, ignore_index=True).to_parquet(paths["equity"], index=False)
    pd.concat(fill_outputs, ignore_index=True).to_parquet(paths["fills"], index=False)
    paths["manifest"].write_text(
        json.dumps(
            {"settings": asdict(settings), "split": asdict(split), "capital": capital},
            default=str,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2010-01-01")
    parser.add_argument("--end", default="2026-07-10")
    parser.add_argument("--capital", type=float, default=300_000)
    parser.add_argument(
        "--data", type=Path, default=Path("data/curated/tencent-sector-rotation/daily.parquet")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("experiments/results/etf-sector-rotation")
    )
    parser.add_argument("--bootstrap-resamples", type=int, default=2_000)
    arguments = parser.parse_args()
    if arguments.data.exists():
        bars = pd.read_parquet(arguments.data)
    else:
        bars = load_or_download_catalog(DEFAULT_CATALOG, Path("data/raw/tencent-sector-rotation"))
        bars = bars.loc[bars["date"].between(arguments.start, arguments.end)]
        bars["tradable"] = bars["open"].gt(0) & bars["close"].gt(0)
        arguments.data.parent.mkdir(parents=True, exist_ok=True)
        bars.to_parquet(arguments.data, index=False)
    settings = RotationSettings(bootstrap_resamples=arguments.bootstrap_resamples)
    run_study(bars, arguments.output, settings, capital=arguments.capital)
    print(arguments.output)


if __name__ == "__main__":
    main()
