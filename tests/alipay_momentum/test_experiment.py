import json

import numpy as np
import pandas as pd

from experiments.alipay_accessible_momentum import _direction_at, run_experiment


def _long_history() -> pd.DataFrame:
    rng = np.random.default_rng(11)
    dates = pd.bdate_range("2015-01-02", "2026-07-10")
    directions = [
        ("a_share:沪深300", "a_share", "沪深300指数/ETF联接"),
        ("a_share:中证500", "a_share", "中证500指数/ETF联接"),
        ("a_share:创业板", "a_share", "创业板指数/ETF联接"),
        ("a_share:红利", "a_share", "红利指数/ETF联接"),
        ("a_share:消费", "a_share", "消费指数/ETF联接"),
        ("a_share:医药", "a_share", "医药指数/ETF联接"),
        ("bond:国债", "bond", "债券指数/纯债基金"),
        ("gold_commodity:黄金", "gold_commodity", "黄金ETF联接"),
    ]
    rows = []
    for number, (direction, group, mapping) in enumerate(directions):
        cycle = np.sin(np.arange(len(dates)) / (80 + number * 9)) * 0.001
        noise = rng.normal(0, 0.004 if group == "a_share" else 0.0015, len(dates))
        returns = 0.00015 + cycle + noise
        for day, value in zip(dates, returns, strict=True):
            rows.append(
                {
                    "date": day,
                    "direction": direction,
                    "asset_group": group,
                    "mapping_class": mapping,
                    "direction_return": value,
                }
            )
    return pd.DataFrame(rows)


def test_benchmark_direction_prefers_exact_match_over_prefixed_sector():
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-02", "2024-01-02"]),
            "direction": ["a_share:沪深300", "a_share:沪深300医药卫生"],
        }
    )
    assert _direction_at(frame, pd.Timestamp("2024-01-02"), "沪深300") == "a_share:沪深300"


def test_experiment_writes_windows_regimes_optimization_and_action_sheet(tmp_path):
    paths = run_experiment(_long_history(), tmp_path, fast=True)
    assert {
        "window_metrics",
        "regime_metrics",
        "optimization_ledger",
        "locked_metrics",
        "neighbor_metrics",
        "actions",
        "fallback_actions",
        "manifest",
    } <= set(paths)
    actions = pd.read_parquet(paths["actions"])
    fallback = pd.read_parquet(paths["fallback_actions"])
    assert actions.mapping_class.notna().all()
    assert set(actions.action) <= {"subscribe", "redeem", "no_action", "hold_fee_block"}
    ledger = pd.read_parquet(paths["optimization_ledger"])
    assert len(ledger) >= 2
    locked = pd.read_parquet(paths["locked_metrics"])
    assert {"fixed_annual_return", "csi300_annual_return", "equal_annual_return"} <= set(locked)
    assert {"fixed_max_drawdown", "double_fee_annual_return"} <= set(locked)
    assert not pd.read_parquet(paths["neighbor_metrics"]).empty
    assert abs(actions.target_weight.sum() - 1) < 1e-12
    assert abs(fallback.target_weight.sum() - 1) < 1e-12
    manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    assert manifest["locked_start"] == "2025-01-01"
    assert manifest["optimization_uses_locked_data"] is False
