import pandas as pd

from experiments.etf_sector_rotation import run_study
from fully_self_capitalism.sector_rotation.models import RotationSettings


def test_study_writes_all_horizons_and_model_metrics(tmp_path):
    dates = pd.bdate_range("2020-01-02", periods=420)
    rows = []
    for number in range(9):
        symbol = f"{number:06d}"
        for index, day in enumerate(dates):
            price = 10 + number + index * 0.01
            rows.append(
                {
                    "date": day,
                    "symbol": symbol,
                    "sector": f"S{number}",
                    "open": price,
                    "close": price,
                    "amount": 1_000_000,
                    "tradable": True,
                }
            )
    settings = RotationSettings(
        minimum_history=20,
        minimum_average_amount=100,
        bootstrap_resamples=5,
        minimum_effect_bps=1,
    )
    run_study(pd.DataFrame(rows), tmp_path, settings, capital=100_000)
    metrics = pd.read_parquet(tmp_path / "metrics.parquet")
    assert set(metrics.horizon) == {5, 10, 20}
    assert {"momentum", "transmission", "combined"} <= set(metrics.model)
    equity = pd.read_parquet(tmp_path / "equity.parquet")
    manifest = pd.read_json(tmp_path / "manifest.json", typ="series")
    assert equity.date.min() > pd.Timestamp(manifest["split"]["validation_end"])
    assert (tmp_path / "relationships.parquet").exists()
    assert (tmp_path / "manifest.json").exists()
