import numpy as np
import pandas as pd

from fully_self_capitalism.sector_rotation.models import RotationSettings
from fully_self_capitalism.sector_rotation.relationships import (
    _requires_bootstrap,
    benjamini_hochberg,
    discover_relationships,
)


def _synthetic() -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2017-01-02", periods=900)
    source = rng.normal(size=len(dates))
    rows = []
    for target, effect in (("A", 0.0), ("B", 0.45), ("C", -0.45)):
        noise = rng.normal(scale=0.25, size=len(dates))
        forward = effect * source + noise
        own = source if target == "A" else rng.normal(size=len(dates))
        for index, day in enumerate(dates):
            rows.append(
                {
                    "date": day,
                    "sector": target,
                    "relative_return_5": own[index],
                    "forward_relative_5": forward[index],
                    "market_return": 0.0,
                    "market_volatility": 0.01,
                }
            )
    frame = pd.DataFrame(rows)
    boundary = dates[600]
    return frame[frame.date < boundary], frame[frame.date >= boundary]


def test_recovers_positive_diffusion_and_negative_seesaw():
    train, validation = _synthetic()
    settings = RotationSettings(
        horizons=(5,),
        bootstrap_resamples=100,
        minimum_effect_bps=1,
        minimum_rolling_consistency=0.5,
    )
    found = discover_relationships(train, validation, settings)
    signs = {
        (row.source, row.target): np.sign(row.coefficient)
        for row in found.loc[found.accepted].itertuples()
    }
    assert signs[("A", "B")] == 1
    assert signs[("A", "C")] == -1


def test_benjamini_hochberg_is_monotone_and_caps_values():
    adjusted = benjamini_hochberg(np.array([0.001, 0.02, 0.9, 0.04]))
    ordered = adjusted[np.argsort(np.array([0.001, 0.02, 0.9, 0.04]))]
    assert np.all(np.diff(ordered) >= 0)
    assert np.all((adjusted >= 0) & (adjusted <= 1))
    assert adjusted[0] <= 0.01


def test_bootstrap_is_reserved_for_analytic_candidates():
    assert _requires_bootstrap(0.05)
    assert not _requires_bootstrap(0.50)
