import pandas as pd

from fully_self_capitalism.alipay_momentum.signals import build_momentum_features
from fully_self_capitalism.alipay_momentum.walk_forward import build_walk_forward_windows


def _history() -> pd.DataFrame:
    dates = pd.bdate_range("2015-01-02", periods=2200)
    return pd.DataFrame(
        [
            {
                "date": day,
                "direction": direction,
                "asset_group": "a_share",
                "direction_return": scale * 0.001,
            }
            for index, day in enumerate(dates)
            for direction, scale in (("A", 1 + index % 3), ("B", -1 + index % 2))
        ]
    )


def test_signals_include_all_declared_horizons_without_future_mutation():
    history = _history()
    horizons = (5, 10, 20, 40, 60, 120)
    cutoff = history.date.drop_duplicates().iloc[-100]
    original = build_momentum_features(history, horizons)
    changed = history.copy()
    changed.loc[changed.date > cutoff, "direction_return"] += 0.5
    mutated = build_momentum_features(changed, horizons)
    columns = ["date", "direction", *[f"relative_momentum_{value}" for value in horizons]]
    pd.testing.assert_frame_equal(
        original.loc[original.date <= cutoff, columns].reset_index(drop=True),
        mutated.loc[mutated.date <= cutoff, columns].reset_index(drop=True),
    )


def test_walk_forward_windows_are_ordered_and_outer_tests_do_not_overlap_selection():
    dates = _history().date.drop_duplicates()
    windows = build_walk_forward_windows(
        dates, initial_train_days=756, validation_days=252, test_days=252
    )
    assert len(windows) >= 4
    for window in windows:
        assert window.train_end < window.validation_start <= window.validation_end
        assert window.validation_end < window.test_start <= window.test_end
    assert all(
        left.test_end < right.test_start for left, right in zip(windows, windows[1:], strict=False)
    )


def test_walk_forward_covers_declared_bull_bear_years():
    windows = build_walk_forward_windows(
        _history().date.drop_duplicates(),
        initial_train_days=252,
        validation_days=126,
        test_days=252,
    )
    covered_years = {
        year
        for window in windows
        for year in range(window.test_start.year, window.test_end.year + 1)
    }
    assert {2018, 2020, 2022} <= covered_years
