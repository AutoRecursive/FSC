import pandas as pd

from fully_self_capitalism.sector_rotation.features import build_features, make_time_split


def _proxies() -> pd.DataFrame:
    dates = pd.bdate_range("2020-01-01", periods=300)
    return pd.DataFrame(
        [
            {"date": day, "sector": sector, "sector_return": 0.001 * scale}
            for day_index, day in enumerate(dates)
            for sector, scale in (("A", 1 + day_index % 3), ("B", -1 + day_index % 2))
        ]
    )


def test_features_contain_all_parallel_horizons():
    proxies = _proxies()
    market = proxies.groupby("date")["sector_return"].mean()
    result = build_features(proxies, market, (5, 10, 20))
    assert {"relative_return_5", "relative_return_10", "relative_return_20"} <= set(result)
    assert {"forward_relative_5", "forward_relative_10", "forward_relative_20"} <= set(result)


def test_future_mutation_does_not_change_past_predictors():
    proxies = _proxies()
    cutoff = proxies.date.drop_duplicates().iloc[-30]
    market = proxies.groupby("date")["sector_return"].mean()
    original = build_features(proxies, market, (5, 10, 20))
    changed = proxies.copy()
    changed.loc[changed.date > cutoff, "sector_return"] += 1
    mutated_market = changed.groupby("date")["sector_return"].mean()
    mutated = build_features(changed, mutated_market, (5, 10, 20))
    predictors = ["date", "sector", "relative_return_5", "relative_return_10", "relative_return_20"]
    pd.testing.assert_frame_equal(
        original.loc[original.date <= cutoff, predictors].reset_index(drop=True),
        mutated.loc[mutated.date <= cutoff, predictors].reset_index(drop=True),
    )


def test_split_is_sixty_twenty_twenty_and_purges_forward_boundary():
    dates = pd.bdate_range("2020-01-01", periods=100)
    split = make_time_split(dates)
    assert split.train_end == dates[59].date()
    assert split.validation_end == dates[79].date()
    assert split.test_end == dates[-1].date()
