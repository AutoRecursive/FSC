import pandas as pd

from fully_self_capitalism.alipay_momentum.data import (
    attach_direction_metadata,
    trim_nonpositive_adjusted_prefix,
)


def test_canonical_bars_attach_direction_and_mapping_without_duplicates():
    bars = pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-02", "2020-01-03"]),
            "symbol": ["510300", "510300"],
            "open": [4.0, 4.1],
            "close": [4.1, 4.2],
            "amount": [100_000_000, 120_000_000],
        }
    )
    universe = pd.DataFrame(
        {
            "symbol": ["510300"],
            "direction": ["a_share:沪深300"],
            "asset_group": ["a_share"],
            "mapping_class": ["沪深300指数/ETF联接"],
        }
    )
    result = attach_direction_metadata(bars, universe)
    assert result.direction.nunique() == 1
    assert result.mapping_class.iloc[0] == "沪深300指数/ETF联接"


def test_nonpositive_forward_adjusted_prefix_is_trimmed_without_bridging_return():
    bars = pd.DataFrame(
        {
            "open": [-0.1, 0.0, 1.0, 1.1],
            "close": [-0.1, 0.0, 1.0, 1.1],
            "high": [-0.1, 0.0, 1.0, 1.1],
            "low": [-0.1, 0.0, 1.0, 1.1],
        },
        index=pd.bdate_range("2005-01-03", periods=4),
    )
    result = trim_nonpositive_adjusted_prefix(bars)
    assert result.index.min() == bars.index[2]
    assert (result[["open", "close", "high", "low"]] > 0).all().all()
