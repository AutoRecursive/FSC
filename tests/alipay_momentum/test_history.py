import pandas as pd
import pytest

from fully_self_capitalism.alipay_momentum.history import (
    InsufficientCoverage,
    build_direction_history,
    require_regime_coverage,
)


def _history() -> pd.DataFrame:
    dates = pd.bdate_range("2019-01-02", periods=400)
    rows = []
    for symbol, start in (("old_etf", 0), ("new_etf", 260)):
        for index, day in enumerate(dates[start:], start=start):
            rows.append(
                {
                    "date": day,
                    "symbol": symbol,
                    "direction": "a_share:沪深300",
                    "asset_group": "a_share",
                    "mapping_class": "沪深300指数/ETF联接",
                    "close": 1 + index / 1000,
                    "amount": 100_000_000,
                }
            )
    return pd.DataFrame(rows)


def test_future_etf_never_backfills_direction_history():
    result = build_direction_history(_history(), minimum_history=20)
    early = result.eligibility.loc[
        result.eligibility.date < pd.Timestamp("2020-01-01"), "symbol"
    ]
    assert "new_etf" not in set(early)


def test_direction_proxy_records_single_and_multiple_product_periods():
    result = build_direction_history(_history(), minimum_history=20)
    assert result.proxies.product_count.min() == 1
    assert result.proxies.product_count.max() == 2
    assert set(result.proxies.source_type) == {"etf"}


def test_history_reports_insufficient_early_breadth_instead_of_shortening_test():
    proxies = build_direction_history(_history(), minimum_history=20).proxies
    with pytest.raises(InsufficientCoverage, match="2019"):
        require_regime_coverage(proxies, start_year=2019, minimum_directions=6)
