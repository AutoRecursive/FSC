import numpy as np
import pandas as pd

from fully_self_capitalism.sector_rotation.models import RotationSettings
from fully_self_capitalism.sector_rotation.proxies import build_sector_proxies


def _bars() -> pd.DataFrame:
    dates = pd.bdate_range("2023-01-02", periods=145)
    rows = []
    for symbol, scale in (("A", 1.0), ("B", 2.0)):
        for index, day in enumerate(dates):
            close = scale * (100 + index)
            rows.append(
                {
                    "date": day,
                    "symbol": symbol,
                    "sector": "芯片",
                    "close": close,
                    "amount": 1_000 + (500 if symbol == "B" else 0),
                }
            )
    return pd.DataFrame(rows)


def test_etf_needs_prior_history_and_lagged_liquidity():
    settings = RotationSettings(minimum_history=120, minimum_average_amount=100)
    result = build_sector_proxies(_bars(), settings)
    eligibility = result.eligibility
    first = eligibility.loc[eligibility.symbol.eq("A") & eligibility.eligible, "date"].min()
    expected = pd.bdate_range("2023-01-02", periods=145)[120]
    assert first == expected


def test_representative_ignores_signal_day_liquidity_spike():
    settings = RotationSettings(minimum_history=120, minimum_average_amount=100)
    bars = _bars()
    original = build_sector_proxies(bars, settings).proxies.iloc[-1].representative_symbol
    bars.loc[(bars.symbol == "A") & (bars.date == bars.date.max()), "amount"] = 10**12
    changed = build_sector_proxies(bars, settings).proxies.iloc[-1].representative_symbol
    assert original == changed == "B"


def test_sector_proxy_equal_weights_eligible_constituent_returns():
    settings = RotationSettings(minimum_history=120, minimum_average_amount=100)
    output = build_sector_proxies(_bars(), settings).proxies.dropna(subset=["sector_return"])
    row = output.iloc[-1]
    assert row.constituent_count == 2
    assert np.isfinite(row.sector_return)
    assert not row.single_etf_proxy
