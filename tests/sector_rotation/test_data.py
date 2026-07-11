import pandas as pd
import pytest

from fully_self_capitalism.sector_rotation.data import canonicalize_etf_bars
from fully_self_capitalism.sector_rotation.models import ETFSpec

SPEC = ETFSpec("512000", "sh", "证券", "证券ETF")


def test_canonical_data_has_amount_and_catalog_metadata():
    bars = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-02", "2024-01-03"]),
            "open": [1.0, 1.1],
            "close": [1.1, 1.2],
            "high": [1.1, 1.2],
            "low": [1.0, 1.1],
            "volume": [100.0, 200.0],
            "amount": [10_000.0, 22_000.0],
        }
    )
    result = canonicalize_etf_bars(bars, SPEC)
    assert result[["symbol", "sector", "amount"]].iloc[-1].to_dict() == {
        "symbol": "512000",
        "sector": "证券",
        "amount": 22_000.0,
    }
    assert not result["amount_estimated"].any()
    assert result["tradable"].all()


def test_missing_amount_converts_tencent_lots_to_fund_units():
    bars = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-02"]),
            "open": [1.0],
            "close": [1.1],
            "high": [1.1],
            "low": [1.0],
            "volume": [100.0],
        }
    )
    result = canonicalize_etf_bars(bars, SPEC)
    assert result.loc[0, "amount"] == pytest.approx(11_000.0)
    assert result.loc[0, "amount_estimated"]


def test_duplicate_dates_are_rejected():
    bars = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-02", "2024-01-02"]),
            "open": [1.0, 1.0],
            "close": [1.1, 1.1],
            "high": [1.1, 1.1],
            "low": [1.0, 1.0],
            "volume": [100.0, 100.0],
        }
    )
    with pytest.raises(ValueError, match="duplicate ETF dates"):
        canonicalize_etf_bars(bars, SPEC)
