"""Canonical market-data assembly for ETF sector studies."""

from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from fully_self_capitalism.research.tencent import Instrument, download_daily, load_daily

from .models import ETFSpec

PRICE_COLUMNS = ("open", "close", "high", "low")


def canonicalize_etf_bars(bars: pd.DataFrame, spec: ETFSpec) -> pd.DataFrame:
    """Validate one ETF history and attach stable catalog metadata."""
    frame = bars.reset_index() if "date" not in bars.columns else bars.copy()
    required = {"date", "open", "close", "high", "low", "volume"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"missing ETF columns: {sorted(missing)}")
    frame["date"] = pd.to_datetime(frame["date"], errors="raise")
    if frame["date"].duplicated().any():
        raise ValueError("duplicate ETF dates")
    numeric = [*PRICE_COLUMNS, "volume"]
    frame[numeric] = frame[numeric].apply(pd.to_numeric, errors="coerce")
    prices = frame[list(PRICE_COLUMNS)]
    if prices.isna().any().any() or (prices <= 0).any().any():
        raise ValueError("ETF prices must be positive numbers")
    if "amount" in frame:
        frame["amount"] = pd.to_numeric(frame["amount"], errors="coerce")
        frame["amount_estimated"] = frame["amount"].isna()
        estimated = frame["close"] * frame["volume"] * 100
        frame["amount"] = frame["amount"].fillna(estimated)
    else:
        # Tencent ETF volume is reported in 100-unit lots.
        frame["amount"] = frame["close"] * frame["volume"] * 100
        frame["amount_estimated"] = True
    frame["symbol"] = spec.symbol
    frame["exchange"] = spec.exchange
    frame["sector"] = spec.sector
    frame["name"] = spec.name
    frame["tradable"] = frame["open"].gt(0) & frame["close"].gt(0) & frame["volume"].gt(0)
    return frame.sort_values("date").reset_index(drop=True)


def load_or_download_catalog(
    catalog: Iterable[ETFSpec], raw_dir: Path, *, start_year: int = 2010
) -> pd.DataFrame:
    """Load cached Tencent histories, downloading only missing ETF files."""
    frames: list[pd.DataFrame] = []
    for spec in catalog:
        path = raw_dir / f"{spec.symbol}.qfq.json"
        download_daily(Instrument(spec.symbol, spec.exchange), path, start_year=start_year)
        frames.append(canonicalize_etf_bars(load_daily(path), spec))
    if not frames:
        raise ValueError("ETF catalog must not be empty")
    result = pd.concat(frames, ignore_index=True)
    if result.duplicated(["date", "symbol"]).any():
        raise ValueError("duplicate date/symbol bars")
    return result.sort_values(["date", "symbol"]).reset_index(drop=True)
