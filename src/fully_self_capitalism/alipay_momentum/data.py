"""Public Tencent cache assembly for retail-accessible ETF proxies."""

import time
from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from fully_self_capitalism.research.tencent import Instrument, download_daily, load_daily
from fully_self_capitalism.sector_rotation.data import canonicalize_etf_bars
from fully_self_capitalism.sector_rotation.models import ETFSpec

from .models import ProductSpec
from .universe import build_direction_universe


def trim_nonpositive_adjusted_prefix(bars: pd.DataFrame) -> pd.DataFrame:
    """Keep a continuous positive suffix when old forward-adjusted prices cross zero."""
    prices = bars[["open", "close", "high", "low"]]
    invalid = (prices <= 0).any(axis=1) | prices.isna().any(axis=1)
    if not invalid.any():
        return bars.copy()
    last_invalid = bars.index[invalid].max()
    result = bars.loc[bars.index > last_invalid].copy()
    if result.empty:
        raise ValueError("no positive adjusted-price suffix remains")
    return result


def attach_direction_metadata(bars: pd.DataFrame, universe: pd.DataFrame) -> pd.DataFrame:
    """Attach one stable direction and Alipay mapping class to every ETF bar."""
    required = {"symbol", "direction", "asset_group", "mapping_class"}
    missing = required.difference(universe.columns)
    if missing:
        raise ValueError(f"missing universe columns: {sorted(missing)}")
    if universe["symbol"].duplicated().any():
        raise ValueError("duplicate universe symbols")
    result = bars.merge(
        universe[list(required)],
        on="symbol",
        how="inner",
        validate="many_to_one",
    )
    if result.duplicated(["date", "symbol"]).any():
        raise ValueError("duplicate date/symbol bars")
    return result.sort_values(["date", "symbol"]).reset_index(drop=True)


def _download_with_retry(spec: ProductSpec, destination: Path, start_year: int) -> Path:
    last_error: Exception | None = None
    for attempt in range(3):
        try:
            return download_daily(
                Instrument(spec.symbol, spec.exchange), destination, start_year=start_year
            )
        except Exception as error:  # Network adapters must preserve the final HTTP context.
            last_error = error
            if attempt < 2:
                time.sleep(1 + attempt)
    assert last_error is not None
    raise RuntimeError(f"failed to download {spec.symbol} after three attempts") from last_error


def download_retail_history(
    catalog: Iterable[ProductSpec],
    raw_dir: Path,
    *,
    start_year: int = 2005,
) -> pd.DataFrame:
    """Download missing current-listed histories and return a canonical long table."""
    products = tuple(catalog)
    universe = build_direction_universe(products)
    frames = []
    for spec in products:
        if spec.symbol not in set(universe["symbol"]):
            continue
        path = _download_with_retry(spec, raw_dir / f"{spec.symbol}.qfq.json", start_year)
        direction = universe.loc[universe["symbol"].eq(spec.symbol), "direction"].iloc[0]
        loaded = trim_nonpositive_adjusted_prefix(load_daily(path))
        canonical = canonicalize_etf_bars(
            loaded,
            ETFSpec(spec.symbol, spec.exchange, direction, spec.name),
        )
        frames.append(canonical)
    if not frames:
        raise RuntimeError("no retail ETF history was downloaded")
    return attach_direction_metadata(pd.concat(frames, ignore_index=True), universe)
