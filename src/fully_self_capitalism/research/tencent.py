"""Minimal Tencent daily-bar adapter for A-share research."""

import json
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

KLINE_URL = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
KLINE_FIELDS = ["date", "open", "close", "high", "low", "volume"]


@dataclass(frozen=True)
class Instrument:
    symbol: str
    exchange: str

    @property
    def secid(self) -> str:
        return f"{self.exchange}{self.symbol}"


def download_daily(instrument: Instrument, destination: Path, start_year: int = 2016) -> Path:
    """Cache forward-adjusted Tencent bars, paginated by calendar year."""
    if destination.exists():
        return destination

    rows: dict[str, list[str]] = {}
    current_year = date.today().year
    for year in range(start_year, current_year + 1):
        start = f"{year}-01-01"
        end = str(min(date(year + 1, 1, 1), date.today() + timedelta(days=1)))
        parameter = f"{instrument.secid},day,{start},{end},400,qfq"
        response = requests.get(KLINE_URL, params={"param": parameter}, timeout=30)
        response.raise_for_status()
        payload = response.json()
        data = payload.get("data", {}).get(instrument.secid, {})
        bars = data.get("qfqday") or data.get("day") or []
        for bar in bars:
            rows[bar[0]] = bar[:6]

    if not rows:
        raise RuntimeError(f"Tencent returned no bars for {instrument.secid}")

    raw = {
        "source": "Tencent fqkline",
        "symbol": instrument.symbol,
        "exchange": instrument.exchange,
        "adjustment": "qfq",
        "bars": [rows[key] for key in sorted(rows)],
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
    return destination


def load_daily(path: Path) -> pd.DataFrame:
    payload = json.loads(path.read_text(encoding="utf-8"))
    frame = pd.DataFrame(payload["bars"], columns=KLINE_FIELDS)
    frame["date"] = pd.to_datetime(frame["date"])
    numeric_columns = [column for column in KLINE_FIELDS if column != "date"]
    frame[numeric_columns] = frame[numeric_columns].apply(pd.to_numeric, errors="coerce")
    return frame.set_index("date").sort_index().dropna(subset=["open", "close"])


def align_pair(
    left: pd.DataFrame, right: pd.DataFrame, left_name: str, right_name: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    index = left.index.intersection(right.index)
    close = pd.DataFrame(
        {left_name: left.loc[index, "close"], right_name: right.loc[index, "close"]}
    )
    open_ = pd.DataFrame({left_name: left.loc[index, "open"], right_name: right.loc[index, "open"]})
    return close, open_
