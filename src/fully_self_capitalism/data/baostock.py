"""BaoStock daily-bar downloader with resumable raw caches."""

import argparse
import json
from collections.abc import Iterable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from types import ModuleType

import pandas as pd

FIELDS = (
    "date,code,open,high,low,close,preclose,volume,amount,adjustflag,"
    "tradestatus,pctChg,isST"
)
NUMERIC_COLUMNS = ["open", "high", "low", "close", "preclose", "volume", "amount", "pctChg"]


def normalize_daily(rows: Iterable[dict[str, object]]) -> pd.DataFrame:
    """Normalize BaoStock strings and derive conservative daily tradability flags."""
    frame = pd.DataFrame(rows)
    required = {
        "date",
        "code",
        "open",
        "high",
        "low",
        "close",
        "preclose",
        "volume",
        "amount",
        "tradestatus",
        "isST",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    frame["date"] = pd.to_datetime(frame["date"], errors="raise")
    for column in NUMERIC_COLUMNS:
        if column in frame:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if frame.duplicated(["date", "code"]).any():
        raise ValueError("duplicate date/code bars")
    frame = frame.sort_values(["code", "date"]).reset_index(drop=True)
    frame["is_st"] = frame["isST"].astype(str).eq("1")
    frame["tradable"] = (
        frame["tradestatus"].astype(str).eq("1")
        & frame["volume"].gt(0)
        & frame["open"].gt(0)
        & frame["close"].gt(0)
        & ~frame["is_st"]
    )
    pct_change = frame.get("pctChg", pd.Series(0.0, index=frame.index)).fillna(0)
    one_price = frame["open"].eq(frame["high"]) & frame["open"].eq(frame["low"])
    frame["at_limit_up"] = one_price & pct_change.ge(9.5)
    frame["at_limit_down"] = one_price & pct_change.le(-9.5)
    frame["listing_days"] = frame.groupby("code").cumcount() + 1
    return frame


def _result_rows(result: object) -> list[dict[str, str]]:
    error_code = getattr(result, "error_code", "1")
    if error_code != "0":
        raise RuntimeError(f"BaoStock error {error_code}: {getattr(result, 'error_msg', '')}")
    fields = list(result.fields)
    rows: list[dict[str, str]] = []
    while result.next():
        rows.append(dict(zip(fields, result.get_row_data(), strict=True)))
    return rows


@dataclass
class BaoStockSession(AbstractContextManager[ModuleType]):
    client: ModuleType | None = None

    def __enter__(self) -> ModuleType:
        if self.client is None:
            import baostock as client

            self.client = client
        response = self.client.login()
        if response.error_code != "0":
            raise RuntimeError(f"BaoStock login failed: {response.error_msg}")
        return self.client

    def __exit__(self, *args: object) -> None:
        assert self.client is not None
        self.client.logout()


def list_codes(client: ModuleType, day: str) -> list[str]:
    rows = _result_rows(client.query_all_stock(day=day))
    return sorted(row["code"] for row in rows if row["code"].startswith(("sh.6", "sz.0", "sz.3")))


def _download_year(client: ModuleType, code: str, year: int) -> list[dict[str, str]]:
    result = client.query_history_k_data_plus(
        code,
        FIELDS,
        start_date=f"{year}-01-01",
        end_date=f"{year}-12-31",
        frequency="d",
        adjustflag="2",
    )
    return _result_rows(result)


def download_market(
    start: str,
    end: str,
    raw_dir: Path,
    curated_path: Path,
    *,
    codes: Iterable[str] | None = None,
) -> Path:
    """Download current-universe histories; raw code/year files make retries resumable."""
    start_date = date.fromisoformat(start)
    end_date = date.fromisoformat(end)
    if start_date > end_date:
        raise ValueError("start must not be after end")
    all_rows: list[dict[str, object]] = []
    with BaoStockSession() as client:
        universe = list(codes) if codes is not None else list_codes(client, end)
        for code in universe:
            for year in range(start_date.year, end_date.year + 1):
                path = raw_dir / code / f"{year}.json"
                if path.exists():
                    rows = json.loads(path.read_text(encoding="utf-8"))
                else:
                    rows = _download_year(client, code, year)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    temporary = path.with_suffix(".json.tmp")
                    temporary.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
                    temporary.replace(path)
                all_rows.extend(rows)
    if not all_rows:
        raise RuntimeError("BaoStock returned no daily bars")

    frame = normalize_daily(all_rows)
    mask = frame["date"].between(pd.Timestamp(start), pd.Timestamp(end))
    frame = frame.loc[mask].copy()
    frame["industry"] = "未知"
    curated_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(curated_path, index=False)
    metadata = {
        "source": "BaoStock",
        "start": start,
        "end": end,
        "adjustment": "forward",
        "universe_complete": False,
        "industry_history_complete": False,
        "warning": "Current end-date universe may omit delisted stocks; results are exploratory.",
    }
    curated_path.with_suffix(".metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return curated_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2010-01-01")
    parser.add_argument("--end", default=str(date.today()))
    parser.add_argument("--raw", type=Path, default=Path("data/raw/baostock"))
    parser.add_argument(
        "--output", type=Path, default=Path("data/curated/baostock/daily.parquet")
    )
    arguments = parser.parse_args()
    path = download_market(arguments.start, arguments.end, arguments.raw, arguments.output)
    print(path)


if __name__ == "__main__":
    main()
