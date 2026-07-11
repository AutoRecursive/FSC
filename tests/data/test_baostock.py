import pandas as pd

from fully_self_capitalism.data.baostock import normalize_daily


def test_normalize_daily_marks_untradable_and_numeric() -> None:
    frame = normalize_daily(
        [
            {
                "date": "2024-01-02",
                "code": "sh.600000",
                "open": "10",
                "high": "10.3",
                "low": "9.9",
                "close": "10.2",
                "preclose": "10",
                "volume": "0",
                "amount": "0",
                "tradestatus": "0",
                "isST": "0",
            }
        ]
    )

    assert frame.loc[0, "close"] == 10.2
    assert not bool(frame.loc[0, "tradable"])
    assert pd.api.types.is_datetime64_any_dtype(frame["date"])


def test_normalize_daily_rejects_duplicate_bars() -> None:
    row = {
        "date": "2024-01-02",
        "code": "sh.600000",
        "open": "10",
        "high": "10",
        "low": "10",
        "close": "10",
        "preclose": "10",
        "volume": "100",
        "amount": "1000",
        "tradestatus": "1",
        "isST": "0",
    }

    try:
        normalize_daily([row, row])
    except ValueError as error:
        assert "duplicate" in str(error)
    else:
        raise AssertionError("duplicate rows must be rejected")
