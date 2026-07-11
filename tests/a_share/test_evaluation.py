import numpy as np
import pandas as pd
import pytest

from fully_self_capitalism.a_share.evaluation import (
    evaluate_periods,
    render_report,
    risk_state_shares,
    split_periods,
    summarize_trading,
)


def test_periods_are_disjoint_and_test_is_last() -> None:
    periods = split_periods("2010-01-01", "2026-06-30")

    assert periods.train.end < periods.validation.start
    assert periods.validation.end < periods.test.start
    assert periods.test.end == "2026-06-30"


def test_split_rejects_dataset_without_locked_test_period() -> None:
    with pytest.raises(ValueError, match="2023"):
        split_periods("2010-01-01", "2022-12-31")


def test_period_evaluation_and_report_preserve_exploratory_warning() -> None:
    dates = pd.date_range("2010-01-01", "2023-01-10", freq="B")
    equity = pd.DataFrame({"date": dates, "equity": 100_000 + np.arange(len(dates))})
    metrics = evaluate_periods(equity, split_periods("2010-01-01", "2023-01-10"))

    report = render_report(metrics, {"universe_complete": False})

    assert set(metrics) == {"train", "validation", "test"}
    assert "探索性" in report
    assert "诊断复核" in report


def test_trading_summary_and_risk_state_shares() -> None:
    dates = pd.date_range("2023-01-01", periods=253, freq="B")
    equity = pd.DataFrame(
        {
            "date": dates,
            "equity": 100_000.0,
            "risk_exposure": [0.0] * 50 + [0.5] * 100 + [1.0] * 103,
        }
    )
    fills = pd.DataFrame({"value": [10_000.0, 12_000.0], "fee": [5.0, 6.0]})

    trading = summarize_trading(fills, equity)
    shares = risk_state_shares(equity)

    assert trading["fills"] == 2
    assert trading["traded_value"] == 22_000.0
    assert trading["fees"] == 11.0
    assert 0.2 < trading["annual_turnover"] < 0.3
    assert sum(shares.values()) == pytest.approx(1.0)
    assert set(shares) == {"0.0", "0.5", "1.0"}
