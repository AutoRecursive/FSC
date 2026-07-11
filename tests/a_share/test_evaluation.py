import numpy as np
import pandas as pd
import pytest

from fully_self_capitalism.a_share.evaluation import evaluate_periods, render_report, split_periods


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
    assert "锁定测试" in report
