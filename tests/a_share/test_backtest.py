import numpy as np
import pandas as pd

from fully_self_capitalism.a_share.backtest import run_backtest
from fully_self_capitalism.a_share.evaluation import evaluate
from fully_self_capitalism.a_share.models import CostModel, StrategySettings


def synthetic_market() -> pd.DataFrame:
    dates = pd.date_range("2020-01-01", periods=300, freq="B")
    rows = []
    industries = ("汽车", "电子", "银行", "医药", "消费")
    for number in range(10):
        close = 10 + number + np.arange(len(dates)) * (0.01 + number / 10_000)
        rows.extend(
            {
                "date": date,
                "code": f"sz.{number:06d}",
                "industry": industries[number % len(industries)],
                "open": price,
                "close": price,
                "volume": 1_000_000,
                "tradable": True,
                "at_limit_up": False,
                "at_limit_down": False,
            }
            for date, price in zip(dates, close, strict=True)
        )
    return pd.DataFrame(rows)


def test_orders_execute_after_signal_and_equity_is_finite() -> None:
    market = synthetic_market()
    result = run_backtest(market, StrategySettings(), CostModel(slippage_bps=0), 200_000)

    assert result.equity["equity"].notna().all()
    assert not result.fills.empty
    assert (result.fills["date"] > result.fills["signal_date"]).all()
    assert result.equity["cash"].ge(0).all()

    monthly = market.assign(month=market["date"].dt.to_period("M")).groupby("month")["date"].max()
    ordinary_signals = result.fills.loc[
        result.fills["reason"] == "monthly_rebalance", "signal_date"
    ].drop_duplicates()
    assert all(date == monthly.loc[date.to_period("M")] for date in ordinary_signals)


def test_backtest_records_three_level_risk_exposure() -> None:
    result = run_backtest(
        synthetic_market(), StrategySettings(), CostModel(slippage_bps=0), 200_000
    )

    assert "risk_exposure" in result.equity
    assert set(result.equity["risk_exposure"].unique()) <= {0.0, 0.5, 1.0}


def test_evaluation_reports_explicit_acceptance_thresholds() -> None:
    dates = pd.date_range("2020-01-01", periods=253, freq="B")
    equity = pd.DataFrame({"date": dates, "equity": 100_000 * (1.0004 ** np.arange(253))})

    metrics = evaluate(equity)

    assert metrics["annual_return"] > 0.08
    assert metrics["max_drawdown"] == 0
    assert metrics["passed"]
