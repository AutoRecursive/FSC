import pandas as pd

from fully_self_capitalism.sector_rotation.evaluation import summarize_equity


def test_summary_reports_return_risk_and_turnover():
    equity = pd.DataFrame(
        {
            "date": pd.bdate_range("2024-01-02", periods=4),
            "equity": [100.0, 102.0, 101.0, 104.0],
        }
    )
    fills = pd.DataFrame({"quantity": [100], "price": [10.0], "fee": [5.0]})
    result = summarize_equity(equity, fills, initial_capital=100.0)
    assert result["total_return"] == 0.04
    assert result["max_drawdown"] < 0
    assert result["turnover"] == 10.0
    assert result["fees"] == 5.0
