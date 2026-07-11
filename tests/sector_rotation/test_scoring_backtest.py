import pandas as pd

from fully_self_capitalism.sector_rotation.backtest import backtest_rotation
from fully_self_capitalism.sector_rotation.scoring import score_sectors


def test_negative_relationship_penalizes_target_score():
    features = pd.DataFrame(
        {
            "date": [pd.Timestamp("2024-01-02")] * 2,
            "sector": ["A", "B"],
            "relative_return_5": [2.0, 0.0],
        }
    )
    relationships = pd.DataFrame(
        {
            "source": ["A"],
            "target": ["B"],
            "horizon": [5],
            "coefficient": [-0.5],
            "accepted": [True],
        }
    )
    scores = score_sectors(features, relationships, horizon=5)
    assert scores.loc[scores.sector.eq("B"), "transmission_score"].iloc[0] < 0


def test_signal_trades_next_open_in_lots_and_keeps_cash_nonnegative():
    dates = pd.bdate_range("2024-01-02", periods=4)
    bars = pd.DataFrame(
        [
            {"date": day, "symbol": symbol, "open": price, "close": price, "tradable": True}
            for day, price in zip(dates, [10.0, 11.0, 12.0, 13.0], strict=True)
            for symbol in ("A", "B", "C")
        ]
    )
    scores = pd.DataFrame(
        {
            "date": [dates[0]] * 3,
            "sector": ["X", "Y", "Z"],
            "combined_score": [3, 2, 1],
            "representative_symbol": ["A", "B", "C"],
        }
    )
    result = backtest_rotation(bars, scores, "combined", horizon=5, capital=100_000)
    assert result.fills.iloc[0].date == dates[1]
    assert (result.fills.quantity % 100 == 0).all()
    assert result.equity.cash.min() >= 0
