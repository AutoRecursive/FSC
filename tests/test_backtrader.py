import backtrader as bt
import pandas as pd


class BuyAndHold(bt.Strategy):
    def next(self) -> None:
        if not self.position:
            self.buy(size=1)


def test_backtrader_runs_with_current_pandas() -> None:
    index = pd.date_range("2024-01-01", periods=5, freq="D")
    close = [100.0, 101.0, 102.0, 103.0, 104.0]
    frame = pd.DataFrame(
        {
            "open": close,
            "high": [price + 1 for price in close],
            "low": [price - 1 for price in close],
            "close": close,
            "volume": [1_000] * len(close),
            "openinterest": [0] * len(close),
        },
        index=index,
    )

    engine = bt.Cerebro(stdstats=False)
    engine.broker.setcash(10_000)
    engine.adddata(bt.feeds.PandasData(dataname=frame))
    engine.addstrategy(BuyAndHold)
    result = engine.run()

    assert len(result) == 1
    assert engine.broker.getvalue() == 10_003
