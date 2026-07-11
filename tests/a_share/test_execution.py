import pytest

from fully_self_capitalism.a_share.execution import Broker
from fully_self_capitalism.a_share.models import CostModel


def test_buy_uses_board_lots_and_minimum_commission() -> None:
    broker = Broker(cash=100_000, costs=CostModel(slippage_bps=0))

    fill = broker.buy("sh.600000", target_value=10_050, open_price=10.0, tradable=True)

    assert fill.shares == 1_000
    assert fill.fee == pytest.approx(5.1)
    assert broker.cash == pytest.approx(89_994.9)


def test_same_day_purchase_is_not_sellable() -> None:
    broker = Broker(cash=100_000, costs=CostModel(slippage_bps=0))
    broker.buy("sh.600000", 10_000, 10.0, tradable=True)

    fill = broker.sell("sh.600000", 1_000, 10.0, tradable=True)

    assert fill.shares == 0
    assert fill.reason == "t_plus_one"


def test_position_becomes_sellable_next_day() -> None:
    broker = Broker(cash=100_000, costs=CostModel(slippage_bps=0))
    broker.buy("sh.600000", 10_000, 10.0, tradable=True)
    broker.start_day()

    fill = broker.sell("sh.600000", 1_000, 10.0, tradable=True)

    assert fill.shares == 1_000
    assert broker.positions["sh.600000"].total == 0


def test_untradable_order_does_not_change_account() -> None:
    broker = Broker(cash=100_000, costs=CostModel())

    fill = broker.buy("sz.000001", 10_000, 10.0, tradable=False)

    assert fill.shares == 0
    assert fill.reason == "not_tradable"
    assert broker.cash == 100_000
