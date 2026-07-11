"""A conservative cash-account execution model for mainland A shares."""

from dataclasses import dataclass
from math import floor

from .models import CostModel


@dataclass(frozen=True)
class Fill:
    code: str
    side: str
    shares: int
    price: float
    fee: float
    reason: str = "filled"

    @property
    def value(self) -> float:
        return self.shares * self.price


@dataclass
class Position:
    total: int = 0
    sellable: int = 0


class Broker:
    def __init__(self, cash: float, costs: CostModel, lot_size: int = 100) -> None:
        if cash < 0:
            raise ValueError("cash must be non-negative")
        if lot_size <= 0:
            raise ValueError("lot_size must be positive")
        self.cash = float(cash)
        self.costs = costs
        self.lot_size = lot_size
        self.positions: dict[str, Position] = {}

    def start_day(self) -> None:
        for position in self.positions.values():
            position.sellable = position.total

    def _fee(self, value: float, *, sell: bool) -> float:
        if value <= 0:
            return 0.0
        fee = max(value * self.costs.commission_rate, self.costs.minimum_commission)
        fee += value * self.costs.transfer_fee
        if sell:
            fee += value * self.costs.sell_stamp_tax
        return fee

    def buy(self, code: str, target_value: float, open_price: float, tradable: bool) -> Fill:
        if not tradable:
            return Fill(code, "buy", 0, open_price, 0.0, "not_tradable")
        if target_value <= 0 or open_price <= 0:
            return Fill(code, "buy", 0, open_price, 0.0, "invalid_order")

        price = open_price * (1 + self.costs.slippage_bps / 10_000)
        shares = floor(target_value / price / self.lot_size) * self.lot_size
        while shares > 0:
            value = shares * price
            fee = self._fee(value, sell=False)
            if value + fee <= self.cash + 1e-12:
                break
            shares -= self.lot_size
        if shares <= 0:
            return Fill(code, "buy", 0, price, 0.0, "insufficient_cash")

        value = shares * price
        fee = self._fee(value, sell=False)
        self.cash -= value + fee
        position = self.positions.setdefault(code, Position())
        position.total += shares
        return Fill(code, "buy", shares, price, fee)

    def sell(self, code: str, shares: int, open_price: float, tradable: bool) -> Fill:
        if not tradable:
            return Fill(code, "sell", 0, open_price, 0.0, "not_tradable")
        position = self.positions.get(code, Position())
        if position.sellable <= 0:
            return Fill(code, "sell", 0, open_price, 0.0, "t_plus_one")
        if shares <= 0 or open_price <= 0:
            return Fill(code, "sell", 0, open_price, 0.0, "invalid_order")

        requested = min(shares, position.sellable)
        if requested < position.total:
            requested = floor(requested / self.lot_size) * self.lot_size
        if requested <= 0:
            return Fill(code, "sell", 0, open_price, 0.0, "below_lot_size")

        price = open_price * (1 - self.costs.slippage_bps / 10_000)
        value = requested * price
        fee = self._fee(value, sell=True)
        self.cash += value - fee
        position.total -= requested
        position.sellable -= requested
        return Fill(code, "sell", requested, price, fee)
