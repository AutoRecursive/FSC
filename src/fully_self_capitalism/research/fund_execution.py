"""Settlement and fee primitives for retail off-exchange funds."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class FundFeeModel:
    annual_service_rate: float = 0.004
    subscription_rate: float = 0.0
    redemption_multiplier: float = 1.0

    def redemption_rate(self, holding_days: int) -> float:
        if holding_days < 0:
            raise ValueError("holding_days must be non-negative")
        if holding_days < 7:
            return 0.015 * self.redemption_multiplier
        if holding_days < 30:
            return 0.005 * self.redemption_multiplier
        return 0.0

    def daily_service_fee(self, value: float) -> float:
        return max(value, 0) * self.annual_service_rate / 365.25


@dataclass
class SettlementLedger:
    cash: float
    settlement_days: int = 2
    fees: FundFeeModel = field(default_factory=FundFeeModel)
    pending: list[tuple[int, float]] = field(default_factory=list)

    def redeem(self, value: float, holding_days: int, session: int) -> float:
        if value < 0:
            raise ValueError("value must be non-negative")
        fee = value * self.fees.redemption_rate(holding_days)
        self.pending.append((session + self.settlement_days, value - fee))
        return fee

    def advance(self, session: int) -> float:
        arrived = sum(value for due, value in self.pending if due <= session)
        self.pending = [(due, value) for due, value in self.pending if due > session]
        self.cash += arrived
        return arrived
