"""Configuration models for the long-only A-share strategy."""

from dataclasses import dataclass


@dataclass(frozen=True)
class CostModel:
    commission_rate: float = 0.00025
    minimum_commission: float = 5.0
    sell_stamp_tax: float = 0.0005
    transfer_fee: float = 0.00001
    slippage_bps: float = 5.0

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if value < 0:
                raise ValueError(f"{name} must be non-negative")


@dataclass(frozen=True)
class StrategySettings:
    lookback_days: int = 120
    skip_days: int = 5
    volatility_days: int = 60
    liquidity_days: int = 20
    market_ma_days: int = 200
    breadth_window: int = 120
    risk_volatility_window: int = 20
    risk_percentile_window: int = 252
    risk_volatility_quantile: float = 0.8
    minimum_listing_days: int = 250
    holdings: int = 8
    buy_rank: int = 8
    hold_rank: int = 20
    minimum_holding_days: int = 20
    max_stock_weight: float = 0.15
    max_industry_weight: float = 0.35
    lot_size: int = 100
    industry_tilt: float = 0.05
    defensive_exposure: float = 0.5

    def __post_init__(self) -> None:
        positive_integers = (
            "lookback_days",
            "volatility_days",
            "liquidity_days",
            "market_ma_days",
            "breadth_window",
            "risk_volatility_window",
            "risk_percentile_window",
            "minimum_listing_days",
            "holdings",
            "buy_rank",
            "hold_rank",
            "minimum_holding_days",
            "lot_size",
        )
        for name in positive_integers:
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.skip_days < 0 or self.skip_days >= self.lookback_days:
            raise ValueError("skip_days must be between zero and lookback_days")
        for name in ("max_stock_weight", "max_industry_weight", "defensive_exposure"):
            value = getattr(self, name)
            if not 0 < value <= 1:
                raise ValueError(f"{name} must be in (0, 1]")
        if self.industry_tilt < 0:
            raise ValueError("industry_tilt must be non-negative")
        if self.buy_rank > self.hold_rank:
            raise ValueError("buy_rank must not exceed hold_rank")
        if not 0 < self.risk_volatility_quantile < 1:
            raise ValueError("risk_volatility_quantile must be in (0, 1)")
