"""Immutable configuration and result records for sector-rotation studies."""

from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True)
class ETFSpec:
    symbol: str
    exchange: str
    sector: str
    name: str

    def __post_init__(self) -> None:
        if not (self.symbol.isdigit() and len(self.symbol) == 6):
            raise ValueError("symbol must contain six digits")
        if self.exchange not in {"sh", "sz"}:
            raise ValueError("exchange must be sh or sz")
        if not self.sector.strip() or not self.name.strip():
            raise ValueError("sector and name must not be empty")


@dataclass(frozen=True)
class TimeSplit:
    train_end: date
    validation_end: date
    test_end: date

    def __post_init__(self) -> None:
        if not self.train_end < self.validation_end < self.test_end:
            raise ValueError("time split boundaries must be increasing")


@dataclass(frozen=True)
class Relationship:
    source: str
    target: str
    horizon: int
    coefficient: float
    q_value: float
    effect_bps: float
    rolling_consistency: float


@dataclass(frozen=True)
class RotationSettings:
    horizons: tuple[int, ...] = (5, 10, 20)
    minimum_history: int = 120
    liquidity_window: int = 20
    minimum_average_amount: float = 20_000_000
    minimum_sectors: int = 8
    top_k: int = 3
    bootstrap_block: int = 20
    bootstrap_resamples: int = 2_000
    random_seed: int = 20_260_711
    fdr_alpha: float = 0.10
    minimum_effect_bps: float = 10.0
    minimum_rolling_consistency: float = 0.60

    def __post_init__(self) -> None:
        if not self.horizons or any(value <= 0 for value in self.horizons):
            raise ValueError("horizons must be positive")
        integer_values = (
            self.minimum_history,
            self.liquidity_window,
            self.minimum_sectors,
            self.top_k,
            self.bootstrap_block,
            self.bootstrap_resamples,
        )
        if any(value <= 0 for value in integer_values):
            raise ValueError("windows and counts must be positive")
        if self.minimum_average_amount <= 0 or self.minimum_effect_bps <= 0:
            raise ValueError("amount and effect thresholds must be positive")
        if not 0 < self.fdr_alpha < 1:
            raise ValueError("fdr_alpha must be between zero and one")
        if not 0 < self.minimum_rolling_consistency <= 1:
            raise ValueError("minimum_rolling_consistency must be in (0, 1]")
