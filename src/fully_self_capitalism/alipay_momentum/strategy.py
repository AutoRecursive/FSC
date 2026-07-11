"""Pre-registered momentum candidate space and target construction records."""

from dataclasses import dataclass
from itertools import product


@dataclass(frozen=True)
class MomentumCandidate:
    lookback: int
    top_k: int
    frequency: str
    trend_window: int
    buffer: int
    stock_budget: float
    risk_reduction: bool


def candidate_grid() -> tuple[MomentumCandidate, ...]:
    """Return only candidates declared before locked-test evaluation."""
    combinations = product(
        (20, 40, 60, 120),
        (1, 2, 3, 4),
        ("monthly", "bimonthly"),
        (0, 120, 200),
        (0, 2, 5),
        (0.3, 0.4, 0.5, 0.6),
        (False, True),
    )
    return tuple(MomentumCandidate(*values) for values in combinations)
