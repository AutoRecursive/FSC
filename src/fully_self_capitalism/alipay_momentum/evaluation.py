"""Material-improvement and optimization-stop decisions."""

from dataclasses import dataclass


@dataclass(frozen=True)
class OptimizationResult:
    median_excess_delta: float
    calmar_delta: float
    drawdown_improvement: float
    turnover_increase: float
    annual_return_delta: float

    @property
    def material(self) -> bool:
        excess_gain = self.median_excess_delta >= 0.02 and self.drawdown_improvement >= -0.02
        calmar_gain = self.calmar_delta >= 0.10 and self.turnover_increase <= 0.20
        drawdown_gain = (
            self.drawdown_improvement >= 0.03 and self.annual_return_delta >= -0.02
        )
        return excess_gain or calmar_gain or drawdown_gain


@dataclass(frozen=True)
class StopDecision:
    stop: bool
    reason: str
    material_rounds: tuple[bool, ...]


def optimization_stop_decision(results: tuple[OptimizationResult, ...]) -> StopDecision:
    """Request review after two consecutive rounds without stable material gain."""
    material = tuple(result.material for result in results)
    stop = len(material) >= 2 and not any(material[-2:])
    reason = "two_rounds_without_material_improvement" if stop else "continue_optimization"
    return StopDecision(stop=stop, reason=reason, material_rounds=material)
