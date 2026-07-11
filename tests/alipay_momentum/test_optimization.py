from fully_self_capitalism.alipay_momentum.evaluation import (
    OptimizationResult,
    optimization_stop_decision,
)
from fully_self_capitalism.alipay_momentum.strategy import candidate_grid


def test_candidate_grid_stays_inside_preregistered_space():
    grid = candidate_grid()
    assert set(candidate.lookback for candidate in grid) == {20, 40, 60, 120}
    assert set(candidate.top_k for candidate in grid) == {1, 2, 3, 4}
    assert set(candidate.frequency for candidate in grid) == {"monthly", "bimonthly"}
    assert set(candidate.trend_window for candidate in grid) == {0, 120, 200}
    assert set(candidate.buffer for candidate in grid) == {0, 2, 5}
    assert set(candidate.stock_budget for candidate in grid) == {0.3, 0.4, 0.5, 0.6}


def test_two_rounds_without_material_improvement_request_review():
    ledger = (
        OptimizationResult(0.01, 0.01, -0.01, 0.10, 0.01),
        OptimizationResult(0.00, 0.05, -0.01, 0.10, 0.01),
    )
    decision = optimization_stop_decision(ledger)
    assert decision.stop
    assert decision.reason == "two_rounds_without_material_improvement"


def test_material_calmar_or_drawdown_improvement_resets_stop_counter():
    weak = OptimizationResult(0.01, 0.01, -0.01, 0.10, 0.01)
    material = OptimizationResult(0.00, 0.11, 0.00, 0.10, 0.01)
    decision = optimization_stop_decision((weak, material))
    assert not decision.stop
    assert decision.material_rounds == (False, True)
