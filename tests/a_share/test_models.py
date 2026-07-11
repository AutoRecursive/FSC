from dataclasses import FrozenInstanceError

import pytest

from fully_self_capitalism.a_share.models import CostModel, StrategySettings


def test_settings_reject_invalid_limits() -> None:
    with pytest.raises(ValueError, match="max_stock_weight"):
        StrategySettings(max_stock_weight=0)


def test_cost_model_is_immutable() -> None:
    costs = CostModel()
    with pytest.raises(FrozenInstanceError):
        costs.commission_rate = 0.0
