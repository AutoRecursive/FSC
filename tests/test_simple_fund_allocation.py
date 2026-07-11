import numpy as np
import pandas as pd

from fully_self_capitalism.research.simple_fund_allocation import (
    dynamic_target,
    fixed_target,
)


def test_fixed_target_is_simple_30_45_15_10() -> None:
    assert fixed_target().to_dict() == {
        "stock": 0.30,
        "bond": 0.45,
        "gold": 0.15,
        "money": 0.10,
    }


def test_dynamic_target_respects_caps_and_moves_ineligible_weight_to_money() -> None:
    rng = np.random.default_rng(2)
    returns = pd.DataFrame(
        {
            "stock": rng.normal(0, 0.02, 80),
            "bond": rng.normal(0, 0.004, 80),
            "gold": rng.normal(0, 0.01, 80),
            "money": rng.normal(0, 0.0001, 80),
        }
    )

    target = dynamic_target(
        returns, pd.Series({"stock": False, "bond": True, "gold": True, "money": True})
    )

    assert target["stock"] == 0
    assert target["bond"] <= 0.7
    assert target["gold"] <= 0.2
    assert target.sum() == 1
    assert target["money"] > 0
