import pandas as pd

from fully_self_capitalism.a_share.models import StrategySettings
from fully_self_capitalism.a_share.portfolio import select_buffered_targets, select_targets


def _candidates() -> pd.DataFrame:
    industries = ["汽车"] * 4 + ["银行"] * 4 + ["电子"] * 4
    return pd.DataFrame(
        [
            {
                "code": f"sz.{index:06d}",
                "industry": industry,
                "score": 1 - index / 20,
                "tradable": True,
            }
            for index, industry in enumerate(industries)
        ]
    )


def test_targets_respect_stock_and_industry_caps() -> None:
    targets = select_targets(_candidates(), StrategySettings(), market_strong=True)

    assert targets["weight"].max() <= 0.15
    assert targets.groupby("industry")["weight"].sum().max() <= 0.35 + 1e-12
    assert len(targets) <= 8


def test_weak_market_reduces_total_exposure() -> None:
    targets = select_targets(_candidates(), StrategySettings(), market_strong=False)

    assert targets["weight"].sum() <= 0.5 + 1e-12


def test_industry_preference_requires_strong_industry() -> None:
    candidates = pd.DataFrame(
        [
            {
                "code": "sz.000001",
                "industry": "汽车",
                "score": 0.7,
                "tradable": True,
                "industry_strength_rank": 0.8,
            },
            {
                "code": "sz.000002",
                "industry": "汽车",
                "score": 0.7,
                "tradable": True,
                "industry_strength_rank": 0.4,
            },
        ]
    )

    targets = select_targets(candidates, StrategySettings(), market_strong=True)
    scores = targets.set_index("code")["final_score"]

    assert scores["sz.000001"] > scores["sz.000002"]
    assert scores["sz.000002"] == 0.7


def test_buffer_keeps_ranked_and_young_holdings_but_drops_old_laggard() -> None:
    candidates = pd.DataFrame(
        [
            {
                "code": f"sz.{index:06d}",
                "industry": f"行业{index}",
                "score": 1 - index / 100,
                "tradable": True,
                "industry_strength_rank": 0.8,
            }
            for index in range(25)
        ]
    )
    current = {"sz.000011", "sz.000020", "sz.000021"}
    holding_days = {"sz.000011": 30, "sz.000020": 30, "sz.000021": 10}

    targets = select_buffered_targets(
        candidates,
        StrategySettings(),
        risk_exposure=1.0,
        current_holdings=current,
        holding_days=holding_days,
    )
    selected = set(targets["code"])

    assert "sz.000011" in selected
    assert "sz.000020" not in selected
    assert "sz.000021" in selected
    assert len(targets) == 8


def test_zero_risk_exposure_clears_all_targets() -> None:
    targets = select_buffered_targets(
        _candidates(),
        StrategySettings(),
        risk_exposure=0.0,
        current_holdings={"sz.000000"},
        holding_days={"sz.000000": 1},
    )

    assert targets.empty
