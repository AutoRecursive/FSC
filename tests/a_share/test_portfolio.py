import pandas as pd

from fully_self_capitalism.a_share.models import StrategySettings
from fully_self_capitalism.a_share.portfolio import select_targets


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
