from fully_self_capitalism.alipay_momentum.catalog import RETAIL_ETF_CATALOG
from fully_self_capitalism.alipay_momentum.universe import build_direction_universe


def test_catalog_is_materially_broader_than_first_sector_study():
    assert len(RETAIL_ETF_CATALOG) >= 40
    universe = build_direction_universe(RETAIL_ETF_CATALOG)
    assert universe.direction.nunique() >= 35


def test_catalog_covers_alipay_mappable_asset_groups():
    universe = build_direction_universe(RETAIL_ETF_CATALOG)
    assert {"a_share", "bond", "money", "gold_commodity", "cross_border"} <= set(
        universe.asset_group
    )


def test_catalog_has_duplicate_index_products_for_direction_aggregation():
    universe = build_direction_universe(RETAIL_ETF_CATALOG)
    counts = universe.groupby("direction").symbol.nunique()
    assert counts.max() >= 2
