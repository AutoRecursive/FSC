from fully_self_capitalism.alipay_momentum.models import ProductSpec
from fully_self_capitalism.alipay_momentum.universe import build_direction_universe


def _product(symbol: str, name: str, index_name: str, asset_group: str = "a_share"):
    return ProductSpec(symbol, "sh", name, index_name, asset_group)


def test_retail_filter_excludes_leverage_inverse_and_derivative_only_products():
    products = (
        _product("510300", "沪深300ETF", "沪深300"),
        _product("510500", "中证500ETF", "中证500"),
        _product("512000", "证券ETF", "中证全指证券公司"),
        _product("518880", "黄金ETF", "黄金现货", "gold_commodity"),
        _product("511010", "国债ETF", "上证5年期国债", "bond"),
        _product("123001", "沪深300两倍杠杆", "沪深300"),
        _product("123002", "中证500反向", "中证500"),
        _product("123003", "原油期货增强", "原油期货", "gold_commodity"),
    )
    result = build_direction_universe(products)
    assert set(result.symbol) == {"510300", "510500", "512000", "518880", "511010"}


def test_same_index_etfs_form_one_direction_and_cannot_repeat_in_top_k():
    products = (
        _product("510300", "华泰柏瑞沪深300ETF", "沪深300指数"),
        ProductSpec("159919", "sz", "嘉实沪深300ETF", "沪深 300", "a_share"),
    )
    result = build_direction_universe(products)
    assert result.direction.nunique() == 1
    assert set(result.symbol) == {"510300", "159919"}


def test_asset_groups_remain_separate():
    result = build_direction_universe(
        (
            _product("510300", "沪深300ETF", "沪深300"),
            _product("511010", "国债ETF", "上证5年期国债", "bond"),
        )
    )
    assert set(result.asset_group) == {"a_share", "bond"}


def test_highly_overlapping_chip_indices_share_one_direction():
    result = build_direction_universe(
        (
            _product("512480", "半导体ETF", "中证全指半导体"),
            ProductSpec("159995", "sz", "芯片ETF", "国证芯片", "a_share"),
        )
    )
    assert result.direction.nunique() == 1
