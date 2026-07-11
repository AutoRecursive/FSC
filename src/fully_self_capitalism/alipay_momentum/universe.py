"""Retail-access filters and ETF-to-direction grouping."""

import re
from collections.abc import Iterable

import pandas as pd

from .models import ProductSpec

FORBIDDEN_TOKENS = ("杠杆", "反向", "做空", "两倍", "2倍", "期货增强", "融资融券")


def _direction_key(index_name: str) -> str:
    key = re.sub(r"[\s\-_/]+", "", index_name).lower()
    for suffix in ("指数", "全收益"):
        key = key.replace(suffix, "")
    aliases = {
        "csi300": "沪深300",
        "hs300": "沪深300",
        "沪深三百": "沪深300",
        "中证全指半导体": "半导体芯片",
        "国证芯片": "半导体芯片",
    }
    return aliases.get(key, key)


def _mapping_class(spec: ProductSpec) -> str:
    if spec.asset_group == "bond":
        return "债券指数/纯债基金"
    if spec.asset_group == "money":
        return "货币基金/余额宝"
    if spec.asset_group == "gold_commodity":
        return "黄金/商品ETF联接"
    if spec.asset_group == "cross_border":
        return "跨境指数/ETF联接"
    return f"{_direction_key(spec.index_name)}指数/ETF联接"


def build_direction_universe(products: Iterable[ProductSpec]) -> pd.DataFrame:
    """Filter restricted products and assign stable, non-duplicating directions."""
    rows = []
    for spec in products:
        text = f"{spec.name}{spec.index_name}".lower()
        if any(token.lower() in text for token in FORBIDDEN_TOKENS):
            continue
        key = _direction_key(spec.index_name)
        rows.append(
            {
                "symbol": spec.symbol,
                "exchange": spec.exchange,
                "name": spec.name,
                "index_name": spec.index_name,
                "asset_group": spec.asset_group,
                "direction": f"{spec.asset_group}:{key}",
                "mapping_class": _mapping_class(spec),
            }
        )
    result = pd.DataFrame(rows)
    if result.empty:
        raise ValueError("no retail-accessible products remain")
    if result["symbol"].duplicated().any():
        raise ValueError("duplicate product symbol")
    return result.sort_values(["asset_group", "direction", "symbol"]).reset_index(drop=True)
