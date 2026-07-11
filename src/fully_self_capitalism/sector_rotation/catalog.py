"""Broad, tradeable A-share ETF theme catalog."""

from collections.abc import Sequence

from .models import ETFSpec

DEFAULT_CATALOG = (
    ETFSpec("512000", "sh", "证券", "证券ETF"),
    ETFSpec("512800", "sh", "银行", "银行ETF"),
    ETFSpec("512200", "sh", "房地产", "房地产ETF"),
    ETFSpec("159928", "sz", "消费", "消费ETF"),
    ETFSpec("512690", "sh", "酒", "酒ETF"),
    ETFSpec("512010", "sh", "医药", "医药ETF"),
    ETFSpec("512170", "sh", "医疗", "医疗ETF"),
    ETFSpec("512480", "sh", "半导体", "半导体ETF"),
    ETFSpec("159995", "sz", "芯片", "芯片ETF"),
    ETFSpec("515880", "sh", "通信", "通信ETF"),
    ETFSpec("512720", "sh", "计算机", "计算机ETF"),
    ETFSpec("512980", "sh", "传媒", "传媒ETF"),
    ETFSpec("512660", "sh", "军工", "军工ETF"),
    ETFSpec("515030", "sh", "新能源车", "新能源车ETF"),
    ETFSpec("515790", "sh", "光伏", "光伏ETF"),
    ETFSpec("159755", "sz", "电池", "电池ETF"),
    ETFSpec("159825", "sz", "农业", "农业ETF"),
    ETFSpec("515220", "sh", "煤炭", "煤炭ETF"),
    ETFSpec("515210", "sh", "钢铁", "钢铁ETF"),
    ETFSpec("512400", "sh", "有色金属", "有色金属ETF"),
    ETFSpec("516020", "sh", "化工", "化工ETF"),
    ETFSpec("159996", "sz", "家电", "家电ETF"),
    ETFSpec("159745", "sz", "建材", "建材ETF"),
    ETFSpec("512580", "sh", "环保", "环保ETF"),
)


def validate_catalog(catalog: Sequence[ETFSpec]) -> None:
    """Reject ambiguous catalogs before any network or statistical work."""
    if not catalog:
        raise ValueError("ETF catalog must not be empty")
    symbols = [item.symbol for item in catalog]
    if len(symbols) != len(set(symbols)):
        raise ValueError("duplicate ETF symbol")
    if any(not item.sector.strip() for item in catalog):
        raise ValueError("ETF sector must not be empty")


validate_catalog(DEFAULT_CATALOG)
