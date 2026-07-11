"""Immutable records for retail-accessible momentum research."""

from dataclasses import dataclass

ASSET_GROUPS = {"a_share", "bond", "money", "gold_commodity", "cross_border"}


@dataclass(frozen=True)
class ProductSpec:
    symbol: str
    exchange: str
    name: str
    index_name: str
    asset_group: str

    def __post_init__(self) -> None:
        if not (self.symbol.isdigit() and len(self.symbol) == 6):
            raise ValueError("symbol must contain six digits")
        if self.exchange not in {"sh", "sz"}:
            raise ValueError("exchange must be sh or sz")
        if not self.name.strip() or not self.index_name.strip():
            raise ValueError("name and index_name must not be empty")
        if self.asset_group not in ASSET_GROUPS:
            raise ValueError(f"unknown asset_group: {self.asset_group}")
