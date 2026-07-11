import pytest

from fully_self_capitalism.sector_rotation.catalog import DEFAULT_CATALOG, validate_catalog
from fully_self_capitalism.sector_rotation.models import ETFSpec, RotationSettings


def test_catalog_has_at_least_eight_distinct_sectors_and_unique_symbols():
    validate_catalog(DEFAULT_CATALOG)
    assert len({item.sector for item in DEFAULT_CATALOG}) >= 8
    assert len({item.symbol for item in DEFAULT_CATALOG}) == len(DEFAULT_CATALOG)


def test_settings_fix_three_parallel_horizons():
    settings = RotationSettings()
    assert settings.horizons == (5, 10, 20)
    assert settings.minimum_history == 120
    assert settings.minimum_average_amount == 20_000_000
    assert settings.top_k == 3


def test_catalog_rejects_duplicate_symbols():
    duplicate = ETFSpec("512000", "sh", "证券", "证券ETF")
    with pytest.raises(ValueError, match="duplicate ETF symbol"):
        validate_catalog((duplicate, duplicate))


def test_settings_reject_invalid_statistical_thresholds():
    with pytest.raises(ValueError, match="fdr_alpha"):
        RotationSettings(fdr_alpha=1.0)
