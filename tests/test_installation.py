from fully_self_capitalism.doctor import collect_status
from fully_self_capitalism.runtime import PROJECT_ROOT, TRADER_STATE_DIR


def test_required_packages_import() -> None:
    packages = {name for name, _ in collect_status()}
    assert "vnpy" in packages
    assert "vnpy_sqlite" in packages


def test_runtime_is_project_local() -> None:
    assert TRADER_STATE_DIR.parent == PROJECT_ROOT

