"""Small installation check for the research dependencies."""

import importlib
import platform
import sys

from .runtime import TRADER_STATE_DIR, prepare_runtime

PACKAGES = (
    "backtrader",
    "duckdb",
    "jupyterlab",
    "polars",
    "pyarrow",
    "sklearn",
    "vnpy",
    "vnpy_ctastrategy",
    "vnpy_sqlite",
    "talib",
)


def collect_status() -> list[tuple[str, str]]:
    prepare_runtime()
    result: list[tuple[str, str]] = []
    for package in PACKAGES:
        module = importlib.import_module(package)
        version = getattr(module, "__version__", "installed")
        result.append((package, str(version)))
    return result


def main() -> None:
    print(f"Python: {sys.version.split()[0]} ({platform.machine()})")
    print(f"Runtime data: {TRADER_STATE_DIR}")
    for package, version in collect_status():
        print(f"[ok] {package} {version}")


if __name__ == "__main__":
    main()
