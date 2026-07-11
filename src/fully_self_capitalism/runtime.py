"""Project-local runtime paths for vn.py."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRADER_STATE_DIR = PROJECT_ROOT / ".vntrader"


def prepare_runtime() -> Path:
    """Keep vn.py state inside this project instead of the user's home directory."""
    TRADER_STATE_DIR.mkdir(exist_ok=True)
    return PROJECT_ROOT

