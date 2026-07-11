#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEFAULT_CONDA_PYTHON="/opt/homebrew/Caskroom/miniconda/base/envs/py312/bin/python"

if [[ -n "${PYTHON:-}" ]]; then
    python="$PYTHON"
elif [[ -x "$DEFAULT_CONDA_PYTHON" ]]; then
    python="$DEFAULT_CONDA_PYTHON"
else
    python="$(command -v python3)"
fi

version="$($python -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
if [[ "$version" != "3.12" && "$version" != "3.13" ]]; then
    echo "Python $version is unsupported for this project; use Python 3.12 or 3.13." >&2
    echo "Example: PYTHON=/path/to/python3.12 ./scripts/setup_macos.sh" >&2
    exit 1
fi

if ! brew list --versions ta-lib >/dev/null 2>&1; then
    HOMEBREW_NO_AUTO_UPDATE=1 HOMEBREW_NO_INSTALL_CLEANUP=1 brew install ta-lib
fi

cd "$ROOT_DIR"
"$python" -m venv --clear .venv
.venv/bin/python -m pip install --upgrade pip wheel
.venv/bin/python -m pip install --constraint requirements.lock --editable '.[dev]'

echo
echo "Research environment ready."
echo "Run: source .venv/bin/activate && python -m fully_self_capitalism.doctor"
