#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-$ROOT/.venv-macos/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Run bash setup_macos.sh first, or set PYTHON_BIN to your Python executable."
  exit 1
fi

export PYTORCH_ENABLE_MPS_FALLBACK="${PYTORCH_ENABLE_MPS_FALLBACK:-1}"
exec "$PYTHON_BIN" "$ROOT/tools/run_paper_experiments.py" "$@"
