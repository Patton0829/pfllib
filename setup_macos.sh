#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "This setup script is for macOS."
  exit 1
fi

PYTHON_BIN="${PYTHON_BIN:-}"
if [[ -z "$PYTHON_BIN" ]]; then
  for candidate in python3.12 python3.11 python3; do
    if command -v "$candidate" >/dev/null 2>&1 && \
      "$candidate" -c 'import platform, sys; sys.exit(0 if platform.machine() == "arm64" and sys.version_info[:2] in {(3, 11), (3, 12)} else 1)'; then
      PYTHON_BIN="$candidate"
      break
    fi
  done
fi
if [[ -z "$PYTHON_BIN" ]] || ! "$PYTHON_BIN" -c 'import platform, sys; sys.exit(0 if platform.machine() == "arm64" and sys.version_info[:2] in {(3, 11), (3, 12)} else 1)'; then
  echo "Use native arm64 Python 3.11 or 3.12, for example: brew install python@3.12"
  echo "Then run: PYTHON_BIN=python3.12 bash setup_macos.sh"
  exit 1
fi

"$PYTHON_BIN" -m venv "$ROOT/.venv-macos"
"$ROOT/.venv-macos/bin/python" -m pip install --upgrade pip
"$ROOT/.venv-macos/bin/python" -m pip install -r "$ROOT/requirements-macos.txt"
"$ROOT/.venv-macos/bin/python" -c 'import platform, torch; print("Architecture:", platform.machine()); print("PyTorch:", torch.__version__); print("MPS available:", torch.backends.mps.is_available())'
echo "Setup complete. Check paper datasets with: bash run_paper_macos.sh --mode check"
