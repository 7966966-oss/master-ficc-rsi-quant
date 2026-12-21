#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PARENT_DIR="$(cd "$ROOT_DIR/.." && pwd)"
CN_BOND_DIR="${CN_BOND_ROOT:-$PARENT_DIR/cn-bond-rsi-quant}"
GLOBAL_FICC_DIR="${GLOBAL_FICC_ROOT:-$PARENT_DIR/global-ficc-rsi-quant}"

PYTHON_BIN="${PYTHON_BIN:-$(command -v python3 || true)}"
if [[ -z "$PYTHON_BIN" ]]; then
  echo "[ERROR] python3 not found in PATH." >&2
  exit 1
fi

echo "=== [FICC Cloud Setup] Master repo: $ROOT_DIR ==="
echo "Python: $($PYTHON_BIN --version)"

if [[ ! -x "$ROOT_DIR/.venv/bin/python" ]]; then
  echo "[1/3] Creating virtual environment at $ROOT_DIR/.venv ..."
  "$PYTHON_BIN" -m venv "$ROOT_DIR/.venv"
else
  echo "[1/3] Reusing existing virtual environment at $ROOT_DIR/.venv"
fi

VENV_PY="$ROOT_DIR/.venv/bin/python"
if ! "$VENV_PY" -c "import numpy, pandas, scipy, requests, akshare, yfinance, pytest" >/dev/null 2>&1; then
  echo "[2/3] Installing cloud dependencies from requirements-cloud.txt ..."
  "$VENV_PY" -m pip install --upgrade pip -q
  "$VENV_PY" -m pip install -r "$ROOT_DIR/requirements-cloud.txt"
else
  echo "[2/3] Core Python packages already installed in .venv"
fi

seed_copy_missing() {
  local src_dir="$1"
  local dst_dir="$2"
  if [[ -d "$src_dir" ]]; then
    mkdir -p "$dst_dir"
    while IFS= read -r -d '' f; do
      local rel="${f#$src_dir/}"
      local target="$dst_dir/$rel"
      if [[ ! -f "$target" ]]; then
        mkdir -p "$(dirname "$target")"
        cp -p "$f" "$target"
        echo "  seeded: $target"
      fi
    done < <(find "$src_dir" -type f -print0)
  fi
}

echo "[3/3] Bootstrapping historical seed caches (non-destructive) ..."
seed_copy_missing "$ROOT_DIR/data_seed" "$ROOT_DIR/data_cache"

for pair in "cn-bond-rsi-quant:$CN_BOND_DIR" "global-ficc-rsi-quant:$GLOBAL_FICC_DIR"; do
  name="${pair%%:*}"
  dir="${pair#*:}"
  if [[ -d "$dir" ]]; then
    echo "  [OK] Sibling repo detected: $dir"
    seed_copy_missing "$dir/data_seed" "$dir/data_cache"
  else
    echo "  [WARN] Sibling repo not mounted at $dir (attach $name to this Remote Project or set CN_BOND_ROOT / GLOBAL_FICC_ROOT)."
  fi
done

"$VENV_PY" -c "import numpy, pandas, scipy, requests, akshare, yfinance; print('Imports OK:', numpy.__version__, pandas.__version__, akshare.__version__, yfinance.__version__)"
echo "=== [FICC Cloud Setup] Complete ==="
