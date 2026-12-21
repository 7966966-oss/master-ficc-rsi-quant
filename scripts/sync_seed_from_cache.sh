#!/usr/bin/env bash
set -euo pipefail

# Refresh committed historical seed CSVs in data_seed/ from local Wind-enriched data_cache/
# Run this occasionally on your local Mac after Wind updates if you want to refresh the cloud baseline.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PARENT_DIR="$(cd "$ROOT_DIR/.." && pwd)"
CN_BOND_DIR="${CN_BOND_ROOT:-$PARENT_DIR/cn-bond-rsi-quant}"
GLOBAL_FICC_DIR="${GLOBAL_FICC_ROOT:-$PARENT_DIR/global-ficc-rsi-quant}"

copy_if_exists() {
  local src="$1"
  local dst="$2"
  if [[ -f "$src" ]]; then
    mkdir -p "$(dirname "$dst")"
    cp -p "$src" "$dst"
    echo "  synced: $dst"
  fi
}

echo "=== Syncing Master FICC seeds ==="
copy_if_exists "$ROOT_DIR/data_cache/us_treasury_curve.csv" "$ROOT_DIR/data_seed/us_treasury_curve.csv"
copy_if_exists "$ROOT_DIR/data_cache/wind_real_backfill/wind_cn_bond_real_edb.csv" "$ROOT_DIR/data_seed/wind_real_backfill/wind_cn_bond_real_edb.csv"
copy_if_exists "$ROOT_DIR/data_cache/wind_real_backfill/wind_global_real_edb.csv" "$ROOT_DIR/data_seed/wind_real_backfill/wind_global_real_edb.csv"

echo "=== Syncing CN Bond seeds ==="
for fn in yields.csv futures_prices.csv macro.csv cfets_curves_raw.csv extra_macro_raw.csv meta.txt; do
  copy_if_exists "$CN_BOND_DIR/data_cache/cn_bond/$fn" "$CN_BOND_DIR/data_seed/cn_bond/$fn"
done

echo "=== Syncing Global FICC seeds ==="
for fn in prices.csv macro.csv meta.txt; do
  copy_if_exists "$GLOBAL_FICC_DIR/data_cache/global_ficc/$fn" "$GLOBAL_FICC_DIR/data_seed/global_ficc/$fn"
done

echo "=== Seed sync complete ==="
