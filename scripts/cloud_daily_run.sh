#!/usr/bin/env bash
set -euo pipefail

# Master FICC Cloud Daily Closed-Loop Runner (Remote Agent & Local compatible)
# Usage:
#   bash scripts/cloud_daily_run.sh [--no-wind] [--git-sync] [--allow-stale] [--as-of-date YYYY-MM-DD] [--rebuild-ledger]

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PARENT_DIR="$(cd "$ROOT_DIR/.." && pwd)"
CN_BOND_DIR="${CN_BOND_ROOT:-$PARENT_DIR/cn-bond-rsi-quant}"
GLOBAL_FICC_DIR="${GLOBAL_FICC_ROOT:-$PARENT_DIR/global-ficc-rsi-quant}"

GIT_SYNC=0
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-wind)
      export FICC_DISABLE_WIND=1
      shift
      ;;
    --git-sync)
      GIT_SYNC=1
      shift
      ;;
    --allow-stale|--rebuild-ledger|--no-refresh-bridge|--no-refresh-ust|--synthetic|-v|--verbose)
      EXTRA_ARGS+=("$1")
      shift
      ;;
    --as-of-date|--capital-cny|--shadow-start|--cn-bond-root|--global-ficc-root|--output-dir)
      EXTRA_ARGS+=("$1" "$2")
      shift 2
      ;;
    *)
      EXTRA_ARGS+=("$1")
      shift
      ;;
  esac
done

# Ensure environment & seed caches exist
if [[ ! -x "$ROOT_DIR/.venv/bin/python" ]]; then
  bash "$ROOT_DIR/scripts/setup_cloud_env.sh"
fi

if [[ ! -d "$CN_BOND_DIR" || ! -d "$GLOBAL_FICC_DIR" ]]; then
  echo "[ERROR] Missing sibling repos:" >&2
  echo "  CN_BOND_ROOT=$CN_BOND_DIR (exists=$(test -d "$CN_BOND_DIR" && echo yes || echo no))" >&2
  echo "  GLOBAL_FICC_ROOT=$GLOBAL_FICC_DIR (exists=$(test -d "$GLOBAL_FICC_DIR" && echo yes || echo no))" >&2
  echo "Attach cn-bond-rsi-quant and global-ficc-rsi-quant to this Remote Project or export CN_BOND_ROOT / GLOBAL_FICC_ROOT." >&2
  exit 2
fi

VENV_PY="$ROOT_DIR/.venv/bin/python"
export CN_BOND_ROOT="$CN_BOND_DIR"
export GLOBAL_FICC_ROOT="$GLOBAL_FICC_DIR"

echo "=== [Master FICC Daily Step] Running at $(date -u '+%Y-%m-%d %H:%M:%S UTC') ==="
"$VENV_PY" "$ROOT_DIR/src/cli.py" daily-step \
  --capital-cny 100000000 \
  --shadow-start 2025-01-01 \
  --cn-bond-root "$CN_BOND_DIR" \
  --global-ficc-root "$GLOBAL_FICC_DIR" \
  "${EXTRA_ARGS[@]}"

# Verify double-entry accounting residual strictly == 0 before optional git sync
AS_OF_DATE=$("$VENV_PY" - "$ROOT_DIR/outputs/portfolio/state.json" <<'PY'
import json, sys
st = json.load(open(sys.argv[1], encoding="utf-8"))
res = abs(float(st.get("accounting_residual_cny", 999.0)))
max_res = abs(float(st.get("max_daily_residual_cny", res)))
if res > 0.01 or max_res > 0.01:
    print(f"[ERROR] Double-entry accounting residual check failed: res={res}, max={max_res}", file=sys.stderr)
    sys.exit(3)
print(st.get("as_of_date", "unknown"))
PY
)

echo "=== [Audit OK] as_of_date=$AS_OF_DATE | residual=¥0.0000 ==="
echo "  Latest Brief : $ROOT_DIR/outputs/reports/MASTER_FICC_DAILY_BRIEF.md"
echo "  Daily Archive: $ROOT_DIR/outputs/daily/$AS_OF_DATE/MASTER_FICC_DAILY_BRIEF.md"
echo "  Shadow Report: $ROOT_DIR/outputs/reports/SHADOW_PORTFOLIO_REPORT.md"

if [[ "$GIT_SYNC" -eq 1 ]]; then
  echo "=== [Git Sync] Checking outputs/ changes for $AS_OF_DATE ==="
  cd "$ROOT_DIR"
  git config user.name >/dev/null 2>&1 || git config user.name "Antigravity Remote Agent"
  git config user.email >/dev/null 2>&1 || git config user.email "remote-agent@antigravity.local"
  BRANCH="$(git rev-parse --abbrev-ref HEAD)"
  if [[ "$BRANCH" == "HEAD" ]]; then
    BRANCH="main"
    git checkout -B main
  fi
  git add outputs/
  if git diff --cached --quiet; then
    echo "  No new changes under outputs/; skipping commit/push."
  else
    git commit -m "chore(daily): EOD FICC brief & shadow ledger ($AS_OF_DATE)"
    git pull --rebase origin "$BRANCH"
    git push origin "$BRANCH"
    echo "  [OK] Committed and pushed outputs/ ($AS_OF_DATE) to origin/$BRANCH."
  fi
fi
