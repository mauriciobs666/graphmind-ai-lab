#!/usr/bin/env bash
# set_shop_model.sh — choose the model that answers in the shop, for one workspace
# (docs/plans/cyber-storefront.md §3.8). The server uses it from its next turn.
#
# Usage:
#   ./scripts/set_shop_model.sh <provider/model>   e.g. anthropic/claude-haiku-5-5
#   ./scripts/set_shop_model.sh --show             what is chosen, and what answers
#   ./scripts/set_shop_model.sh --clear            remove the choice
#   ./scripts/set_shop_model.sh --check            for start_demo.sh: `model=` and
#                                                  `turn_workers=` lines, or exit 1
#
# The provider must be in the provider file the server reads, and a paid model needs a price:
# in falkorchat/spend.py, or as models.<provider/model>.price in the model overlay.
# The workspace's other model choices are kept.
#
# Exit 0 = done. Exit 1 = refused, nothing changed. Exit 2 = bad arguments.
#
# Env vars (optional):
#   FALKORCHAT_WS_ID            the workspace (default: demo, as in start_demo.sh)
#   FALKORDB_HOST, FALKORDB_PORT (127.0.0.1, 6379)
#   FALKORCHAT_OPENCODE_CONFIG  found as in start_demo.sh (scripts/shlib/opencode_config.sh)
#   FALKORCHAT_MODEL_CONFIG     found as in start_demo.sh (scripts/shlib/model_overlay.sh)

usage() { sed -n '2,/^$/p' "$0" | sed 's/^# \{0,1\}//'; }
case "${1:-}" in -h|--help) usage; exit 0 ;; esac

set -euo pipefail

# shellcheck source=shlib/opencode_config.sh
. "$(dirname "$0")/shlib/opencode_config.sh"
resolve_opencode_config
# shellcheck source=shlib/model_overlay.sh
. "$(dirname "$0")/shlib/model_overlay.sh"
resolve_model_overlay

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
PY="$REPO_DIR/server/.venv/bin/python"

[ -x "$PY" ] || {
  echo "ERROR: venv missing at $REPO_DIR/server/.venv — run: cd server && python3 -m venv .venv && .venv/bin/pip install -e '.[dev]'" >&2
  exit 1
}
check_model_overlay "$PY"

exec "$PY" "$REPO_DIR/scripts/set_shop_model.py" "$@"
