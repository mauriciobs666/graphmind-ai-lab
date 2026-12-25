#!/usr/bin/env bash
# shop_spend.sh — what the shop's paid model calls cost so far, and the open warnings
# (FR-19, docs/plans/cyber-storefront.md §3.9).
#
# Usage:
#   ./scripts/shop_spend.sh                          total, unknown calls, open notices
#   ./scripts/shop_spend.sh --dismiss 10             clear the US$10 notice everywhere
#   ./scripts/shop_spend.sh --dismiss unknown:<at>   clear the notice for unknown costs
#
# Needs no server and no venv (standard library only). Without options it also repairs a
# record whose writer was killed while saving. Never creates a record.
#
# Exit 0 = done, or the notice was already dismissed, or nothing was counted yet.
# Exit 1 = the id was never a notice, or the record cannot be used. Exit 2 = bad arguments.
#
# Env vars (optional):
#   FALKORCHAT_SPEND_DB  absolute path (default ~/.local/state/graphmind-ai-lab/spend.sqlite3)

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# -I: ignore PYTHON* variables and keep falkorchat/ itself off the import path.
exec python3 -I "$ROOT/server/falkorchat/spend.py" "$@"
