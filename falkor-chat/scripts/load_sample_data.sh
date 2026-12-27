#!/usr/bin/env bash
# load_sample_data.sh — load the sample data into one workspace: the demo channel
# `demo-general` with its thread `demo-welcome`, and the example workflow `access-request@v1`.
#
# By hand only: no start script loads it (GAL-F0080, FR-5). It runs seed_demo.sh and
# seed_workflows.sh in full, so it also creates the user, the agent and `triage@v1` when they
# are missing. Idempotent; a channel someone removed comes back only when this is run again.
#
# Start the server on that workspace once before (start_server.sh creates its schema and the
# server venv this needs).
#
# Env vars: those of the two scripts it runs, passed through.

usage() {
  cat <<USAGE
Usage: load_sample_data.sh [<workspaceId>]     (default: \$FALKORCHAT_WS_ID or "acme")

Loads the demo channel, its thread and the example workflow into ws:<workspaceId>.
USAGE
}

set -euo pipefail

case "${1:-}" in
  -h|--help) usage; exit 0 ;;
  -*) echo "load_sample_data.sh: unknown option '$1'" >&2; usage >&2; exit 2 ;;
esac
if [ $# -gt 1 ]; then
  echo "load_sample_data.sh: one workspace at a time" >&2; usage >&2; exit 2
fi
WS_ID="${1:-${FALKORCHAT_WS_ID:-acme}}"

SCRIPTS_DIR="$(cd "$(dirname "$0")" && pwd)"
"$SCRIPTS_DIR/seed_demo.sh" "$WS_ID"
"$SCRIPTS_DIR/seed_workflows.sh" "$WS_ID"
