# shellcheck shell=bash
# drain_file.sh — the file that asks an everyday falkor-chat server to stop accepting work
# (GAL-F0080, falkorchat/inflight.py). Sourced by start_server.sh and start_agent_team.sh, never
# run on its own; start_demo.sh does not use it, because a storefront's turns are not counted.
#
# `dev-env stop` creates the file and waits until /health shows nothing unfinished; `dev-env
# start` removes a leftover one. This path and theirs must be the same. Nothing here creates
# it: both servers would refuse work. Nothing here removes it either: a stop may be running, and
# the server would take work that the stop then loses.
#
# FALKORCHAT_DRAIN_FILE as given, else the default below. Without a HOME it stays unset and the
# server starts without a drain.

resolve_drain_file() {
  if [ -z "${FALKORCHAT_DRAIN_FILE:-}" ] && [ -n "${HOME:-}" ]; then
    FALKORCHAT_DRAIN_FILE="$HOME/.local/state/graphmind-ai-lab/drain"
  fi
  if [ -n "${FALKORCHAT_DRAIN_FILE:-}" ]; then
    export FALKORCHAT_DRAIN_FILE
  fi
}

# Called last, just before the server starts, so that it is not lost among the other steps.
warn_drain_file() {
  if [ -n "${FALKORCHAT_DRAIN_FILE:-}" ] && [ -e "$FALKORCHAT_DRAIN_FILE" ]; then
    echo "WARNING: the drain file $FALKORCHAT_DRAIN_FILE exists." >&2
    echo "         While it does, the server refuses every request that is not a read, MCP calls" >&2
    echo "         included. If no \`dev-env stop\` is running, the file is a leftover, which" >&2
    echo "         \`dev-env start\` clears; during a stop it waits, and then starts everything" >&2
    echo "         again." >&2
  fi
}
