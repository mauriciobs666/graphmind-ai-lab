# shellcheck shell=bash
# drain_file.sh — the file that asks an everyday falkor-chat server to stop accepting work
# (GAL-F0080, falkorchat/inflight.py). Sourced by start_server.sh and start_agent_team.sh, never
# run on its own; start_demo.sh does not use it, because a storefront's turns are not counted.
#
# `dev-env stop` creates the file and waits until /health shows nothing unfinished; `dev-env
# start` removes a leftover one. This path and theirs must be the same. Nothing here creates
# it: both servers would refuse work.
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
