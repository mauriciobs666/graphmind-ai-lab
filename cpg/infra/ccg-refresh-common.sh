# ccg-refresh-common.sh — sourced by ccg-refresh-cron.sh and ccg-refresh-ci.sh (never run directly).
# Guards shared by both refresh-trigger entry points (docs/plans/connected-code-graph-p3.md §3.2, B5).
#
#   ccg_refresh_guard   refuse a store other than the configured ccg store (127.0.0.1:6390; 6379 never)
#   ccg_refresh_run     run the refresh command, keep its exit code; a refresh already running (the lock lives in
#                       ccg.refresh, shared with the CLI and the MCP tool) is exit 75, skipped
#
# Environment (no secrets here: the CLI reads its credential from the key files, never from argv/env):
#   CCG_FALKORDB_HOST / CCG_FALKORDB_PORT   must be unset or 127.0.0.1|localhost / 6390
#   CCG_SYSTEM                              passed through to the CLI
#   CCG_REFRESH_CMD     command words run before the refresh args (default: <cpg>/.venv/bin/python -m
#                       clients.cli.main). A test seam: tests point it at a stub.

CCG_STORE_PORT=6390
CPG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

ccg_refresh_guard() {
  local host="${CCG_FALKORDB_HOST:-127.0.0.1}" port="${CCG_FALKORDB_PORT:-$CCG_STORE_PORT}"
  if [ "$port" = 6379 ]; then
    echo "refused: port 6379 is the shared falkordb-dev, never a ccg target" >&2; return 64
  fi
  if [ "$port" != "$CCG_STORE_PORT" ]; then
    echo "refused: port $port is not the configured ccg store (127.0.0.1:$CCG_STORE_PORT)" >&2; return 64
  fi
  case "$host" in 127.0.0.1|localhost) ;; *)
    echo "refused: host $host is not the configured ccg store (127.0.0.1:$CCG_STORE_PORT)" >&2; return 64 ;;
  esac
}

# ccg_refresh_run <refresh args...>; exit codes: the command's own; 75 another refresh holds the lock (skipped); 64 refused.
# The single-flight lock is taken inside `ccg.refresh` (<work>/refresh-<system>.lock), so a person's or teco's refresh and a
# tick exclude each other; the CLI reports it as an error whose message begins "refresh-running", which this maps to 75.
ccg_refresh_run() {
  local -a cmd
  if [ -n "${CCG_REFRESH_CMD:-}" ]; then read -r -a cmd <<<"$CCG_REFRESH_CMD"
  else cmd=("$CPG_DIR/.venv/bin/python" -m clients.cli.main); fi
  local errf rc=0
  errf="$(mktemp)"
  (cd "$CPG_DIR" && "${cmd[@]}" refresh "$@") 2>"$errf" || rc=$?
  cat "$errf" >&2
  if [ "$rc" -ne 0 ] && grep -q 'refresh-running' "$errf"; then
    echo "skipped: another refresh is running" >&2; rc=75
  fi
  rm -f "$errf"
  return "$rc"
}
