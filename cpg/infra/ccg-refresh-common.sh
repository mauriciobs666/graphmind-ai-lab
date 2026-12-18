# ccg-refresh-common.sh — sourced by ccg-refresh-cron.sh and ccg-refresh-ci.sh (never run directly).
# Guards shared by both refresh-trigger entry points (docs/plans/connected-code-graph-p3.md §3.2, B5).
#
#   ccg_refresh_guard   refuse a store other than the configured ccg store (127.0.0.1:6390; 6379 never)
#   ccg_refresh_run     lock (flock -n), run the refresh command, keep its exit code
#
# Environment (no secrets here: the CLI reads its credential from the key files, never from argv/env):
#   CCG_FALKORDB_HOST / CCG_FALKORDB_PORT   must be unset or 127.0.0.1|localhost / 6390
#   CCG_SYSTEM                              passed through to the CLI
#   CCG_REFRESH_CMD     command words run before the refresh args (default: <cpg>/.venv/bin/python -m
#                       clients.cli.main). A test seam: tests point it at a stub.
#   CCG_REFRESH_LOCK    lock file (default ${XDG_STATE_HOME:-$HOME/.local/state}/ccg/refresh.lock)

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

# ccg_refresh_run <refresh args...>; exit codes: the command's own; 75 lock held (skipped); 64 refused.
ccg_refresh_run() {
  local lock="${CCG_REFRESH_LOCK:-${XDG_STATE_HOME:-$HOME/.local/state}/ccg/refresh.lock}"
  local -a cmd
  if [ -n "${CCG_REFRESH_CMD:-}" ]; then read -r -a cmd <<<"$CCG_REFRESH_CMD"
  else cmd=("$CPG_DIR/.venv/bin/python" -m clients.cli.main); fi
  mkdir -p "$(dirname "$lock")"
  exec 9>"$lock"
  if ! flock -n 9; then
    echo "skipped: another refresh holds $lock" >&2; return 75
  fi
  local rc=0
  (cd "$CPG_DIR" && "${cmd[@]}" refresh "$@") || rc=$?
  return "$rc"
}
