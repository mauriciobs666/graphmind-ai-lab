#!/usr/bin/env bash
set -euo pipefail
# ccg-refresh-cron.sh — the `schedule` refresh trigger, one command for cron:
#   refresh --trigger schedule --if-stale N
# Refreshes only when a repository is N+ commits past the live graph's build (or the graph is
# unreadable); otherwise a no-op that only reads the graph. Never overlaps a refresh (the lock is in ccg.refresh), appends to a log, and exits non-zero on any
# failure so cron sees it (75 = a refresh already running, skipped; 64 = refused store).
#
# Usage: ccg-refresh-cron.sh [--threshold N]      (N from $CCG_REFRESH_THRESHOLD, default 10)
# Env:   CCG_REFRESH_LOG (default ${XDG_STATE_HOME:-$HOME/.local/state}/ccg/refresh-schedule.log),
#        plus those of ccg-refresh-common.sh. Example crontab line (NOT installed): cpg/infra/README.md.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=ccg-refresh-common.sh
. "$HERE/ccg-refresh-common.sh"

N="${CCG_REFRESH_THRESHOLD:-10}"
while [ $# -gt 0 ]; do
  case "$1" in
    --threshold) N="${2:?--threshold needs a number}"; shift ;;
    -h|--help) sed -n '2,11p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 64 ;;
  esac; shift
done
case "$N" in ''|*[!0-9]*) echo "threshold must be a positive integer, got '$N'" >&2; exit 64 ;; esac
[ "$N" -ge 1 ] || { echo "threshold must be >= 1" >&2; exit 64; }

LOG="${CCG_REFRESH_LOG:-${XDG_STATE_HOME:-$HOME/.local/state}/ccg/refresh-schedule.log}"
mkdir -p "$(dirname "$LOG")"
ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }

rc=0
{
  echo "$(ts) start schedule if-stale=$N"
  ccg_refresh_guard && ccg_refresh_run --trigger schedule --if-stale "$N"
} >>"$LOG" 2>&1 || rc=$?
echo "$(ts) end exit=$rc" >>"$LOG"
exit "$rc"
