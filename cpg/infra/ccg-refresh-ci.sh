#!/usr/bin/env bash
set -euo pipefail
# ccg-refresh-ci.sh — the `ci` refresh trigger, one command for a pipeline step:
#   refresh --trigger ci
# Output goes to the job log (stdout/stderr); exit code is the refresh's own (75 = another refresh
# holds the lock, 64 = refused store). Refuses 6379 and any store but the configured ccg store.
#
# Usage: ccg-refresh-ci.sh
# Env:   those of ccg-refresh-common.sh. Workflow snippet (not installed): cpg/infra/README.md.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=ccg-refresh-common.sh
. "$HERE/ccg-refresh-common.sh"
case "${1:-}" in
  "") ;;
  -h|--help) sed -n '2,8p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
  *) echo "unknown argument: $1" >&2; exit 64 ;;
esac
ccg_refresh_guard
ccg_refresh_run --trigger ci
