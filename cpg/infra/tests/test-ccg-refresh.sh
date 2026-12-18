#!/usr/bin/env bash
set -uo pipefail
# test-ccg-refresh.sh — offline test of ccg-refresh-cron.sh and ccg-refresh-ci.sh.
# The refresh command is a stub (CCG_REFRESH_CMD); no store, Docker, cron or network is touched.
# Usage: cpg/infra/tests/test-ccg-refresh.sh
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INFRA="$HERE/.."
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
cat >"$TMP/stub" <<'S'
#!/usr/bin/env bash
echo "stub $*" >>"$STUB_LOG"
[ -n "${STUB_SLEEP:-}" ] && sleep "$STUB_SLEEP"
[ -n "${STUB_ERR:-}" ] && echo "$STUB_ERR" >&2
exit "${STUB_RC:-0}"
S
chmod +x "$TMP/stub"
export CCG_REFRESH_CMD="$TMP/stub" STUB_LOG="$TMP/calls" CCG_REFRESH_LOG="$TMP/log"
unset CCG_FALKORDB_HOST CCG_FALKORDB_PORT STUB_RC STUB_SLEEP STUB_ERR
pass=0; fail=0
ok() { if [ "$2" = "$3" ]; then pass=$((pass+1)); else fail=$((fail+1)); echo "FAIL $1: got '$2' want '$3'"; fi; }
reset() { rm -f "$TMP/calls" "$TMP/log"; : >"$TMP/calls"; }
calls() { tr '\n' '|' <"$TMP/calls"; }

reset; "$INFRA/ccg-refresh-cron.sh" >/dev/null 2>&1; ok cron-rc $? 0
ok cron-args "$(calls)" "stub refresh --trigger schedule --if-stale 10|"
grep -q "end exit=0" "$TMP/log"; ok cron-log $? 0

reset; "$INFRA/ccg-refresh-cron.sh" --threshold 3 >/dev/null 2>&1
ok cron-threshold "$(calls)" "stub refresh --trigger schedule --if-stale 3|"
reset; "$INFRA/ccg-refresh-cron.sh" --threshold x >/dev/null 2>&1; ok bad-threshold $? 64; ok bad-threshold-nocall "$(calls)" ""

reset; "$INFRA/ccg-refresh-ci.sh" >/dev/null 2>&1; ok ci-rc $? 0
ok ci-args "$(calls)" "stub refresh --trigger ci|"

# failure exit is visible
reset; STUB_RC=2 "$INFRA/ccg-refresh-cron.sh" >/dev/null 2>&1; ok cron-fail $? 2
grep -q "end exit=2" "$TMP/log"; ok cron-fail-log $? 0
reset; STUB_RC=3 "$INFRA/ccg-refresh-ci.sh" >/dev/null 2>&1; ok ci-fail $? 3

# the single-flight lock lives in ccg.refresh (not here): the CLI's typed "refresh-running" error is the scripts' exit 75, and any other failure is not
RUNNING='{"error":{"code":"refresh-failed","message":"refresh-running: another refresh of this system holds the lock; nothing was run"}}'
for s in ccg-refresh-cron.sh ccg-refresh-ci.sh; do
  reset; STUB_RC=2 STUB_ERR="$RUNNING" "$INFRA/$s" >/dev/null 2>"$TMP/err"; ok "locked $s" $? 75
  grep -q "skipped" "$TMP/err" "$TMP/log" 2>/dev/null; ok "locked-says-skipped $s" $? 0
done
reset; STUB_RC=2 STUB_ERR="$RUNNING" "$INFRA/ccg-refresh-cron.sh" >/dev/null 2>&1; grep -q "end exit=75" "$TMP/log"; ok locked-log $? 0
reset; STUB_RC=2 STUB_ERR='{"error":{"code":"store-error","message":"the store is not reachable"}}' "$INFRA/ccg-refresh-ci.sh" >/dev/null 2>&1; ok other-failure-stays $? 2
reset; STUB_RC=0 STUB_ERR="$RUNNING" "$INFRA/ccg-refresh-ci.sh" >/dev/null 2>&1; ok running-text-on-success-is-not-skipped $? 0

# the REAL CLI path (CLI -> Client.refresh -> ccg.refresh.refresh; fake store, nothing is built): another holder of the lock file is exit 75,
# a free lock lets the refresh start (the harness stops it right after, exit 2, never 75)
WORK="$TMP/work"; mkdir -p "$WORK"; LOCKF="$WORK/refresh-graphmind-ai-lab.lock"
export CCG_SYSTEM=graphmind-ai-lab CCG_TEST_WORK="$WORK" CCG_REFRESH_CMD="$INFRA/../.venv/bin/python $HERE/refresh_cli_harness.py"
flock "$LOCKF" sleep 6 & holder=$!
for _ in $(seq 50); do [ -e "$LOCKF" ] && break; sleep 0.1; done
sleep 0.3
for s in ccg-refresh-cron.sh ccg-refresh-ci.sh; do
  rm -f "$TMP/log"; "$INFRA/$s" >/dev/null 2>"$TMP/err"; ok "real-locked $s" $? 75
  grep -q "refresh-running" "$TMP/err" "$TMP/log" 2>/dev/null; ok "real-locked-message $s" $? 0
done
pkill -P "$holder" 2>/dev/null; kill "$holder" 2>/dev/null; wait "$holder" 2>/dev/null
"$INFRA/ccg-refresh-ci.sh" >/dev/null 2>&1; ok real-free-lock-runs $? 2
ok real-lock-released-after-run "$(flock -n "$LOCKF" echo free)" free
export CCG_REFRESH_CMD="$TMP/stub"; unset CCG_SYSTEM CCG_TEST_WORK

# store guards: 6379, another port, another host: refused, stub never called
for env in "CCG_FALKORDB_PORT=6379" "CCG_FALKORDB_PORT=16390" "CCG_FALKORDB_PORT=6391" "CCG_FALKORDB_HOST=10.0.0.5"; do
  for s in ccg-refresh-cron.sh ccg-refresh-ci.sh; do
    reset; env "$env" "$INFRA/$s" >/dev/null 2>&1; ok "refuse $env $s" $? 64; ok "nocall $env $s" "$(calls)" ""
  done
done
reset; CCG_FALKORDB_PORT=6390 CCG_FALKORDB_HOST=localhost "$INFRA/ccg-refresh-ci.sh" >/dev/null 2>&1; ok explicit-store $? 0

# no secret on any command line: the stub saw only the fixed args (checked above); scripts have no password option
"$INFRA/ccg-refresh-ci.sh" --password x >/dev/null 2>&1; ok no-extra-args $? 64

echo "passed $pass failed $fail"; [ "$fail" -eq 0 ]
