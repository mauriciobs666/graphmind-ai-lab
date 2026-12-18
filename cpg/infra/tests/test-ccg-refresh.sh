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
exit "${STUB_RC:-0}"
S
chmod +x "$TMP/stub"
export CCG_REFRESH_CMD="$TMP/stub" STUB_LOG="$TMP/calls" CCG_REFRESH_LOG="$TMP/log" CCG_REFRESH_LOCK="$TMP/lock"
unset CCG_FALKORDB_HOST CCG_FALKORDB_PORT STUB_RC STUB_SLEEP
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

# lock held: a second run is skipped (75) and the stub is not called
reset; STUB_SLEEP=3 "$INFRA/ccg-refresh-ci.sh" >/dev/null 2>&1 & bg=$!
for _ in $(seq 50); do [ -s "$TMP/calls" ] && break; sleep 0.1; done
"$INFRA/ccg-refresh-cron.sh" >/dev/null 2>&1; ok cron-locked $? 75
"$INFRA/ccg-refresh-ci.sh" >/dev/null 2>&1; ok ci-locked $? 75
ok locked-one-call "$(calls)" "stub refresh --trigger ci|"
grep -q "skipped" "$TMP/log"; ok locked-log $? 0
wait "$bg"; ok bg-rc $? 0
reset; "$INFRA/ccg-refresh-ci.sh" >/dev/null 2>&1; ok lock-released $? 0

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
