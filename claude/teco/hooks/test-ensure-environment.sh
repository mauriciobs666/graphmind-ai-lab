#!/usr/bin/env bash
# test-ensure-environment.sh — regression test for teco's CPG freshness hook,
# claude/teco/hooks/ensure-environment.sh.
#
# Run it, from anywhere:
#   claude/teco/hooks/test-ensure-environment.sh             # test the shipped hook
#   claude/teco/hooks/test-ensure-environment.sh --mutants   # also prove it kills its mutants
#   HOOK=/path/to/copy.sh claude/teco/hooks/test-ensure-environment.sh   # test a copy
#   TEST_VERBOSE=1 ...                                           # also print the CPG report
# Exit: 0 all green (and, with --mutants, every mutant red) · 1 a failure · 2 setup error.
#
# Needs: bash, docker, the falkordb image (FALKORDB_IMAGE, default below), redis-cli,
# git, python3 (to parse the hook's JSON; the hook itself needs none).
#
# NEVER TOUCHES THE LIVE SERVICES. The hook runs from a copy inside a throwaway
# sandbox that is its own git repo, so its REPO_DIR and its git reads are the sandbox's.
# Its probes point at:
#   - a throwaway FalkorDB this script starts (`docker run --rm`, 127.0.0.1:
#     TEST_FALKORDB_PORT, default 6396) and stops on exit, for the CPG cells;
#   - a stub `redis-cli` on a curated PATH, for the other cells.
#
# WHAT IT PINS:
#   1. FalkorDB {refused, -LOADING, hang, redis-cli missing}: "not checked", for teco only,
#      and nothing is launched (the sandbox's start scripts record a call). PONG and no
#      graph: silence. Another project: silence.
#   2. CPG shapes on a real FalkorDB, each classified per
#      skills/cpg-analysis/references/freshness.md, incl. the two shapes that alone
#      catch a mistyped MARKER_ORIGIN and a loosened SOURCE_DIRTY test, and an empty
#      BUILT_AT on a pipeline marker. The stale report's next-step wording is pinned.
#      Another claimed key's `cpg_<key>__<component>` graph is not reported; every near miss
#      of that shape is, and so is everything when keys.json or the team key is missing.
#   3. A GRAPH.LIST error reply is reported "could not list graphs", never silence.
#   4. stdin left open costs at most ~2s (the drain is a bash builtin, no `timeout`).
# Every non-silent output must parse as the hook's JSON shape.
#
# --mutants applies mutants to COPIES of the hook (the shipped file is never edited),
# checks that each sed really changed the copy, and requires each to turn the suite red.
set -uo pipefail

HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
HOOK="${HOOK:-$HERE/ensure-environment.sh}"
TEST_FALKORDB_PORT="${TEST_FALKORDB_PORT:-6396}"
FALKORDB_IMAGE="${FALKORDB_IMAGE:-falkordb/falkordb:v4.18.11}"
MUTANTS=0; [ "${1:-}" = "--mutants" ] && MUTANTS=1

die() { echo "SETUP ERROR: $*" >&2; exit 2; }
[ -f "$HOOK" ] || die "hook not found: $HOOK"
for t in docker redis-cli git python3; do
  command -v "$t" >/dev/null 2>&1 || die "$t not installed"
done

WORK="$(mktemp -d)"
CONTAINER="ensure-env-test-$$"
cleanup() {
  docker kill "$CONTAINER" >/dev/null 2>&1   # --rm: killing it also removes it
  rm -rf "$WORK"
}
trap cleanup EXIT

# ── curated PATH: real tools minus redis-cli, which cells choose ─────────────
SYSBIN="$WORK/sysbin"; mkdir -p "$SYSBIN"
for t in bash sh env cat date grep head cut tr wc readlink dirname mkdir sleep git \
         timeout rm ls sed true mv setsid nohup; do
  p="$(command -v "$t")" || die "$t not installed"; ln -s "$p" "$SYSBIN/$t"
done
REALREDIS="$WORK/realredis"; mkdir -p "$REALREDIS"; ln -s "$(command -v redis-cli)" "$REALREDIS/redis-cli"
STUBREDIS="$WORK/stubredis"; mkdir -p "$STUBREDIS"
cat >"$STUBREDIS/redis-cli" <<'EOF'
#!/bin/bash
# STUB_PING: pong | refused | loading | hang. STUB_LIST: empty | error.
for a in "$@"; do last="$a"; done
case "$*" in
  *GRAPH.LIST*)
    [ "${STUB_LIST:-empty}" = error ] && { echo "ERR unknown command 'GRAPH.LIST', with args beginning with: "; exit 0; }
    exit 0 ;;
esac
case "${STUB_PING:-pong}" in
  pong)    echo PONG ;;
  refused) echo "Could not connect to Redis at 127.0.0.1:6379: Connection refused" >&2; exit 1 ;;
  loading) echo "LOADING Redis is loading the dataset in memory" ;;
  hang)    sleep 5 ;;
esac
EOF
chmod +x "$STUBREDIS/redis-cli"

# ── sandbox repo: two commits to src/, so a marker can be fresh or 1 commit stale ─
SB="$WORK/repo"
mkdir -p "$SB/src" "$SB/claude/teco/hooks" "$SB/falkor-chat/scripts"
g() { git -C "$SB" -c user.name=test -c user.email=test@example.invalid -c commit.gpgsign=false "$@"; }
g init -q
echo one >"$SB/src/a.txt"; g add src; g commit -qm one
C_A="$(g rev-parse HEAD)"; T_A="$(g rev-parse HEAD:./src)"
echo two >"$SB/src/a.txt"; g add src; g commit -qm two
C_B="$(g rev-parse HEAD)"; T_B="$(g rev-parse HEAD:./src)"

REC="$WORK/rec"
for script in start_agent_team.sh start_falkordb.sh start_server.sh; do
  printf '#!/bin/bash\necho "$0 $*" >>"%s"\n' "$REC" >"$SB/falkor-chat/scripts/$script"
done
mkdir -p "$SB/dev-env"; cp "$SB/falkor-chat/scripts/start_server.sh" "$SB/dev-env/dev-env"
chmod +x "$SB/falkor-chat/scripts/"*.sh "$SB/dev-env/dev-env"
HOOK_SB="$SB/claude/teco/hooks/ensure-environment.sh"
# the team key and the claimed keys: GAL is the sandbox repo's own, DEV and AB are other projects
mkdir -p "$SB/.work-items" "$SB/skills/work-items"
TEAM_JSON='{"key": "GAL", "components": ["repo"]}'
KEYS_JSON='[
  {"key": "GAL", "repo": "team", "feeds_pool": true},
  {
    "key": "DEV",
    "repo": "dev",
    "feeds_pool": true
  },
  {"key":"AB","repo":"ab","feeds_pool":false}
]'
printf '%s\n' "$TEAM_JSON" >"$SB/.work-items/project.json"
printf '%s\n' "$KEYS_JSON" >"$SB/skills/work-items/keys.json"

# ── throwaway FalkorDB + CPG fixtures ────────────────────────────────────────
if (exec 3<>"/dev/tcp/127.0.0.1/$TEST_FALKORDB_PORT") 2>/dev/null; then
  die "port $TEST_FALKORDB_PORT is in use; set TEST_FALKORDB_PORT to a free one"
fi
docker run --rm -d --name "$CONTAINER" -p "127.0.0.1:$TEST_FALKORDB_PORT:6379" "$FALKORDB_IMAGE" >/dev/null \
  || die "could not start $FALKORDB_IMAGE"
for _ in $(seq 1 60); do
  [ "$(redis-cli -p "$TEST_FALKORDB_PORT" ping 2>/dev/null)" = PONG ] && break; sleep 0.25
done
[ "$(redis-cli -p "$TEST_FALKORDB_PORT" ping 2>/dev/null)" = PONG ] || die "test FalkorDB never answered"

seed() {  # <graph> <cypher>
  local r; r="$(redis-cli -p "$TEST_FALKORDB_PORT" GRAPH.QUERY "$1" "$2" 2>&1)"
  case "$r" in *rror*) die "seeding $1: $r" ;; esac
}
TS="'2026-10-14T10:00:00Z'"
PIPE="PROVENANCE:'source-origin', SOURCE_ORIGIN:'src', SOURCE_COMMIT:'$C_B'"
# expected class per graph: fresh (not mentioned) · stale · unassessed · ignored (not mentioned)
declare -A EXPECT=()
fixture() { EXPECT[$1]="$2"; seed "$1" "$3"; }
fixture cpg_fresh_bool      fresh      "CREATE (:CpgBuildInfo {BUILT_AT:$TS, $PIPE, SOURCE_TREE:'$T_B', SOURCE_DIRTY:false})"
fixture cpg_fresh_str       fresh      "CREATE (:CpgBuildInfo {BUILT_AT:$TS, PROVENANCE:'parse-root', SOURCE_ORIGIN:'src', SOURCE_COMMIT:'$C_B', SOURCE_TREE:'$T_B', SOURCE_DIRTY:'false'})"
fixture cpg_stale           stale      "CREATE (:CpgBuildInfo {BUILT_AT:$TS, PROVENANCE:'source-origin', SOURCE_ORIGIN:'src', SOURCE_COMMIT:'$C_A', SOURCE_TREE:'$T_A', SOURCE_DIRTY:false})"
fixture cpg_no_marker       unassessed "CREATE (:METHOD {NAME:'x'})"
fixture cpg_hand_pipeprov   unassessed "CREATE (:CpgBuildInfo {BUILT_AT:$TS, $PIPE, SOURCE_TREE:'$T_B', SOURCE_DIRTY:false, MARKER_ORIGIN:'graph-dba by hand', NOTE:'n'})"
fixture cpg_no_dirty        unassessed "CREATE (:CpgBuildInfo {BUILT_AT:$TS, $PIPE, SOURCE_TREE:'$T_B'})"
fixture cpg_empty_builtat   unassessed "CREATE (:CpgBuildInfo {BUILT_AT:'', $PIPE, SOURCE_TREE:'$T_B', SOURCE_DIRTY:false})"
fixture cpg_now_builtat     unassessed "CREATE (:CpgBuildInfo {BUILT_AT:'now', $PIPE, SOURCE_TREE:'$T_B', SOURCE_DIRTY:false})"
fixture cpg_hand_unknown    unassessed "CREATE (:CpgBuildInfo {BUILT_AT:'unknown', MARKER_ORIGIN:'graph-dba by hand', STATUS:'frozen'})"
fixture cpg_dirty           unassessed "CREATE (:CpgBuildInfo {BUILT_AT:$TS, $PIPE, SOURCE_TREE:'$T_B', SOURCE_DIRTY:true})"
fixture cpg_prov_none       unassessed "CREATE (:CpgBuildInfo {BUILT_AT:$TS, PROVENANCE:'none'})"
fixture cpg_legacy          unassessed "CREATE (:CpgBuildInfo {BUILT_AT:$TS, SOURCE_COMMIT:'$C_B', SOURCE_DIRTY:false})"
fixture cpg_backfilled      unassessed "CREATE (:CpgBuildInfo {BUILT_AT:$TS, PROVENANCE:'hand-backfilled', SOURCE_ORIGIN:'src', SOURCE_COMMIT:'$C_B', SOURCE_TREE:'$T_B', SOURCE_DIRTY:false})"
fixture cpg_two_markers     unassessed "CREATE (:CpgBuildInfo {BUILT_AT:$TS}), (:CpgBuildInfo {BUILT_AT:$TS})"
fixture cpg_bad_origin      unassessed "CREATE (:CpgBuildInfo {BUILT_AT:$TS, PROVENANCE:'source-origin', SOURCE_ORIGIN:'nope', SOURCE_COMMIT:'$C_B', SOURCE_TREE:'$T_B', SOURCE_DIRTY:false})"
# no marker, so each is "unassessed" unless the hook skips it
NOMARK="CREATE (:METHOD {NAME:'x'})"
fixture cpg_dev__x          ignored    "$NOMARK"
fixture cpg_ab__front-end   ignored    "$NOMARK"
fixture cpg_dev_env         unassessed "$NOMARK"   # single underscore: this repo's dev-env
fixture cpg_gal__x          unassessed "$NOMARK"   # the team's own key
fixture cpg_zz__x           unassessed "$NOMARK"   # not claimed
fixture cpg_devx__x         unassessed "$NOMARK"   # not claimed, a claimed key as prefix
fixture cpg_dev__           unassessed "$NOMARK"   # no component
fixture cpg_DEV__y          unassessed "$NOMARK"   # the key is lower case in a graph name
fixture cpg_x_dev__y        unassessed "$NOMARK"   # the key comes right after cpg_
fixture other_graph         ignored    "CREATE (:CpgBuildInfo {BUILT_AT:'', SOURCE_DIRTY:true})"

# ── running one cell ─────────────────────────────────────────────────────────
FAILS=0; OUT=""; SM=""; AC=""; CELL=""
fail() { echo "  FAIL [$CELL] $*"; FAILS=$((FAILS + 1)); }

run_hook() {  # <path-prefix> [VAR=value ...]; sets OUT, SM, AC
  local pathpre="$1"; shift
  OUT="$(env -i PATH="$pathpre:$SYSBIN" HOME="$WORK/home" CLAUDE_PROJECT_DIR="$SB" "$@" "$HOOK_SB" </dev/null)"
  SM=""; AC=""
  [ -z "$OUT" ] && return 0
  local parsed
  if ! parsed="$(printf '%s' "$OUT" | python3 -c '
import json, sys
d = json.load(sys.stdin)
assert d["hookSpecificOutput"]["hookEventName"] == "SessionStart"
print(d.get("systemMessage", "")); print("@@CTX@@"); print(d["hookSpecificOutput"]["additionalContext"])')"; then
    fail "output is not the hook JSON shape: $(printf '%s' "$OUT" | head -c 200)"; return 0
  fi
  SM="${parsed%%@@CTX@@*}"; SM="${SM//$'\n'/}"; AC="${parsed#*@@CTX@@}"
}
has()   { printf '%s' "$SM$AC" | grep -qF -- "$1" || fail "expected '$1' in output"; }
hasnt() { printf '%s' "$SM$AC" | grep -qF -- "$1" && fail "unexpected '$1' in output"; }

# ── suite ────────────────────────────────────────────────────────────────────
run_suite() {
  local hook="$1" ping k want
  cp "$hook" "$HOOK_SB"; chmod +x "$HOOK_SB"
  FAILS=0
  rm -f "$REC"
  local port=16390   # the stub redis-cli ignores it

  # 1. FalkorDB not there: said to teco only, nothing launched
  for ping in refused loading hang missing; do
    CELL="falkordb=$ping"
    local pre="$STUBREDIS"; [ "$ping" = missing ] && pre="$WORK/nothing"
    run_hook "$pre" FALKORDB_PORT="$port" STUB_PING="$ping"
    if [ "$ping" = missing ]; then has "not checked: redis-cli is not installed"
    else has "not checked: the main database does not answer yet"; has "Run ~/.claude/agents/teco/hooks/ensure-environment.sh </dev/null again once it is up"; fi
    [ -z "$SM" ] || fail "the user is told: $SM"
  done
  sleep 0.5; [ ! -e "$REC" ] || fail "something was launched: $(cat "$REC")"
  CELL="all well"
  run_hook "$STUBREDIS" FALKORDB_PORT="$port" STUB_PING=pong
  [ -z "$OUT" ] || fail "expected silence, got: $OUT"
  CELL="another project"
  mkdir -p "$WORK/other"
  run_hook "$STUBREDIS" CLAUDE_PROJECT_DIR="$WORK/other" FALKORDB_PORT="$port" STUB_PING=refused
  [ -z "$OUT" ] || fail "expected silence, got: $OUT"

  # 3. GRAPH.LIST error reply
  CELL="GRAPH.LIST error"
  run_hook "$STUBREDIS" FALKORDB_PORT="$port" STUB_PING=pong STUB_LIST=error
  has "could not list graphs"

  # 4. stdin left open by the caller
  CELL="stdin open"
  rm -f "$WORK/stdin.done"
  ( { sleep 6; } | { env -i PATH="$STUBREDIS:$SYSBIN" HOME="$WORK/home" CLAUDE_PROJECT_DIR="$SB" \
      FALKORDB_PORT="$port" STUB_PING=pong "$HOOK_SB" >/dev/null; : >"$WORK/stdin.done"; } ) &
  local hp=$! i
  for i in $(seq 1 50); do [ -e "$WORK/stdin.done" ] && break; sleep 0.1; done
  [ -e "$WORK/stdin.done" ] || fail "hook still running 5s after start with stdin left open"
  wait "$hp" 2>/dev/null

  # 2. CPG shapes against the real throwaway FalkorDB
  CELL="CPG shapes"   # its own budget: on a busy machine 6 s do not cover 15 graphs
  run_hook "$REALREDIS" FALKORDB_PORT="$TEST_FALKORDB_PORT" CPG_BUDGET_SECS=60
  [ -n "${TEST_VERBOSE:-}" ] && printf '   --- CPG report (additionalContext) ---\n%s\n' "$AC" | sed 's/^/   /'
  local got
  got="$(printf '%s\n' "$AC" | awk '/STALE:/{s="stale"} /NOT ASSESSED/{s="unassessed"} /^- /{split(substr($0,3),a,/[: ]/); print a[1]"="s}')"
  for k in "${!EXPECT[@]}"; do
    want="${EXPECT[$k]}"
    local line; line="$(printf '%s\n' "$got" | grep "^$k=" || true)"
    case "$want" in
      fresh|ignored) [ -n "$line" ] && fail "$k ($want) was reported: $line" ;;
      *) [ "$line" = "$k=$want" ] || fail "$k: want $want, got '${line:-not mentioned}'" ;;
    esac
  done
  printf '%s' "$AC" | grep -q "cpg_stale: src changed since the build (1 commits" || fail "stale commit count is not 1"

  has 'ask graph-dba to rebuild it (the `ccg-impact-brief` playbook).'
  hasnt "teco step 3"

  # a missing key list or team key skips nothing
  local f
  for f in skills/work-items/keys.json .work-items/project.json; do
    CELL="missing $f"
    mv "$SB/$f" "$SB/$f.away"
    run_hook "$REALREDIS" FALKORDB_PORT="$TEST_FALKORDB_PORT" CPG_BUDGET_SECS=60
    has "cpg_dev__x:"
    has "cpg_gal__x:"
    mv "$SB/$f.away" "$SB/$f"
  done

  CELL="CPG budget spent"
  run_hook "$REALREDIS" FALKORDB_PORT="$TEST_FALKORDB_PORT" CPG_BUDGET_SECS=0
  has "time budget spent"

  return "$FAILS"
}

echo "== shipped hook: $HOOK"
t0=$SECONDS
run_suite "$HOOK"; shipped=$?
echo "   $shipped failure(s), $((SECONDS - t0))s"
[ "$MUTANTS" -eq 0 ] && { [ "$shipped" -eq 0 ] && echo "PASS" || echo "FAIL"; [ "$shipped" -eq 0 ]; exit; }

mutant() {  # <name> <sed expression>
  local copy="$WORK/mutant-$1.sh"
  sed -e "$2" "$HOOK" >"$copy"
  if cmp -s "$HOOK" "$copy"; then echo "== mutant $1: SED DID NOT APPLY"; return 1; fi
  echo "== mutant $1"
  run_suite "$copy" >"$WORK/mutant-$1.out"; local f=$?
  if [ "$f" -gt 0 ]; then
    echo "   RED, killed ($f failure(s)):"; head -n 3 "$WORK/mutant-$1.out" | cut -c1-200 | sed 's/^/   /'; return 0
  fi
  echo "   GREEN, SURVIVED"; return 1
}
ok=0
[ "$shipped" -eq 0 ] || ok=1
mutant marker-origin 's/b\.MARKER_ORIGIN/b.MARKER_ORIGN/g' || ok=1
mutant dirty-true    's/\[ "\$dirty" != "false" \]/[ "$dirty" = "true" ]/' || ok=1
mutant list-error    's/if ! graph_list_ok "\$lrc" "\$out"; then/if false \&\& ! graph_list_ok "$lrc" "$out"; then/' || ok=1
mutant cpg-playbook  's/ (the \\`ccg-impact-brief\\` playbook)//' || ok=1
mutant silent-down   's/^  tell "CPG freshness was not checked: the main.*/  :/' || ok=1
mutant other-project 's/^  \*) exit 0 ;;/  *) ;;/' || ok=1
mutant single-underscore 's/__\.+\$/_.+$/' || ok=1
mutant no-skip       's/grep -vE "\$skip"/cat/' || ok=1
mutant skips-team    's/grep -vx "\$team"/cat/' || ok=1
mutant planted-path 's|Run ~/.claude/agents/teco/|Run claude/teco/|' || ok=1
mutant launches      's|^  tell "CPG freshness was not checked: the main|  "$REPO_DIR/falkor-chat/scripts/start_falkordb.sh" -d; &|' || ok=1
[ "$ok" -eq 0 ] && echo "PASS (shipped green, all mutants red)" || echo "FAIL"
exit "$ok"
