#!/usr/bin/env bash
# CPG freshness report for `teco`. It starts nothing: bringing the environment up is
# `dev-env start` (claude/scripts/start-dev-env.sh at session start, teco's step 1 by hand).
# Two ways in, one script:
#   - SessionStart hook in teco's frontmatter (matcher startup|resume|clear|fork: every
#     fresh context; not `compact`, because teco's step 1 re-runs it per goal). It runs
#     beside the start, so on a cold start the database may not be up yet: it says so.
#   - by hand, from the project's root, as teco's step 1 (the only path for a delegated teco,
#     which gets no SessionStart):   ~/.claude/agents/teco/hooks/ensure-environment.sh </dev/null
#     Through ~/.claude/agents, because any project can hold a claude/teco/ of its own.
#
# For every loaded `cpg_*` graph it reads the :CpgBuildInfo marker read-only
# (GRAPH.RO_QUERY) and classifies it by skills/cpg-analysis/references/freshness.md
# (check 0, plus check 2's commit count when check 0 says the source moved). That recipe is
# the authority; this script implements its rules, it does not restate them. Anything the
# recipe says needs a human read (hand-authored marker, legacy stamp, provenance outside the
# closed set, no marker, dirty capture), and a graph list that could not be read, is reported
# as "not assessed", never as fresh. It never rebuilds.
#
# Contract:
#   - BOUNDED. Each probe is capped at 2s, and the CPG pass starts a graph only while 2s of
#     its time budget remain: about 12s worst case, inside the 30s hook timeout.
#   - SCOPED TO THIS REPO. teco is deployed user-wide via ~/.claude/agents/teco ->
#     claude/teco; in any other project this is a no-op.
#     Graphs named for another claimed project key (`cpg_<key>__<component>`) are skipped.
#   - FAIL-OPEN. Exit status is always 0; failures degrade to a message.
#   - DEPENDENCIES: bash, redis-cli, git, timeout, date. No python3.
#
# Test: claude/teco/hooks/test-ensure-environment.sh (needs Docker; spins up its own FalkorDB
# on a spare port, never touches the live services).
#
# Output: silent when FalkorDB answers and every CPG is fresh. Otherwise one JSON object on
# stdout: `additionalContext` (read by teco) and, for a CPG finding, `systemMessage` (shown
# to the user).

set -u

REPO_DIR="$(cd "$(dirname "$(readlink -f "$0")")/../../.." && pwd)"

# Drain stdin (hook input JSON; not needed) with bash builtins only, so no
# process is spawned for it. Stops at EOF, after 1s of silence, or after 2s in
# all, so a caller that leaves stdin open cannot hang the script.
if [ ! -t 0 ]; then
  while [ "$SECONDS" -lt 2 ] && IFS= read -r -t 1 _; do :; done
fi

# Scope: only act when the session's project is this repo.
proj="$(readlink -f "${CLAUDE_PROJECT_DIR:-$PWD}" 2>/dev/null || echo "${CLAUDE_PROJECT_DIR:-$PWD}")"
case "$proj/" in
  "$REPO_DIR"/*) ;;
  *) exit 0 ;;
esac

FALKORDB_PORT="${FALKORDB_PORT:-6379}"
CPG_BUDGET_SECS="${CPG_BUDGET_SECS:-6}"

msgs=()
ctx=()
say()  { msgs+=("$1"); }   # shown to the user
tell() { ctx+=("$1"); }    # read by teco

# ── CPG freshness: check and report only (freshness.md is the authority) ────
# A pipeline BUILT_AT is `date -u +%Y-%m-%dT%H:%M:%SZ` (skills/joern-cpg). `date -d`
# alone also accepts '', 'now' and bare digits, so the shape is matched first.
is_iso_ts() {
  [[ "$1" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2} ]] && date -d "$1" >/dev/null 2>&1
}
# redis-cli exits 0 on an error reply and prints it bare (ERR …, LOADING …), so
# a failed GRAPH.LIST is recognised by its text, not only by the exit status.
graph_list_ok() {  # <exit status> <output>
  [ "$1" -eq 0 ] || return 1
  ! printf '%s\n' "$2" | head -n1 | grep -qE '^([A-Z][A-Z_]+ |Could not connect|Error)'
}
json_keys() {  # <file>: every "key" value of the shape wi claims; nothing when unreadable
  grep -oE '"key"[[:space:]]*:[[:space:]]*"[A-Z]{2,6}"' "$1" 2>/dev/null | grep -oE '[A-Z]{2,6}"$' | tr -d '"'
}
cpg_check() {
  local graphs g out lrc first rows n bt prov mo origin commit tree dirty cur cnt deadline
  local -a stale=() unassessed=()
  out="$(timeout 2 redis-cli -h 127.0.0.1 -p "$FALKORDB_PORT" GRAPH.LIST 2>&1)"; lrc=$?
  if ! graph_list_ok "$lrc" "$out"; then
    [ "$lrc" -eq 124 ] && out="no reply within 2s"
    unassessed+=("could not list graphs ($(printf '%s' "$out" | head -n1 | cut -c1-100)), so no CPG was checked")
    out=""
  fi
  graphs="$(printf '%s\n' "$out" | grep '^cpg_' || true)"
  # Another project's graph, `cpg_<key>__<component>` with a claimed key that is not this
  # repo's, is not checked: it was not built from this HEAD. No graph of this repo has `__`.
  # A missing or unmatched team key or key list skips nothing.
  local team others skip
  team="$(json_keys "$REPO_DIR/.work-items/project.json" | head -n1)"
  if [ -n "$team" ]; then
    others="$(json_keys "$REPO_DIR/skills/work-items/keys.json" | grep -vx "$team" | tr '\n' '|')"
    others="${others%|}"
    if [ -n "$others" ]; then
      skip="^cpg_(${others,,})__.+$"
      graphs="$(printf '%s\n' "$graphs" | grep -vE "$skip" || true)"
    fi
  fi
  deadline=$(( SECONDS + CPG_BUDGET_SECS ))
  local q="MATCH (b:CpgBuildInfo) RETURN '#M#' + coalesce(toString(b.BUILT_AT),'<null>') + '|' + coalesce(toString(b.PROVENANCE),'<null>') + '|' + coalesce(toString(b.MARKER_ORIGIN),'<null>') + '|' + coalesce(toString(b.SOURCE_ORIGIN),'<null>') + '|' + coalesce(toString(b.SOURCE_COMMIT),'<null>') + '|' + coalesce(toString(b.SOURCE_TREE),'<null>') + '|' + coalesce(toString(b.SOURCE_DIRTY),'<null>') AS m"
  while IFS= read -r g; do
    [ -z "$g" ] && continue
    if [ $(( SECONDS + 2 )) -gt "$deadline" ]; then   # a query may take its full 2s
      unassessed+=("$g and any later graphs (time budget spent; not checked)"); break
    fi
    out="$(timeout 2 redis-cli --raw -h 127.0.0.1 -p "$FALKORDB_PORT" GRAPH.RO_QUERY "$g" "$q" 2>&1)"
    first="$(printf '%s\n' "$out" | head -n1)"
    if [ "$first" != "m" ]; then
      unassessed+=("$g: marker unreadable ($(printf '%s' "$first" | cut -c1-80)); it may be mid-load")
      continue
    fi
    rows="$(printf '%s\n' "$out" | grep '^#M#' || true)"
    n="$(printf '%s' "$rows" | grep -c '^#M#' || true)"
    if [ "$n" -eq 0 ]; then
      unassessed+=("$g: no freshness marker, so no signal (freshness.md: treat as stale, and a graph mid-rebuild looks the same)")
      continue
    elif [ "$n" -gt 1 ]; then
      unassessed+=("$g: $n markers where freshness.md expects one, read them by hand")
      continue
    fi
    IFS='|' read -r bt prov mo origin commit tree dirty <<<"${rows#\#M\#}"
    if [ "$mo" != "<null>" ]; then
      if ! is_iso_ts "$bt"; then
        unassessed+=("$g: hand-written marker (BUILT_AT '$bt'), a frozen snapshot that is not rebuildable on demand, read its NOTE/STATUS")
      else
        unassessed+=("$g: hand-authored marker (provenance '$prov'): freshness.md requires reading its NOTE before check 0")
      fi
      continue
    fi
    if ! is_iso_ts "$bt"; then
      unassessed+=("$g: BUILT_AT '$bt' is not an ISO-8601 timestamp on a pipeline marker, read the whole node")
      continue
    fi
    case "$prov" in
      parse-root|source-origin) ;;
      none)
        unassessed+=("$g: provenance 'none' (no git identity), only parsedAt age applies, judge it by hand"); continue ;;
      "<null>")
        unassessed+=("$g: pre-2026-09-07 stamp (no provenance), check 0 unavailable, judge it by hand"); continue ;;
      *)
        unassessed+=("$g: provenance '$prov' is outside the closed set, so fail closed and read the whole node"); continue ;;
    esac
    if [ "$dirty" != "false" ]; then
      unassessed+=("$g: SOURCE_DIRTY is '$dirty', so check 0 is skipped (the graph matches no commit exactly)")
      continue
    fi
    if [ "$tree" = "<null>" ] || [ "$origin" = "<null>" ]; then
      unassessed+=("$g: no SOURCE_TREE/SOURCE_ORIGIN, so check 0 is unavailable")
      continue
    fi
    cur="$(cd "$REPO_DIR" && git rev-parse --verify -q "HEAD:./$origin" 2>/dev/null)"
    if [ -z "$cur" ]; then
      unassessed+=("$g: SOURCE_ORIGIN '$origin' does not resolve at HEAD")
      continue
    fi
    [ "$cur" = "$tree" ] && continue   # check 0: unchanged since capture, fresh
    cnt="?"
    if [ "$commit" != "<null>" ]; then
      cnt="$(cd "$REPO_DIR" && git log --oneline "$commit..HEAD" -- "$origin" 2>/dev/null | wc -l | tr -d ' ')"
    fi
    stale+=("$g: $origin changed since the build ($cnt commits since ${commit:0:8}; built $bt)")
  done <<<"$graphs"

  if [ "${#stale[@]}" -gt 0 ]; then
    local list; list="$(printf '\n- %s' "${stale[@]}")"
    say "CPG freshness, stale (rebuilds belong to graph-dba; none was started):$list"
    tell "CPG freshness at start (report only, nothing rebuilt). STALE:$list
Before a unit leans on one of these, ask graph-dba to rebuild it (the \`ccg-impact-brief\` playbook)."
  fi
  if [ "${#unassessed[@]}" -gt 0 ]; then
    local list; list="$(printf '\n- %s' "${unassessed[@]}")"
    say "CPG freshness, not assessed automatically:$list"
    tell "CPG freshness at start. NOT ASSESSED (so not fresh):$list
Apply skills/cpg-analysis/references/freshness.md by hand before a unit relies on one of these."
  fi
}
if ! command -v redis-cli >/dev/null 2>&1; then
  tell "CPG freshness was not checked: redis-cli is not installed."
elif [ "$(timeout 2 redis-cli -h 127.0.0.1 -p "$FALKORDB_PORT" ping 2>&1)" = PONG ]; then
  cpg_check
else
  tell "CPG freshness was not checked: the main database does not answer yet. Run ~/.claude/agents/teco/hooks/ensure-environment.sh </dev/null again once it is up."
fi

[ "${#ctx[@]}" -eq 0 ] && exit 0

json_escape() {
  local s; s="$(printf '%s' "$1" | tr -d '\000-\010\013\014\016-\037')"
  s=${s//\\/\\\\}; s=${s//\"/\\\"}; s=${s//$'\n'/\\n}; s=${s//$'\t'/\\t}; s=${s//$'\r'/}
  printf '%s' "$s"
}
sm=""
if [ "${#msgs[@]}" -gt 0 ]; then
  sm="$(printf '%s\n' "${msgs[@]}")"; sm="\"systemMessage\": \"$(json_escape "$sm")\", "
fi
ac="$(printf '%s\n' "${ctx[@]}")"
printf '{%s"hookSpecificOutput": {"hookEventName": "SessionStart", "additionalContext": "%s"}}\n' \
  "$sm" "$(json_escape "$ac")"
exit 0
