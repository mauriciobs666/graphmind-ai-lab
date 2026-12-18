#!/usr/bin/env bash
# test-guard-path-writes.sh — path-normalisation tests for the two Write/Edit guard cores
# (guard-doc-writes.sh allow list, guard-broad-write.sh deny list), driven through every
# real agent wrapper in claude/*/hooks/ with synthetic hook JSON on stdin.
# Run: bash claude/scripts/test-guard-path-writes.sh   (exit 0 = all pass)
# Decision vocabulary: allow | ask | none (no output). Needs python3 (builds the JSON).
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CL="$(dirname "$HERE")"
pass=0; fail=0
# Sandbox under $HOME (not /tmp, which the doc core always allows). Every wrapper runs with it as
# the PROCESS cwd, so a relative path that wrongly ignores the hook-input `cwd` cannot land in /tmp.
SB="$(mktemp -d "$HOME/.guard-path-test.XXXXXX")" || exit 2
trap 'rm -rf "$SB"' EXIT

# decide <wrapper> <file_path> [cwd] -> sets DEC (allow|ask|none) and RC (no subshell)
decide() {
  local json out
  json="$(python3 -c 'import json,sys
d={"tool_input":{"file_path":sys.argv[1]}}
if len(sys.argv)>2 and sys.argv[2]: d["cwd"]=sys.argv[2]
print(json.dumps(d))' "$2" "${3:-}")"
  out="$(cd "$SB" && printf '%s' "$json" | bash "$1" 2>/dev/null)"; RC=$?
  case "$out" in
    *'"permissionDecision":"allow"'*) DEC=allow ;;
    *'"permissionDecision":"ask"'*)   DEC=ask ;;
    '')                               DEC=none ;;
    *)                                DEC="other:$out" ;;
  esac
}

# expect <label> <want> <wrapper> <path> [cwd]
expect() {
  local label="$1" want="$2" got
  decide "$3" "$4" "${5:-}"; got="$DEC"
  if [ "$got" = "$want" ] && [ "$RC" = 0 ]; then pass=$((pass+1))
  else fail=$((fail+1)); echo "FAIL [$label] $(basename "$3") path='$4' cwd='${5:-}': want $want got $got (rc=$RC)"; fi
}

# ---- doc-write core: wrapper | allowed prefix | in-remit file | mismatch decision
DOC=(
  "$CL/analyst/hooks/guard-review-doc-writes.sh|docs/reviews|docs/reviews/a.md|ask"
  "$CL/architect/hooks/guard-plan-doc-writes.sh|docs/plans|docs/plans/a.md|ask"
  "$CL/data-scientist/hooks/guard-ds-doc-writes.sh|docs/plans|docs/plans/a.md|ask"
  "$CL/security-expert/hooks/guard-review-doc-writes.sh|docs/reviews|docs/reviews/a.md|ask"
  "$CL/qa-engineer/hooks/guard-qa-doc-writes.sh|docs/test-plans|docs/test-plans/a.md|none"
  "$CL/cobb/hooks/guard-cobb-topic-writes.sh|claude/foo|claude/foo/a.md|ask"
)
R=/r
for row in "${DOC[@]}"; do
  IFS='|' read -r w pre ok miss <<<"$row"
  # positive controls: real allowed path, absolute and relative; real mismatch still mismatches
  expect doc-ok-abs      allow "$w" "$R/$ok"
  expect doc-ok-rel      allow "$w" "$ok" "$R"
  expect doc-ok-rel-cwd  allow "$w" "a.md" "$R/$pre"
  expect doc-ok-tmp      allow "$w" "/tmp/x/a.txt"
  expect doc-miss-abs    "$miss" "$w" "$R/src/a.py"
  expect doc-miss-rel    "$miss" "$w" "src/a.py" "$R"
  # a `..` that stays inside the allowed area still allows
  expect doc-inner-dotdot allow "$w" "$R/$pre/x/../a.md"
  expect doc-up-and-back  allow "$w" "../$ok" "$R/src"
  # escapes
  expect doc-esc-abs     "$miss" "$w" "$R/$pre/../../src/a.md"
  expect doc-esc-rel     "$miss" "$w" "$pre/../../src/a.md" "$R"
  expect doc-esc-relcwd  "$miss" "$w" "../../src/a.md" "$R/$pre"
  expect doc-esc-tmp     "$miss" "$w" "/tmp/../etc/passwd"
  expect doc-esc-tmp2    "$miss" "$w" "/tmp/x/../../etc/passwd"
done

# ---- broad-write core: deny list; wrappers share one list
BROAD=("$CL/coder/hooks/guard-coder-broad-write.sh" "$CL/tdd-engineer/hooks/guard-tdd-broad-write.sh")
for w in "${BROAD[@]}"; do
  expect br-ask-abs      ask   "$w" "$R/docs/plans/a.md"
  expect br-ask-rel      ask   "$w" "docs/plans/a.md" "$R"
  expect br-ask-claude   ask   "$w" "$R/claude/foo/a.md"
  expect br-allow-abs    allow "$w" "$R/src/a.py"
  expect br-allow-rel    allow "$w" "src/a.py" "$R"
  expect br-allow-outside allow "$w" "/etc/hosts"
  # `..` that resolves INTO a listed area must ask
  expect br-into-abs     ask   "$w" "$R/docs/x/../plans/a.md"
  expect br-into-rel     ask   "$w" "docs/x/../plans/a.md" "$R"
  expect br-into-relcwd  ask   "$w" "../plans/a.md" "$R/docs/x"
  expect br-into-claude  ask   "$w" "$R/src/../claude/foo/a.md"
  # `..` that resolves OUT of a listed area must allow
  expect br-out-abs      allow "$w" "$R/docs/plans/../../src/a.md"
  expect br-out-rel      allow "$w" "docs/plans/../../src/a.md" "$R"
  expect br-out-relcwd   allow "$w" "../../src/a.md" "$R/docs/plans"
done

# ---- symlinks resolve (sandbox under $HOME so /tmp/* does not mask results)
mkdir -p "$SB/docs/reviews" "$SB/src" "$SB/docs/plans"
ln -s ../../src "$SB/docs/reviews/lnk"      # inside reviews, points at src
ln -s ../docs/plans "$SB/src/plnk"          # inside src, points at docs/plans
expect sym-doc-out   ask   "$CL/analyst/hooks/guard-review-doc-writes.sh" "$SB/docs/reviews/lnk/a.py"
expect sym-doc-in    allow "$CL/analyst/hooks/guard-review-doc-writes.sh" "$SB/docs/reviews/a.md"
expect sym-br-into   ask   "$CL/coder/hooks/guard-coder-broad-write.sh"   "$SB/src/plnk/a.md"
expect sym-br-plain  allow "$CL/coder/hooks/guard-coder-broad-write.sh"   "$SB/src/a.py"

# ---- dash-leading relative path with no cwd: `--` must reach realpath, else it errors on the
# "option" and the raw text is matched (an escape allowed / an out-of-list path asked)
expect dash-doc   ask   "$CL/analyst/hooks/guard-review-doc-writes.sh" "-e/../docs/reviews/../../src/a.md"
expect dash-doc-ok allow "$CL/analyst/hooks/guard-review-doc-writes.sh" "-e/../docs/reviews/a.md"
for w in "${BROAD[@]}"; do
  expect dash-broad allow "$w" "-e/docs/plans/../../src/a.md"
done

# ---- emitted JSON stays valid for paths with control characters, quote, backslash (an invalid
# `ask` could be ignored by the harness = a bypass). Round-trips the path through json.loads.
json_roundtrip() { # <label> <wrapper> <path> <want decision>
  local out
  out="$(python3 -c 'import json,sys;print(json.dumps({"tool_input":{"file_path":sys.argv[1]}}))' "$3" | (cd "$SB" && bash "$2" 2>/dev/null))"
  if printf '%s' "$out" | python3 -c 'import json,sys
d=json.load(sys.stdin)["hookSpecificOutput"]
assert d["permissionDecision"]==sys.argv[1], d
assert sys.argv[2] in d["permissionDecisionReason"], d' "$4" "$3" 2>/dev/null; then pass=$((pass+1))
  else fail=$((fail+1)); echo "FAIL [$1] $(basename "$2") invalid/incorrect JSON for path ${3@Q}: $out"; fi
}
NL=$'\n'; TAB=$'\t'; CR=$'\r'; C1=$'\001'
for w in "$CL/analyst/hooks/guard-review-doc-writes.sh" "$CL/cobb/hooks/guard-cobb-topic-writes.sh"; do
  for ch in "$NL" "$TAB" "$CR" "$C1"; do
    json_roundtrip json-doc-ask "$w" "/r/src/a${ch}b.py" ask
  done
  json_roundtrip json-doc-quote "$w" '/r/src/a"b\c.py' ask
done
json_roundtrip json-doc-allow "$CL/analyst/hooks/guard-review-doc-writes.sh" "/r/docs/reviews/a${NL}b.md" allow
for w in "${BROAD[@]}"; do
  for ch in "$NL" "$TAB" "$CR" "$C1"; do
    json_roundtrip json-broad-ask "$w" "/r/docs/plans/a${ch}b.md" ask
  done
  json_roundtrip json-broad-quote "$w" '/r/docs/plans/a"b\c.md' ask
done

# ---- a hostile 200 KB path (quotes, backslashes, newlines, C0 bytes) must be answered fast: a
# quadratic escape would stall past the hook timeout, and a timeout is a bypass. Bound is generous.
# Files, not argv: one argument is capped near 128 KB.
big_timed() { # <label> <wrapper> <path prefix>
  local t0 t1 el
  python3 -c 'import json,sys
p=sys.argv[1]+("a\"\\\n\x01\x1f"*28000)
json.dump({"tool_input":{"file_path":p}},open(sys.argv[2],"w"))' "$3" "$SB/big.json"
  t0=$(date +%s.%N)
  (cd "$SB" && bash "$2" <"$SB/big.json" >"$SB/big.out" 2>/dev/null)
  t1=$(date +%s.%N)
  el="$(python3 -c 'import sys;print(float(sys.argv[2])-float(sys.argv[1]))' "$t0" "$t1")"
  if python3 -c 'import json,sys
d=json.load(open(sys.argv[1]))["hookSpecificOutput"]
p=json.load(open(sys.argv[2]))["tool_input"]["file_path"]
assert d["permissionDecision"]=="ask" and p in d["permissionDecisionReason"]
assert float(sys.argv[3])<3, sys.argv[3]' "$SB/big.out" "$SB/big.json" "$el" 2>/dev/null; then pass=$((pass+1))
  else fail=$((fail+1)); echo "FAIL [$1] $(basename "$2") 200 KB path: took ${el}s (bound 3s) or output not valid JSON"; fi
}
big_timed big-doc   "$CL/analyst/hooks/guard-review-doc-writes.sh" /r/src/
big_timed big-broad "${BROAD[0]}" /r/docs/plans/

# ---- contract kept: fail-open without a path, exit 0 on any hook input, on_mismatch pass
for w in "$CL/analyst/hooks/guard-review-doc-writes.sh" "${BROAD[0]}"; do
  out="$(printf '%s' '{"tool_input":{}}' | bash "$w" 2>/dev/null)"; rc=$?
  if [ -z "$out" ] && [ $rc = 0 ]; then pass=$((pass+1)); else fail=$((fail+1)); echo "FAIL no-path fail-open $(basename "$w")"; fi
  out="$(printf '%s' 'not json' | bash "$w" 2>/dev/null)"; rc=$?
  if [ -z "$out" ] && [ $rc = 0 ]; then pass=$((pass+1)); else fail=$((fail+1)); echo "FAIL bad-json fail-open $(basename "$w")"; fi
done

# ---- extraction fallbacks: no jq on PATH (python3 path), and a jq shim (jq path)
BIN="$SB/bin-nojq"; mkdir -p "$BIN"
for t in bash python3 realpath dirname readlink cat sed date env; do p="$(command -v $t)" && ln -sf "$p" "$BIN/$t"; done
run_with_path() { # <PATH> <wrapper> <json>
  (cd "$SB" && PATH="$1" bash "$2" <<<"$3" 2>/dev/null); }
OUT="$(run_with_path "$BIN" "$CL/analyst/hooks/guard-review-doc-writes.sh" '{"tool_input":{"file_path":"/r/docs/reviews/../../src/a.md"}}')"
case "$OUT" in *'"ask"'*) pass=$((pass+1));; *) fail=$((fail+1)); echo "FAIL no-jq python3 path: escape not asked: $OUT";; esac
OUT="$(run_with_path "$BIN" "$CL/analyst/hooks/guard-review-doc-writes.sh" '{"tool_input":{"file_path":"a.md"},"cwd":"/r/docs/reviews"}')"
case "$OUT" in *'"allow"'*) pass=$((pass+1));; *) fail=$((fail+1)); echo "FAIL no-jq python3 path: relative+cwd: $OUT";; esac
OUT="$(run_with_path "$BIN" "${BROAD[0]}" '{"tool_input":{"file_path":"/r/docs/x/../plans/a.md"}}')"
case "$OUT" in *'"ask"'*) pass=$((pass+1));; *) fail=$((fail+1)); echo "FAIL no-jq python3 path: broad into-listed: $OUT";; esac
# jq shim: answers the two filters the cores use by delegating to python3 (tests the jq branch's glue)
if command -v jq >/dev/null 2>&1; then JQBIN=""; else
  JQBIN="$SB/bin-jq"; mkdir -p "$JQBIN"; cp -P "$BIN"/* "$JQBIN"/
  cat >"$JQBIN/jq" <<'SH'
#!/usr/bin/env bash
# minimal jq stand-in: jq -r '.a.b // empty' | jq -r '.cwd // empty'
f="${@: -1}"
exec python3 -c 'import sys,json
d=json.load(sys.stdin)
for k in sys.argv[1].replace(" // empty","").strip(".").split("."):
    d=d.get(k) if isinstance(d,dict) else None
if d: print(d)' "$f"
SH
  chmod +x "$JQBIN/jq"
  OUT="$(run_with_path "$JQBIN" "$CL/analyst/hooks/guard-review-doc-writes.sh" '{"tool_input":{"file_path":"/r/docs/reviews/../../src/a.md"}}')"
  case "$OUT" in *'"ask"'*) pass=$((pass+1));; *) fail=$((fail+1)); echo "FAIL jq-shim path: escape not asked: $OUT";; esac
  OUT="$(run_with_path "$JQBIN" "$CL/analyst/hooks/guard-review-doc-writes.sh" '{"tool_input":{"file_path":"a.md"},"cwd":"/r/docs/reviews"}')"
  case "$OUT" in *'"allow"'*) pass=$((pass+1));; *) fail=$((fail+1)); echo "FAIL jq-shim path: relative+cwd: $OUT";; esac
  OUT="$(run_with_path "$JQBIN" "${BROAD[0]}" '{"tool_input":{"file_path":"../plans/a.md"},"cwd":"/r/docs/x"}')"
  case "$OUT" in *'"ask"'*) pass=$((pass+1));; *) fail=$((fail+1)); echo "FAIL jq-shim path: broad relative+cwd: $OUT";; esac
fi

echo "passed=$pass failed=$fail"
[ "$fail" = 0 ]
