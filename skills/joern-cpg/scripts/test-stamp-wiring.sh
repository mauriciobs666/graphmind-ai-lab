#!/usr/bin/env bash
# test-stamp-wiring.sh — regression test for the CpgBuildInfo stamp block in
# pipeline.sh. Run it: skills/joern-cpg/scripts/test-stamp-wiring.sh
#
# WHY THIS EXISTS. The stamp's correctness was verified three times at the wrong
# altitude. The Cypher construct was executed against a live FalkorDB; the bash
# helpers were exercised in isolation; both passed — and the shipped pipeline was
# broken anyway, because `pipeline.sh` called cpg_provenance_stamp inside `$(…)`
# and the subshell discarded the allow-list the next assertion depends on. Every
# `--load` build would have failed after a multi-hour parse, with the marker
# already replaced, under a message saying the condition was impossible.
#
# So this test drives THE ACTUAL LINES OF pipeline.sh — extracted between two
# anchors, never retyped — against a fake `redis-cli` that models FalkorDB's
# reply shapes. It needs no FalkorDB, writes to no graph, and takes under a
# second. What it protects is the CALL PATH, which is the level every previous
# check skipped.
#
# AND THEN THE FIRST VERSION OF THIS FILE REPEATED THE MISTAKE ONE LEVEL UP.
# Its oracle was `rc == 0 -> PASS`, else scrape stray key names out of the
# output. It never asked WHICH non-zero, and never asked whether the failure
# branch had finished. So deleting `replay_stamp`'s definition — the exact
# defect the file was written to close — left all six cases green: the case was
# aborting at rc 127 on `replay_stamp: command not found`, and the scrape still
# found its expected key among the lines printed before the abort. The harness
# was sound and the oracle was soft, which is the same failure as before wearing
# a different hat. Hence, now, per case: an EXACT expected exit code, and — for
# every case that is supposed to fail — a POSITIVE assertion that the branch
# actually reached its end and printed the rendered stamp.
#
# It deliberately does NOT test the Cypher semantics (whether `SET b = {…}`
# really replaces): the fake models that, it does not prove it. That half is
# graph-dba's executed probes, recorded in git-provenance.sh's docstring. This
# half is the wiring.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
FAIL=0

WORK="$(mktemp -d)"; trap 'rm -rf "$WORK"' EXIT

# ---- fake redis-cli: models the reply shapes the stamp block provokes --------
# State lives in $WORK/marker.keys (one key per line) and $WORK/parsed_at.
# MODE=correct         -> `SET b = {…}` replaces the property set (real semantics)
# MODE=merge           -> the SERVER merges instead of replacing (models a
#                         FalkorDB semantics change; the CLIENT emitting `+=` is
#                         modelled separately — see "derived from the query")
# MODE=stamp_rejected  -> the stamp write comes back as a Cypher error
# MODE=stamp_lost      -> the stamp write reports success but the marker keeps
#                         an OLDER build's PARSED_AT (the write did not land)
# MODE=stray_error     -> the stray read comes back as a BARE runtime error,
#                         which is what FalkorDB really returns and what
#                         redis-cli really exits 0 on
# MODE=stamp_bare_error -> the stamp WRITE comes back as a bare runtime error:
#                         no `errMsg:` prefix, no trailer, exit 0. The shape the
#                         old prefix blacklist in rq could not see, so the run
#                         walked past its own rejection and misdiagnosed it one
#                         assertion later.
# MODE=readback_error  -> the PARSED_AT READ-BACK errors. Distinct from
#                         stamp_lost: there the check ran and the marker was
#                         absent; here the check never ran, and saying "the
#                         stamp did not land" would be a claim about the graph
#                         with no evidence behind it.
#
# REPLY SHAPES ARE MEASURED, NOT IMAGINED. Probed read-only against the live
# instance 2026-09-08 (`GRAPH.RO_QUERY cpg_falkorchat`):
#   success        -> column header, rows, `Cached execution: 0`,
#                     `Query internal execution time: 0.525177 milliseconds`
#   runtime error  -> ONE bare line (`Unknown function 'x'`, `Type mismatch: …`),
#                     no header, no trailer, redis-cli exit 0
#   syntax error   -> one bare `errMsg: …` line, redis-cli exit 0
# The trailer is what pipeline.sh's stray read now requires, so the fake has to
# emit it or the whole suite would pass for the wrong reason.
cat > "$WORK/redis-cli" <<'FAKE'
#!/usr/bin/env bash
set -uo pipefail
q="${!#}"   # last arg is the query
ok_trailer() { echo "Cached execution: 0"; echo "Query internal execution time: 0.1 milliseconds"; }
case "$q" in
  *"MERGE (b:CpgBuildInfo)"*)
    if [ "${MODE:-correct}" = stamp_rejected ]; then
      # a bare `errMsg:` line, exit 0 — the shape a Cypher error really has
      echo "errMsg: Invalid input 'X': expected a clause line: 2, column: 1"; exit 0
    fi
    if [ "${MODE:-correct}" = stamp_bare_error ]; then
      # NO prefix at all, no trailer, exit 0 — measured against the live
      # instance 2026-09-09 (`Unknown function 'x'`, `Division by zero`,
      # `Query timed out` all arrive exactly like this)
      echo "Division by zero"; exit 0
    fi
    # keys of the map = lines of the form `NAME: value` whose value is not NULL
    new="$(printf '%s\n' "$q" | sed -nE 's/^[[:space:]]*([A-Z][A-Z0-9_]*): (.*)$/\1 \2/p' \
           | grep -v ' NULL,\?$' | sed 's/ .*//')"
    # MERGE-VS-REPLACE IS DERIVED FROM THE QUERY TEXT, not only from MODE. `SET
    # b = {` is the replacing form; anything else the client might emit (`+=`, a
    # reversion to `b.X = …`) merges. Without this derivation the harness
    # dictated the semantics it was supposed to be observing, and changing
    # git-provenance.sh's emitted Cypher to `SET b += {` passed the whole suite
    # green — while pipeline.sh's own failure message tells the operator that a
    # `+=` reversion is one of the two things to go and check.
    qmode=merge
    case "$q" in *"SET b = {"*) qmode=replace ;; esac
    if [ "${MODE:-correct}" = merge ] || [ "$qmode" = merge ]; then
      cat "$WORK/marker.keys" > "$WORK/.tmp"; printf '%s\n' $new >> "$WORK/.tmp"
      sort -u "$WORK/.tmp" > "$WORK/marker.keys"
    else
      printf '%s\n' $new | sort -u > "$WORK/marker.keys"
    fi
    if [ "${MODE:-correct}" = stamp_lost ]; then
      echo "2026-01-01T00:00:00Z" > "$WORK/parsed_at"
    else
      printf '%s\n' "$q" | sed -nE 's/^[[:space:]]*PARSED_AT: "([^"]*)".*/\1/p' > "$WORK/parsed_at"
    fi
    echo "Properties set: 8"; ok_trailer; exit 0 ;;
  *"RETURN b.PARSED_AT"*)
    if [ "${MODE:-correct}" = readback_error ]; then
      echo "Unknown function 'nosuchfunc'"; exit 0   # bare, no trailer, exit 0
    fi
    echo "b.PARSED_AT"; cat "$WORK/parsed_at"; ok_trailer; exit 0 ;;
  *"UNWIND keys(b)"*)
    if [ "${MODE:-correct}" = stray_error ]; then
      # BARE, no `errMsg:` prefix, no trailer, exit 0 — measured, not invented
      echo "Type mismatch: expected Map, Node, Edge, or Null but was String"; exit 0
    fi
    allow="$(printf '%s\n' "$q" | sed -nE "s/.*NOT k IN \[(.*)\].*/\1/p" | tr -d "'" | tr ',' ' ')"
    echo "stray"
    while read -r k; do
      [ -n "$k" ] || continue
      hit=0; for a in $allow; do [ "$a" = "$k" ] && hit=1; done
      [ "$hit" = 0 ] && echo "STRAY_KEY=$k"
    done < "$WORK/marker.keys"
    ok_trailer
    exit 0 ;;
esac
echo "errMsg: fake redis-cli got an unmodelled query"; exit 0
FAKE
chmod +x "$WORK/redis-cli"
export WORK PATH="$WORK:$PATH"

# ---- the block under test, lifted verbatim from pipeline.sh ------------------
START='  BUILT_AT="$(date -u +%Y-%m-%dT%H:%M:%SZ)"'
END='  echo "pipeline: stamp verified by read-back." >&2'
BLOCK="$(awk -v s="$START" -v e="$END" '$0==s{f=1} f{print} $0==e{exit}' "$HERE/pipeline.sh")"
if [ -z "$BLOCK" ]; then
  echo "FAIL: could not extract the stamp block from pipeline.sh (START anchor moved)"; exit 1
fi
# Losing the END anchor is otherwise diagnosed as `syntax error near unexpected
# token 'fi'`, because extraction runs on to the file-closing `fi`. Correct
# outcome, misleading message; say what actually happened.
case "$BLOCK" in
  *"$END"*) ;;
  *) echo "FAIL: the extracted block never reaches the END anchor (it moved or was reworded)"; exit 1 ;;
esac
case "$BLOCK" in
  *'cpg_provenance_stray_query'*) ;;
  *) echo "FAIL: extracted block does not contain the stray assertion"; exit 1 ;;
esac

# run_block <mode> <provenance> <extra bash appended to the block>
#   Prints the run's merged stdout+stderr and EXITS WITH THE BLOCK'S OWN rc.
#   It has to be the exit status, not a global: the caller reads this through
#   `$(…)`, and a subshell discards an assignment — which is the very defect
#   this whole test file exists to catch, and which it hit here on first run.
run_block() {
  local mode="$1" prov="$2" extra="$3" out rc
  out="$(
    MODE="$mode" bash -c '
      set -euo pipefail
      . "'"$HERE"'/git-provenance.sh"
      HOST=localhost; PORT=6379; GRAPH=cpg_fake; SRC=/src
      PARSED_AT=2026-09-08T07:00:00Z; PROVENANCE="'"$prov"'"
      # cpg_provenance_capture ALWAYS initialises these four, to "" when it
      # fails — pipeline.sh log lines index them without a default, so an
      # unset one is a `set -u` abort. Mirror that contract exactly.
      CPG_SOURCE_ORIGIN=""; CPG_SOURCE_COMMIT=""; CPG_SOURCE_TREE=""; CPG_SOURCE_DIRTY=""
      if [ "$PROVENANCE" != none ]; then
        CPG_SOURCE_ORIGIN=falkor-chat/server; CPG_SOURCE_COMMIT=aaaa; CPG_SOURCE_TREE=bbbb; CPG_SOURCE_DIRTY=false
      fi
      '"$BLOCK"'
      '"$extra"'
    ' 2>&1
  )"; rc=$?
  printf '%s' "$out"
  return "$rc"
}

# run_case <name> <mode> <initial marker keys> <provenance> <expect_rc> <expect> [must-contain]…
#   <expect>  PASS, or the stray key names the run is supposed to report
#   THE EXIT CODE IS ASSERTED EXACTLY. `non-zero` is not an assertion: rc 127
#   from an undefined function is non-zero and means the branch never ran.
run_case() {
  local name="$1" mode="$2" initial="$3" prov="$4" expect_rc="$5" expect="$6"; shift 6
  local out rc got problems="" want
  printf '%s\n' $initial | sort -u > "$WORK/marker.keys"; : > "$WORK/parsed_at"
  # the wiring assertion this whole file exists for, appended after the block
  out="$(run_block "$mode" "$prov" 'echo "ALLOWLIST=[${CPG_STAMPED_KEYS:-<UNSET>}]"')"; rc=$?

  [ "$rc" = "$expect_rc" ] || problems="${problems}rc: expected $expect_rc, got $rc"$'\n'
  if [ "$rc" -eq 0 ]; then got=PASS; else
    got="$(printf '%s\n' "$out" | sed -n 's/^pipeline:   \([A-Z][A-Z0-9_]*\)$/\1/p' | tr '\n' ' ' | sed 's/ $//')"
    [ -n "$got" ] || got="FAILED(rc=$rc)"
  fi
  [ "$got" = "$expect" ] || problems="${problems}outcome: expected [$expect], got [$got]"$'\n'

  # POSITIVE assertion on every modelled failure: the branch has to have REACHED
  # ITS END and printed the rendered stamp. Without this a case can "fail
  # correctly" by aborting early — which is exactly how deleting replay_stamp
  # stayed green.
  if [ "$expect_rc" != 0 ]; then
    case "$out" in
      *"--- begin stamp ---"*) ;;
      *) problems="${problems}the failure branch printed no '--- begin stamp ---' block"$'\n' ;;
    esac
    printf '%s\n' "$out" | grep -q '^MERGE (b:CpgBuildInfo)$' \
      || problems="${problems}the printed block does not carry the stamp Cypher"$'\n'
  fi
  for want in "$@"; do
    case "$out" in
      *"$want"*) ;;
      *) problems="${problems}output lacks: $want"$'\n' ;;
    esac
  done

  if [ -z "$problems" ]; then
    echo "  PASS  $name  -> rc=$rc $got"
  else
    echo "  FAIL  $name"
    printf '%s' "$problems" | sed 's/^/          /'
    printf '%s\n' "$out" | sed 's/^/        | /'; FAIL=1
  fi
  printf '%s\n' "$out" | grep -o 'ALLOWLIST=\[[^]]*\]' | sed 's/^/        /'
}

P8="BUILT_AT PARSED_AT SOURCE_PATH PROVENANCE SOURCE_ORIGIN SOURCE_COMMIT SOURCE_TREE SOURCE_DIRTY"

echo "stamp wiring:"
run_case "correct replace over a hand-authored marker" correct "$P8 MARKER_ORIGIN NOTE MARKER_EVIDENCE" parse-root 0 PASS
run_case "correct replace, provenance=none"            correct "$P8 MARKER_ORIGIN NOTE"                 none      0 PASS
# THE TWO STRAY-KEY CASES ALSO PIN show_stamp's WORDING, for the same reason the
# two did-not-land cases below pin replay_stamp's: this is the branch the whole
# stray assertion exists to reach, and the stamp HAS landed by the time it fires,
# so advice to re-send it would contradict the branch's own first line. Without
# the argument, reverting this branch to `replay_stamp` passed the suite green
# (measured 2026-09-10) — reinstating exactly the self-contradiction the
# show_stamp/replay_stamp split was introduced to remove.
run_case "regression: merge semantics, foreign key"    merge   "$P8 MARKER_EVIDENCE"                    parse-root 1 MARKER_EVIDENCE \
  "the stamp is NOT what needs"
run_case "regression: merge, pipeline-clean marker"    merge   "$P8"                                    parse-root 0 PASS
run_case "subsumption: stale SOURCE_* under none"      merge   "$P8"                                    none      1 "SOURCE_COMMIT SOURCE_DIRTY SOURCE_ORIGIN SOURCE_TREE" \
  "the stamp is NOT what needs"

# The two branches where the stamp did NOT land. These are the only branches in
# which re-sending the Cypher is the fix, and until 2026-09-08 they were the two
# that did not print it — the replay was wired into the three branches that had
# already read the stamp back. So assert the WORDING, not just the exit code:
# a branch that tells the operator to re-send must be a branch where re-sending
# helps.
#
# `GRAPH.QUERY cpg_fake` PINS THE ADVICE BODY, not just the lead-in. Advice to
# re-send a WRITE via GRAPH.RO_QUERY passed the suite green (measured
# 2026-09-10): every string asserted here came from print_stamp's lead-in, and
# nothing looked at the command the operator is told to run. The bound of this
# one argument: it discriminates the read command from the write command at this
# call site, and NOTHING ELSE about the line. Measured, not reasoned — rewriting
# the port to 9999, and replacing `$(cat <file>)` with a nonsense token, both
# pass the suite green.
run_case "stamp rejected by FalkorDB"                  stamp_rejected "$P8" parse-root 1 "FAILED(rc=1)" \
  "only the provenance marker is missing" "does NOT need repeating — only the stamp does" \
  "GRAPH.QUERY cpg_fake"
run_case "stamp write did not land"                    stamp_lost     "$P8" parse-root 1 "FAILED(rc=1)" \
  "the freshness stamp did not land" "does NOT need repeating — only the stamp does" \
  "GRAPH.QUERY cpg_fake"

# ---- THE SERVER'S OWN REPLY TEXT, on all three branches that echo one --------
# Three branches print what FalkorDB actually said — the stamp write's rejection
# (`${STAMP_OUT}`), the read-back's (`${STAMP_BACK}`), and the stray read's
# (`${STRAY_BACK}`). Reaching the right branch is not the same as telling the
# operator WHY, and until 2026-09-10 NONE of the three echoes was asserted:
# deleting any one of them left the suite green (measured; the branch wording
# carried every case). So each of the three cases below asserts the exact string
# its fake emits.
#
# THE BOUND, measured rather than reasoned out (the first draft of this comment
# got it wrong in both directions, so the two mutants are named):
#   * IT DOES pin that the branch echoed ITS OWN variable. Swapping the stamp
#     branch's `${STAMP_OUT}` for `${STRAY_BACK}` FAILS the case — the other two
#     are unset at that point and render `<no reply>`, so a cross-wired echo
#     cannot borrow another branch's text.
#   * IT DOES NOT pin the STREAM. Dropping `>&2` from the echo passes green,
#     because run_block merges stdout and stderr. Nor does it pin the label the
#     text is printed under, or where in the branch it appears.
# Worth the argument anyway: the whole point of these branches is the CAUSE, and
# a cause that is computed and then dropped is the defect the read-back split was
# fixed for, one echo further down.
#
# The stray read comes back as a BARE runtime error. redis-cli exits 0, the
# reply carries no STRAY_KEY= and matches none of the error prefixes rq used to
# gate on, so before the positive trailer requirement this reported "stamp
# verified by read-back" over a marker that was never checked.
run_case "stray read returns a bare runtime error"     stray_error    "$P8" parse-root 1 "FAILED(rc=1)" \
  "could not verify the marker's property list" "the stamp is NOT what needs" \
  "Type mismatch: expected Map, Node, Edge, or Null but was String"

# THE TWO CASES rq's PREFIX BLACKLIST COULD NOT SEE (K-009, fixed 2026-09-09 by
# gating on the statistics trailer instead). Neither is asserted on the exit code
# alone: both exited 1 before the fix too, by falling through to a LATER
# assertion and reporting that one's finding. What changed is WHICH branch fires,
# so what is asserted is the branch's own wording.
#
# 1. The stamp write is rejected with no recognisable prefix. Before the fix rq
#    returned 0, the run walked past its own rejection, and the read-back below
#    reported "the freshness stamp did not land" — true, but describing the
#    symptom two steps downstream of the cause it had already been handed.
#    OF ITS FIRST THREE must-contain STRINGS, ONLY THE FIRST TWO PIN THE FIX. The
#    third is printed by replay_stamp, which the pre-fix code also reaches — via
#    the read-back branch — so the mutation run's `output lacks:` list names only
#    the other two. It is kept as a check that the branch reached its end, not as
#    a discriminator; do not read it as one. The fourth is a reply-text
#    assertion — see the block above the stray case.
run_case "stamp rejected, no error prefix"             stamp_bare_error "$P8" parse-root 1 "FAILED(rc=1)" \
  "FalkorDB rejected the freshness stamp" "only the provenance marker is missing" \
  "does NOT need repeating — only the stamp does" "Division by zero"
# 2. The read-back query itself errors. Before the fix (`|| true`, judged on text
#    alone) this was indistinguishable from a marker that is genuinely absent,
#    and the run asserted the stamp "did not land" — a statement about the graph
#    from a check that never reached it.
run_case "read-back query itself errors"               readback_error  "$P8" parse-root 1 "FAILED(rc=1)" \
  "could not read the freshness stamp back" "says NOTHING about" \
  "whether the stamp landed is UNKNOWN" "Unknown function 'nosuchfunc'"

# ---- P6-5(a): the stray query's own empty-allow-list refusal -----------------
# git-provenance.sh calls this one of "two mechanisms" protecting the
# allow-list. It is unreachable through the block — the call-site guard fires
# first — so deleting it was invisible to every case above. Call it directly.
#
# BOTH SHAPES, and the second is the one that matters. `unset` is killed by
# `set -u` whether the guard exists or not, so a test that only unsets proves
# nothing about the guard; SET-BUT-EMPTY is what a caller actually produces
# (cpg_provenance_stamp assigns CPG_STAMPED_KEYS="" before its first _cpg_prop),
# and with the guard gone it renders `NOT k IN []` and returns 0 — every
# property a stray, reported as a finding about the graph.
echo "stray-query guard (direct call, allow-list unusable):"
for shape in 'unset CPG_STAMPED_KEYS' 'CPG_STAMPED_KEYS=""'; do
  sq_out="$(bash -c '
      set -uo pipefail
      . "'"$HERE"'/git-provenance.sh"
      '"$shape"'
      cpg_provenance_stray_query
    ' 2>&1)"; sq_rc=$?
  sq_bad=""
  [ "$sq_rc" = 1 ] || sq_bad="expected rc 1, got $sq_rc"
  case "$sq_out" in *"CPG_STAMPED_KEYS is empty"*) ;; *) sq_bad="${sq_bad:+"$sq_bad; "}no refusal naming CPG_STAMPED_KEYS" ;; esac
  case "$sq_out" in *"NOT k IN []"*) sq_bad="${sq_bad:+"$sq_bad; "}it EMITTED a query with an empty allow-list" ;; esac
  if [ -z "$sq_bad" ]; then
    echo "  PASS  [$shape] refuses to emit a query that would call every property a stray"
  else
    echo "  FAIL  [$shape] $sq_bad"
    printf '%s\n' "$sq_out" | sed 's/^/        | /'; FAIL=1
  fi
done

# ---- rq's command precondition, checked STATICALLY over pipeline.sh ---------
# rq judges a reply by the GRAPH.QUERY/GRAPH.RO_QUERY statistics trailer, which
# no other command emits — GRAPH.DELETE answers a bare `OK`. That is a
# precondition on CALLING rq, and it deliberately is not enforced inside rq: a
# runtime `return 2` is invisible to every `if ! VAR="$(rq …)"` call site (which
# collapses 1 and 2 into one branch, and then reports the failure as the
# SERVER's), and a runtime `exit 2` cannot escape the `$(…)` subshell at all.
# The guard that was tried there could not be reddened by any test — removing it
# left this suite byte-identical — so it was replaced by this check, which can.
#
# WHAT THIS CHECK DOES, EXACTLY. The sentence below is the whole claim, and it
# describes the MECHANISM rather than an intent:
#
#     On each LOGICAL line of pipeline.sh — backslash continuations joined —
#     that is not a whole-line comment and that contains `rq` followed by
#     whitespace, every run of characters matching /GRAPH\.[A-Za-z_.]*/ must
#     upper-case to GRAPH.QUERY or GRAPH.RO_QUERY. No second argument at all is
#     fine: rq defaults to GRAPH.QUERY.
#
# THEREFORE IT CANNOT SEE — and this half is the load-bearing half, because this
# check is the FOURTH generation of ONE defect (a guard whose stated reach
# exceeds its mechanism), and each of the previous three was closed by widening
# the body and leaving the sentence alone:
#   * a command that is not one contiguous `GRAPH.<word>` run of characters at
#     the call site — reaching rq through a variable or array element
#     (`rq "$Q" "$CMD"`), split by quote concatenation (`GRAPH".DELETE"`) or an
#     escaped dot (`GRAPH\.DELETE`), or NOT SPELLED `GRAPH.…` AT ALL: the token
#     regex is anchored on `GRAPH\.`, so `rq "$Q" PING` is a literal AND a
#     misuse AND invisible (form B15);
#   * a call site that does not spell `rq` on the same logical line as the
#     command — a wrapper function (`w() { rq "$@"; }` … `w "$Q" GRAPH.DELETE`).
# Nothing short of a shell parser closes those, so they are a DECISION and not
# an omission. IF YOU ADD AN rq CALL SITE WHOSE COMMAND IS NOT A LITERAL
# `GRAPH.<word>` AT THE SITE, THIS CHECK CHECKS NOTHING ABOUT IT: verify it by
# hand, and prefer writing the literal. "A literal" alone is too loose — that is
# how the sibling statement in pipeline.sh drifted, corrected 2026-09-09. Measured residual today: all 3 sites pass a literal or
# nothing, so the uncovered forms occur zero times in pipeline.sh.
#
# THE COST OF A MISS IS BOUNDED, and that is why the mechanism stops where it
# does. rq fails CLOSED on a non-query command twice over — the reply carries no
# trailer, so rc 1; and rq appends the cypher as a third argument, so a
# GRAPH.DELETE never even reaches its bare `OK`, it gets `ERR wrong number of
# arguments` (both observed 2026-09-09). A miss costs a FALSE FAILURE, never a
# false pass.
#
# The generation-three widening (2026-09-09) also fixed the anchor: it used to
# be `grep '\$(rq '` with an uppercase-only token match, so a bare-statement site
# and a lowercase `graph.delete` both scored `PASS all 3` — measured, not
# supposed. Generation four (this one) fixed the UNIT OF ANALYSIS: the reader
# was line-oriented and a shell call site is not, so `rq "$Q" \` + a continuation
# line put the command where nothing looked, with the count guard still seeing
# its 3 legitimate sites. Joining continuations can only ADD text to a scanned
# line, so it cannot create a new blind spot — only a false alarm.
#
# THE COVERAGE PROBE BELOW PINS BOTH HALVES OF THE CLAIM. It enumerates
# call-site forms along two axes, runs the DELIVERED reader over each, and
# asserts the observed disposition against the table. Widening the mechanism
# without rewriting the sentence above turns a `blind` row RED; that is the
# point of shipping it rather than running it once.

# rq_logical_lines <file> — `<first-physical-line>:<logical line>`, continuations
# joined WITH NOTHING BETWEEN THEM, which is what bash does. Joining with a space
# reads more naturally and is wrong: `GRAPH\` + `.DELETE` is one word to bash and
# would become `GRAPH .DELETE` here, matching no token — a blind spot created by
# the very fix that closed the last one (found by the probe below, form A15,
# while writing this comment). It is textual, so it also joins a trailing
# backslash that bash would read as an escaped character inside a quoted string;
# that direction only over-joins, and over-joining can only ADD text to a scanned
# line — never hide a token.
rq_logical_lines() {
  awk '{
    l = $0; cont = (l ~ /\\$/); sub(/\\$/, "", l)
    if (!pend) { start = NR; buf = l } else { buf = buf l }
    if (cont) { pend = 1; next }
    print start ":" buf; buf = ""; pend = 0
  }
  END { if (pend) print start ":" buf }' "$1"
}

# rq_scan <file> — THE DELIVERED READER, and the only copy of it. Prints one
# `<token>@<line>` per offending token, then `SITES=<n>`. The probe below runs
# THIS function; a probe over a re-typed reader would certify the wrong text.
rq_scan() {
  local rec lineno text tok n=0
  while IFS= read -r rec; do
    [ -n "$rec" ] || continue
    lineno="${rec%%:*}"; text="${rec#*:}"
    n=$((n + 1))
    for tok in $(printf '%s\n' "$text" | grep -oiE 'GRAPH\.[A-Z_.]*'); do
      # normalise before judging: redis-cli takes `graph.delete` as happily as
      # GRAPH.DELETE, so a case-sensitive allow-list is a hole, not a style choice.
      case "$(printf '%s' "$tok" | tr '[:lower:]' '[:upper:]')" in
        GRAPH.QUERY|GRAPH.RO_QUERY) ;;
        *) printf '%s@%s\n' "$tok" "$lineno" ;;
      esac
    done
  done < <(rq_logical_lines "$1" | grep -v '^[0-9]*: *#' | grep -E '(^|[^_[:alnum:]])rq[[:space:]]')
  printf 'SITES=%s\n' "$n"
}

echo "rq call-site precondition (static, over pipeline.sh):"
rq_out="$(rq_scan "$HERE/pipeline.sh")"
rq_n="$(printf '%s\n' "$rq_out" | sed -n 's/^SITES=//p')"
rq_bad="$(printf '%s\n' "$rq_out" | grep -v '^SITES=' | sed 's/@/ at pipeline.sh:/' | tr '\n' ';' | sed 's/;$//;s/;/; /g')"
if [ "$rq_n" -lt 3 ]; then
  echo "  FAIL  found only $rq_n rq call sites; pipeline.sh has 3, so the grep anchor moved and this checked nothing"; FAIL=1
elif [ -n "$rq_bad" ]; then
  echo "  FAIL  rq is called with a command whose reply carries no statistics trailer: $rq_bad"; FAIL=1
else
  echo "  PASS  all $rq_n rq call sites use GRAPH.QUERY or GRAPH.RO_QUERY"
fi

# ---- coverage probe: what can rq_scan NOT see? ------------------------------
# A mutation test asks "does my reproduction die?" — its enumeration is the
# author's imagination, which is how generations two, three and four of this
# defect each shipped green. This asks the opposite question, over the two axes
# a shell call site actually varies on:
#   A — invocation syntax (substitution, bare statement, pipeline, continuation,
#       brace/subshell group, eval, a wrapper function …)
#   B — how the command argument is SPELLED (case, quoting styles, quote
#       concatenation, an escaped dot, a variable, an array element, absent …)
# plus C — text that merely LOOKS like a call site. The axis lists are still
# hand-written (bash has no `ast` module to walk), so state them: what is NOT
# hand-written is each row's disposition. Every row is adjudicated twice —
# bash itself says whether rq really receives a non-query command (`misuse`),
# and rq_scan says whether it flags it (`flagged`) — so a mis-written snippet
# fails the probe instead of quietly certifying a form that was never a call
# site. The four dispositions are the whole 2x2:
#   flag    misuse, flagged      — covered
#   blind   misuse, NOT flagged  — THE STATED BOUND, above
#   clean   no misuse, not flagged
#   alarm   no misuse, flagged   — false alarm; loud, and the safe direction
#   ignored no misuse, not flagged — not a call site at all
echo "rq call-site coverage probe (form x the delivered reader):"
probe_snippet() {
  case "$1" in
    A1)  printf '%s\n' 'V="$(rq "$Q" GRAPH.DELETE)"' ;;
    A2)  printf '%s\n' 'rq "$Q" GRAPH.DELETE' ;;
    A3)  printf '%s\n' 'V="`rq "$Q" GRAPH.DELETE`"' ;;
    A4)  printf '%s\n' 'if rq "$Q" GRAPH.DELETE; then :; fi' ;;
    A5)  printf '%s\n' 'rq "$Q" GRAPH.DELETE | cat >/dev/null' ;;
    A6)  printf '%s\n' 'V=$(rq "$Q" GRAPH.DELETE)' ;;
    A7)  printf 'rq\t"$Q" GRAPH.DELETE\n' ;;
    A8)  printf '%s\n' 'rq "$Q" \' '   GRAPH.DELETE' ;;
    A9)  printf '%s\n' 'V="$(rq "$Q" \' '   GRAPH.DELETE)"' ;;
    A10) printf '%s\n' '{ rq "$Q" GRAPH.DELETE; }' ;;
    A11) printf '%s\n' '( rq "$Q" GRAPH.DELETE )' ;;
    A12) printf '%s\n' ':; rq "$Q" GRAPH.DELETE' ;;
    A13) printf '%s\n' "eval 'rq \"\$Q\" GRAPH.DELETE'" ;;
    A14) printf '%s\n' 'w() { rq "$@"; }' 'w "$Q" GRAPH.DELETE' ;;
    A15) printf '%s\n' 'rq "$Q" GRAPH\' '.DELETE' ;;
    B1)  printf '%s\n' 'rq "$Q" graph.delete' ;;
    B2)  printf '%s\n' 'rq "$Q" Graph.Delete' ;;
    B3)  printf '%s\n' "rq \"\$Q\" 'GRAPH.DELETE'" ;;
    B4)  printf '%s\n' 'rq "$Q" "GRAPH.DELETE"' ;;
    B5)  printf '%s\n' "rq \"\$Q\" \$'GRAPH.DELETE'" ;;
    B6)  printf '%s\n' 'rq "$Q" GRAPH".DELETE"' ;;
    B7)  printf '%s\n' 'rq "$Q" "GRAPH."DELETE' ;;
    B8)  printf '%s\n' 'rq "$Q" GRAPH\.DELETE' ;;
    B9)  printf '%s\n' 'rq "$Q" "$CMD"' ;;
    B10) printf '%s\n' 'rq "$Q" "${NOPE:-GRAPH.DELETE}"' ;;
    B11) printf '%s\n' 'rq "$Q" "$(printf %s GRAPH.DELETE)"' ;;
    B12) printf '%s\n' 'rq "$Q" "${CMDS[0]}"' ;;
    B13) printf '%s\n' 'rq "$Q"' ;;
    B14) printf '%s\n' 'rq "$Q" GRAPH.RO_QUERY' ;;
    B15) printf '%s\n' 'rq "$Q" PING' ;;
    C1)  printf '%s\n' '# rq "$Q" GRAPH.DELETE' ;;
    C2)  printf '%s\n' ':   # rq "$Q" GRAPH.DELETE' ;;
    C3)  printf '%s\n' 'echo "call rq with GRAPH.DELETE" >/dev/null' ;;
    C4)  printf '%s\n' "cat >/dev/null <<'PEOF'" 'rq "$Q" GRAPH.DELETE' 'PEOF' ;;
    C5)  printf '%s\n' "rq \"\$Q\" GRAPH.RO_QUERY 'GRAPH.DELETE'" ;;
    C6)  printf '%s\n' '_rq "$Q" GRAPH.DELETE' ;;
    *)   return 1 ;;
  esac
}
probe_fail=0; probe_blind=""
while read -r p_id p_exp p_desc; do
  [ -n "$p_id" ] || continue
  probe_snippet "$p_id" > "$WORK/form.sh" || { echo "  FAIL  $p_id has no snippet"; FAIL=1; continue; }
  : > "$WORK/probe.saw"
  # AXIS 1 — bash's own verdict: does rq actually receive a non-query command?
  SAW="$WORK/probe.saw" FORM="$WORK/form.sh" bash -c '
      set -uo pipefail
      rq() { printf "%s\n" "${2:-GRAPH.QUERY}" >> "$SAW"
             printf "Query internal execution time: 0.1 milliseconds\n"; return 0; }
      Q="MATCH (n) RETURN n"; CMD=GRAPH.DELETE; CMDS=(GRAPH.DELETE); V=""
      . "$FORM"
    ' >/dev/null 2>&1 </dev/null
  p_misuse=no
  while IFS= read -r p_seen_cmd; do
    case "$(printf '%s' "$p_seen_cmd" | tr '[:lower:]' '[:upper:]')" in
      GRAPH.QUERY|GRAPH.RO_QUERY|"") ;;
      *) p_misuse=yes ;;
    esac
  done < "$WORK/probe.saw"
  # AXIS 2 — the delivered reader's verdict on the same text.
  p_scan="$(rq_scan "$WORK/form.sh")"
  if printf '%s\n' "$p_scan" | grep -q '@'; then p_flagged=yes; else p_flagged=no; fi
  case "$p_exp" in
    flag)             p_want_m=yes; p_want_f=yes ;;
    blind)            p_want_m=yes; p_want_f=no  ;;
    clean|ignored)    p_want_m=no;  p_want_f=no  ;;
    alarm)            p_want_m=no;  p_want_f=yes ;;
    *) echo "  FAIL  $p_id: unknown expectation [$p_exp]"; FAIL=1; continue ;;
  esac
  if [ "$p_misuse" = "$p_want_m" ] && [ "$p_flagged" = "$p_want_f" ]; then
    printf '  %-5s %-7s %s\n' "$p_id" "$p_exp" "$p_desc"
    [ "$p_exp" = blind ] && probe_blind="${probe_blind}${probe_blind:+, }$p_id"
  else
    printf '  %-5s FAIL    %s\n' "$p_id" "$p_desc"
    printf '        expected misuse=%s flagged=%s; observed misuse=%s flagged=%s\n' \
      "$p_want_m" "$p_want_f" "$p_misuse" "$p_flagged"
    sed 's/^/        | /' "$WORK/form.sh"
    probe_fail=1; FAIL=1
  fi
done <<'FORMS'
A1  flag    command substitution, quoted            V="$(rq "$Q" GRAPH.DELETE)"
A2  flag    bare statement                          rq "$Q" GRAPH.DELETE
A3  flag    backtick substitution                   V="`rq ...`"
A4  flag    condition position                      if rq ...; then
A5  flag    head of a pipeline                      rq ... | cat
A6  flag    command substitution, unquoted          V=$(rq ...)
A7  flag    TAB between rq and its arguments        rq<TAB>"$Q" GRAPH.DELETE
A8  flag    backslash continuation, bare statement  rq "$Q" \ + GRAPH.DELETE
A9  flag    backslash continuation inside $(...)    V="$(rq "$Q" \ + GRAPH.DELETE)"
A10 flag    brace group                             { rq ...; }
A11 flag    subshell                                ( rq ... )
A12 flag    second command on one line              :; rq ...
A13 flag    eval of a literal string                eval 'rq "$Q" GRAPH.DELETE'
A14 blind   wrapper function forwarding "$@"        w() { rq "$@"; } ; w "$Q" GRAPH.DELETE
A15 flag    the TOKEN split by the continuation      rq "$Q" GRAPH\ + .DELETE
B1  flag    lowercase command                       graph.delete
B2  flag    mixed case                              Graph.Delete
B3  flag    single-quoted                           'GRAPH.DELETE'
B4  flag    double-quoted                           "GRAPH.DELETE"
B5  flag    ANSI-C quoted                           $'GRAPH.DELETE'
B6  blind   quote concatenation splits the dot      GRAPH".DELETE"
B7  flag    quote after the dot leaves GRAPH.       "GRAPH."DELETE
B8  blind   backslash-escaped dot                   GRAPH\.DELETE
B9  blind   variable                                "$CMD"
B10 flag    default value of an unset parameter     "${NOPE:-GRAPH.DELETE}"
B11 flag    command substitution as the argument    "$(printf %s GRAPH.DELETE)"
B12 blind   array element                           "${CMDS[0]}"
B13 clean   no command argument (rq defaults)       rq "$Q"
B14 clean   the legitimate read command             rq "$Q" GRAPH.RO_QUERY
B15 blind   a command not spelled GRAPH.<word>      rq "$Q" PING
C1  ignored whole-line comment                      # rq "$Q" GRAPH.DELETE
C2  alarm   trailing comment on a live line         :   # rq "$Q" GRAPH.DELETE
C3  alarm   the text inside a string literal        echo "call rq with GRAPH.DELETE"
C4  alarm   the text inside a heredoc body          <<'PEOF' ... rq "$Q" GRAPH.DELETE
C5  alarm   command named in the must-contain arg   rq "$Q" GRAPH.RO_QUERY 'GRAPH.DELETE'
C6  ignored a different function whose name ends rq _rq "$Q" GRAPH.DELETE
FORMS
if [ "$probe_fail" = 0 ]; then
  echo "  PASS  every form's disposition matches the block header above"
  echo "        blind (stated bound, verified still blind): $probe_blind"
fi

# ---- mutation: would this test have caught P5-1? ----------------------------
# Revert the call site to the subshell form that shipped in 0da3eb9/5417f0e and
# assert the block now refuses to run. If this case ever reports PASS, the guard
# at the call site has been lost and the allow-list can silently go empty again.
MUT="$(printf '%s\n' "$BLOCK" | sed \
  -e 's/^  cpg_provenance_stamp "\$BUILT_AT" "\$PARSED_AT" "\$SRC" "\$PROVENANCE"$/  STAMP="$(cpg_provenance_stamp "$BUILT_AT" "$PARSED_AT" "$SRC" "$PROVENANCE")"/' \
  -e 's/^  STAMP="\$CPG_STAMP_CYPHER"$//')"
printf '%s\n' $P8 > "$WORK/marker.keys"; : > "$WORK/parsed_at"
mut_out="$(MODE=correct bash -c '
    set -euo pipefail
    . "'"$HERE"'/git-provenance.sh"
    HOST=localhost; PORT=6379; GRAPH=cpg_fake; SRC=/src
    PARSED_AT=2026-09-08T07:00:00Z; PROVENANCE=parse-root
    CPG_SOURCE_ORIGIN=falkor-chat/server; CPG_SOURCE_COMMIT=aaaa; CPG_SOURCE_TREE=bbbb; CPG_SOURCE_DIRTY=false
    '"$MUT"'
  ' 2>&1)"; mut_rc=$?
echo "P5-1 mutation (subshell call site):"
case "$mut_rc:$mut_out" in
  0:*)   echo "  FAIL  the subshell call site was accepted — the guard is gone"; FAIL=1 ;;
  *internal*) echo "  PASS  refused, naming the wiring: $(printf '%s\n' "$mut_out" | grep -m1 internal)" ;;
  *)     echo "  FAIL  refused, but not with the wiring message (rc=$mut_rc)"; printf '%s\n' "$mut_out" | sed 's/^/        | /'; FAIL=1 ;;
esac

# ---- mutation: the call-site guard's own diagnostic (P6-6) ------------------
# The guard's message has two paths and only one had ever run. Drop the
# allow-list AFTER a successful stamp so CPG_STAMP_CYPHER is set and
# CPG_STAMPED_KEYS is not — the one case this branch uniquely handles. The
# diagnostic must describe the Cypher, not paste it: the previous
# `${CPG_STAMP_CYPHER:+<set>}${CPG_STAMP_CYPHER:-<empty>}` printed `<set>`
# followed by the whole multi-line map literal.
MUT2="$(printf '%s\n' "$BLOCK" | sed \
  -e 's/^  STAMP="\$CPG_STAMP_CYPHER"$/  STAMP="$CPG_STAMP_CYPHER"; CPG_STAMPED_KEYS=""/')"
printf '%s\n' $P8 > "$WORK/marker.keys"; : > "$WORK/parsed_at"
mut2_out="$(MODE=correct bash -c '
    set -euo pipefail
    . "'"$HERE"'/git-provenance.sh"
    HOST=localhost; PORT=6379; GRAPH=cpg_fake; SRC=/src
    PARSED_AT=2026-09-08T07:00:00Z; PROVENANCE=parse-root
    CPG_SOURCE_ORIGIN=falkor-chat/server; CPG_SOURCE_COMMIT=aaaa; CPG_SOURCE_TREE=bbbb; CPG_SOURCE_DIRTY=false
    '"$MUT2"'
  ' 2>&1)"; mut2_rc=$?
echo "P6-6 mutation (allow-list lost after a populated stamp):"
mut2_problems=""
[ "$mut2_rc" = 1 ] || mut2_problems="${mut2_problems}expected rc 1, got $mut2_rc"$'\n'
case "$mut2_out" in
  *"did not populate this shell"*) ;;
  *) mut2_problems="${mut2_problems}no internal-wiring message"$'\n' ;;
esac
case "$mut2_out" in
  *"CPG_STAMP_CYPHER=<set, "*) ;;
  *) mut2_problems="${mut2_problems}the diagnostic does not report the Cypher's shape"$'\n' ;;
esac
if printf '%s\n' "$mut2_out" | grep -q '^MERGE (b:CpgBuildInfo)$'; then
  mut2_problems="${mut2_problems}the diagnostic pasted the whole map literal into the message"$'\n'
fi
if [ -z "$mut2_problems" ]; then
  echo "  PASS  refused, reporting the Cypher's shape rather than its text"
else
  echo "  FAIL"; printf '%s' "$mut2_problems" | sed 's/^/          /'
  printf '%s\n' "$mut2_out" | sed 's/^/        | /'; FAIL=1
fi

[ "$FAIL" = 0 ] && echo "all stamp-wiring cases passed" || echo "STAMP WIRING TEST FAILED"
exit "$FAIL"
