#!/usr/bin/env bash
set -euo pipefail
# test-ccg-broker.sh — the shell part of cpg/infra/ccg-broker.sh: which program it runs, with which words and which
# environment. NEVER starts a broker: the script is copied into a temporary cpg/ whose .venv/bin/python is a stub that only
# writes down how it was called. What the program behind it does is tested in cpg/tests/test_broker_entry_point.py.
#
# Usage: cpg/infra/tests/test-ccg-broker.sh [path/to/ccg-broker.sh]

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT="${1:-$HERE/../ccg-broker.sh}"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
CPG="$TMP/a b/cpg"
mkdir -p "$CPG/infra" "$CPG/.venv/bin" "$TMP/plant"
cp "$SCRIPT" "$CPG/infra/ccg-broker.sh"
# The stub: its words one per line, then its environment; it ends with 42.
printf '#!/bin/bash -p\nprintf "%%s\\n" "$0" "$@" >"%s/words"\n/usr/bin/tr "\\0" "\\n" </proc/$$/environ >"%s/env"\nexit 42\n' "$TMP" "$TMP" >"$CPG/.venv/bin/python"
chmod 755 "$CPG/.venv/bin/python"

FAILED=0 CHECKS=0
check() { # check <what> <wanted> <found>
  CHECKS=$((CHECKS + 1))
  [ "$2" = "$3" ] || { FAILED=$((FAILED + 1)); printf 'FAIL %s\n  wanted: %q\n  found:  %q\n' "$1" "$2" "$3"; }
}
run() { # run <script> [word...]: sets CODE, OUT, ERR
  rm -f "$TMP/words" "$TMP/env"
  CODE=0
  OUT="$("$@" 2>"$TMP/err")" || CODE=$?
  ERR="$(cat "$TMP/err")"
}
called() { cat "$TMP/words" 2>/dev/null || echo "not called"; }

for verb in start stop restart status; do
  run "$CPG/infra/ccg-broker.sh" "$verb"
  check "$verb: the program's exit code" 42 "$CODE"
  check "$verb: program and words" "$(printf '%s\n' "$CPG/.venv/bin/python" -I "$CPG/ccg/broker/control.py" "$verb")" "$(called)"
done

for words in "" "x" "START" "-h" "start stop" "start --system=/x" "status status"; do
  # shellcheck disable=SC2086
  run "$CPG/infra/ccg-broker.sh" $words
  check "wrong use '$words'" "64||usage: ccg-broker.sh start|stop|restart|status|not called" "$CODE|$OUT|$ERR|$(called)"
done
run "$CPG/infra/ccg-broker.sh" ""
check "an empty word" "64|not called" "$CODE|$(called)"

# Nothing of the caller's environment arrives, and none of it is run. The control is the same plant in an ordinary bash.
echo "builtin echo ran >>'$TMP/ran'" >"$TMP/plant/env.sh"
printf '#!/bin/sh\necho path >>"%s/ran"\n' "$TMP" | tee "$TMP/plant/readlink" "$TMP/plant/python" "$TMP/plant/bash" >/dev/null
chmod 755 "$TMP/plant/"{readlink,python,bash}
planted() {
  /usr/bin/env BASH_ENV="$TMP/plant/env.sh" ENV="$TMP/plant/env.sh" PATH="$TMP/plant:/usr/bin:/bin" PYTHONPATH="$TMP/plant" CCG_AUDIT_DIR="$TMP" \
    'BASH_FUNC_exec%%=() { echo function; }' 'BASH_FUNC_echo%%=() { builtin echo function; }' SHELLOPTS=xtrace "$@"
}
planted /bin/bash -c 'echo x' >/dev/null 2>&1
check "control: the plants work" "ran" "$(cat "$TMP/ran" 2>/dev/null)"
rm -f "$TMP/ran"
cd "$TMP/plant"
run planted "$CPG/infra/ccg-broker.sh" start
check "planted: exit code and output" "42||" "$CODE|$OUT|$ERR"
check "planted: nothing ran" "no" "$([ -e "$TMP/ran" ] && cat "$TMP/ran" || echo no)"
check "planted: the environment is empty" "" "$(cat "$TMP/env")"
check "planted: program" "$CPG/.venv/bin/python" "$(head -1 "$TMP/words")"

# Links: to the script, and in the folders above it.
ln -s "$CPG/infra/ccg-broker.sh" "$TMP/link"
ln -s "$TMP/a b" "$TMP/folder"
for path in "$TMP/link" "$TMP/folder/cpg/infra/ccg-broker.sh" "../folder/cpg/infra/ccg-broker.sh"; do
  run "$path" status
  check "through $path" "42|$CPG/.venv/bin/python" "$CODE|$(called | head -1)"
done

# Without the Python environment: the same line of fields as the program's, and the code of the verb.
mv "$CPG/.venv" "$CPG/away"
for row in start:4:not-ready restart:4:not-ready stop:5:not-stopped status:3:not-running; do
  IFS=: read -r verb code state <<<"$row"
  run "$CPG/infra/ccg-broker.sh" "$verb"
  check "no environment: $verb" "$code|state=$state socket=- hosted=- reason=no-python open=- cut=- settings=- guard=-" "$CODE|$(head -1 <<<"$OUT")"
  check "no environment: $verb, second line" 1 "$(sed -n 2p <<<"$OUT" | grep -c "cpg/README.md.*\`cpg/infra/ccg-broker.sh $verb\`")"
done
cp "$CPG/infra/ccg-broker.sh" "$TMP/plant/copy.sh"
run "$TMP/plant/copy.sh" start
check "a copy somewhere else" "4|not called" "$CODE|$(called)"

echo "$((CHECKS - FAILED)) of $CHECKS checks passed"
[ "$FAILED" -eq 0 ]
