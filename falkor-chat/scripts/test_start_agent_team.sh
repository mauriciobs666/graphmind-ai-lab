#!/usr/bin/env bash
# test_start_agent_team.sh — step 2 of start_agent_team.sh (venv, editable install stamp, and
# the model overlay check when pip is skipped).
# Runs a copy of the script in a scratch tree with stub redis-cli/pip/uvicorn/python and stub
# sibling scripts: no Docker, no FalkorDB, no network, no live port touched.
# Usage: ./scripts/test_start_agent_team.sh
set -euo pipefail
SRC="$(cd "$(dirname "$0")" && pwd)"
SCRIPT="${START_AGENT_TEAM_UNDER_TEST:-$SRC/start_agent_team.sh}"
T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT
# Never this machine's own model overlay or providers file.
export HOME="$T/home"; unset FALKORCHAT_MODEL_CONFIG FALKORCHAT_OPENCODE_CONFIG
mkdir -p "$HOME" "$T/scripts/shlib" "$T/config" "$T/server" "$T/bin" "$T/server/.venv/bin"
cp "$SCRIPT" "$T/scripts/start_agent_team.sh"; chmod +x "$T/scripts/start_agent_team.sh"; cp "$SRC"/shlib/* "$T/scripts/shlib/"
echo '{}' > "$T/config/logging.json"; echo 'name="x"' > "$T/server/pyproject.toml"
for s in start_falkordb create_workspace seed_agent_team; do
  printf '#!/bin/sh\nexit 0\n' > "$T/scripts/$s.sh"; chmod +x "$T/scripts/$s.sh"; done
printf '#!/bin/sh\necho PONG\n' > "$T/bin/redis-cli"
printf '#!/bin/sh\necho x >> "%s/pip.calls"\n' "$T" > "$T/server/.venv/bin/pip"
printf '#!/bin/sh\necho "$*" >> "%s/python.calls"\necho "Python 3.x"\n' "$T" > "$T/server/.venv/bin/python"
printf '#!/bin/sh\nexit 0\n' > "$T/server/.venv/bin/uvicorn"
chmod +x "$T"/bin/* "$T"/server/.venv/bin/*
run() { PATH="$T/bin:$PATH" "$T/scripts/start_agent_team.sh" >"$T/out" 2>&1 || { cat "$T/out"; exit 1; }; }
calls() { if [ -f "$T/pip.calls" ]; then wc -l < "$T/pip.calls"; else echo 0; fi; }
fail() { echo "FAIL: $1"; cat "$T/out"; exit 1; }

run; [ "$(calls)" = 1 ] || fail "cold (no stamp): expected 1 pip call, got $(calls)"
run; [ "$(calls)" = 1 ] || fail "warm: pip must be skipped, got $(calls) calls"
grep -q "skipping pip" "$T/out" || fail "warm: no skip message"
echo 'name="y"' > "$T/server/pyproject.toml"
run; [ "$(calls)" = 2 ] || fail "manifest changed: expected reinstall, got $(calls)"
run; [ "$(calls)" = 2 ] || fail "after reinstall: expected skip"
# A per-machine model overlay is checked even when pip is skipped.
OVERLAY_DIR="$HOME/.config/graphmind-ai-lab"; mkdir -p "$OVERLAY_DIR"; echo '{}' > "$OVERLAY_DIR/models.json"
run; [ "$(calls)" = 2 ] || fail "overlay present: expected skip"
grep -q 'check_model_overlay\.py$' "$T/python.calls" || fail "pip skipped: the model overlay was not checked"
rm -r "$OVERLAY_DIR"
AGENT_TEAM_FORCE_INSTALL=1 run; [ "$(calls)" = 3 ] || fail "force flag: expected reinstall"
rm "$T/server/.venv/.install-stamp"; run; [ "$(calls)" = 4 ] || fail "stamp deleted: expected reinstall"
# Degraded inputs: the stamp step must never abort the launch (later steps still run) and
# must fall back to installing. `reached` = step 3 ran (create_workspace stub appends a line).
printf '#!/bin/sh\necho x >> "%s/ws.calls"\n' "$T" > "$T/scripts/create_workspace.sh"
wsn() { if [ -f "$T/ws.calls" ]; then wc -l < "$T/ws.calls"; else echo 0; fi; }
PYBAK="$(cat "$T/server/.venv/bin/python")"
degraded() { # name; expects pip calls +1 and a later step reached, and run must succeed
  local b p; b=$(calls); p=$(wsn); run
  [ "$(calls)" = $((b+1)) ] || fail "$1: expected reinstall, got $(( $(calls)-b )) pip calls"
  [ "$(wsn)" = $((p+1)) ] || fail "$1: launch aborted before step 3"; }
echo 'name="z"' > "$T/server/pyproject.toml"; run   # re-establish a valid stamp
mv "$T/server/.venv/bin/python" "$T/python.bak"; degraded "no venv python"
mv "$T/python.bak" "$T/server/.venv/bin/python"; run
: > "$T/server/.venv/.install-stamp"; degraded "empty stamp file"
run; printf '#!/bin/sh\necho "Python 9.9"\n' > "$T/server/.venv/bin/python"; degraded "changed python -V"
printf '%s\n' "$PYBAK" > "$T/server/.venv/bin/python"; run
NOSHA="$T/nosha"; mkdir "$NOSHA"
for f in /usr/bin/* /bin/*; do n="${f##*/}"; [ "$n" = sha256sum ] || ln -sf "$f" "$NOSHA/$n" 2>/dev/null || true; done
# $T/bin first: $NOSHA holds the real redis-cli, which would shadow the stub.
SAVE="$PATH"; PATH="$T/bin:$NOSHA"; run_nosha() { PATH="$T/bin:$NOSHA" "$T/scripts/start_agent_team.sh" >"$T/out" 2>&1 || { cat "$T/out"; exit 1; }; }
command -v sha256sum >/dev/null && fail "test setup: sha256sum still on PATH"; PATH="$SAVE"
b=$(calls); p=$(wsn); run_nosha; [ "$(calls)" = $((b+1)) ] || fail "no sha256sum: expected reinstall"
[ "$(wsn)" = $((p+1)) ] || fail "no sha256sum: aborted before step 3"
run; rm "$T/server/pyproject.toml"; b=$(calls); p=$(wsn); run
[ "$(wsn)" = $((p+1)) ] || fail "missing pyproject: aborted before step 3"
[ "$(calls)" = $((b+1)) ] || fail "missing pyproject: expected reinstall (manifest hash changed)"
echo "PASS: start_agent_team.sh install stamp and overlay check (12 cases)"
