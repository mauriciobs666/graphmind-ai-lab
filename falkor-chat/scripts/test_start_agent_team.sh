#!/usr/bin/env bash
# test_start_agent_team.sh — step 2 of start_agent_team.sh (venv + editable install stamp).
# Runs a copy of the script in a scratch tree with stub redis-cli/pip/uvicorn/python and stub
# sibling scripts: no Docker, no FalkorDB, no network, no live port touched.
# Usage: ./scripts/test_start_agent_team.sh
set -euo pipefail
SRC="$(cd "$(dirname "$0")" && pwd)"
SCRIPT="${START_AGENT_TEAM_UNDER_TEST:-$SRC/start_agent_team.sh}"
T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT
mkdir -p "$T/scripts/shlib" "$T/config" "$T/server" "$T/bin" "$T/server/.venv/bin"
cp "$SCRIPT" "$T/scripts/start_agent_team.sh"; chmod +x "$T/scripts/start_agent_team.sh"; cp "$SRC"/shlib/* "$T/scripts/shlib/"
echo '{}' > "$T/config/logging.json"; echo 'name="x"' > "$T/server/pyproject.toml"
for s in start_falkordb create_workspace seed_agent_team; do
  printf '#!/bin/sh\nexit 0\n' > "$T/scripts/$s.sh"; chmod +x "$T/scripts/$s.sh"; done
printf '#!/bin/sh\necho PONG\n' > "$T/bin/redis-cli"
printf '#!/bin/sh\necho x >> "%s/pip.calls"\n' "$T" > "$T/server/.venv/bin/pip"
printf '#!/bin/sh\necho "Python 3.x"\n' > "$T/server/.venv/bin/python"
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
AGENT_TEAM_FORCE_INSTALL=1 run; [ "$(calls)" = 3 ] || fail "force flag: expected reinstall"
rm "$T/server/.venv/.install-stamp"; run; [ "$(calls)" = 4 ] || fail "stamp deleted: expected reinstall"
echo "PASS: start_agent_team.sh install stamp (6 cases)"
