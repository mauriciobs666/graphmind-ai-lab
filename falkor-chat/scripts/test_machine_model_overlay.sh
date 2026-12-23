#!/usr/bin/env bash
# test_machine_model_overlay.sh — proof that a hook-started agent-team server uses this
# machine's model overlay, and that a bad one stops the bring-up before anything is written
# (GAL-F0077, docs/plans/machine-model-overlay.md §7).
#
# Usage: ./scripts/test_machine_model_overlay.sh [--controls]
#   --controls  also break the scratch copy or store on purpose and require the cases to go red.
# Exit: 0 PASS · 1 a case failed · 2 refused before launching anything.
# TEST_SERVER_PORT / TEST_FALKORDB_PORT fix a port instead of picking a free one.
#
# What runs: the real hook and the real falkor-chat scripts, from copies in a scratch tree,
# against a throwaway FalkorDB container and a fake provider. The server code is the
# repository's (the venv's editable install), only read.
#
# What keeps the live services out of reach:
#   - the scripts find their paths from their own location, so the copies run copies;
#   - in the scratch tree, start_falkordb.sh only records its call and fails, and pip does
#     nothing;
#   - the hook runs under `env -i`, with DOCKER_HOST on a dead socket, a proxy on a closed
#     port for every host but 127.0.0.1, a scratch HOME and scratch ports;
#   - the preflight refuses a live port, a reachable Docker daemon or a missing stub, and
#     each of those refusals is shown first.
set -uo pipefail

CONTROLS=0
case "${1:-}" in
  "") ;;
  --controls) CONTROLS=1 ;;
  -h|--help) sed -n '2,/^set /p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
  *) echo "test_machine_model_overlay.sh: unknown option '$1'" >&2; exit 2 ;;
esac

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
ROOT_DIR="$(cd "$REPO_DIR/.." && pwd)"
VENV_BIN="$REPO_DIR/server/.venv/bin"
IMAGE="${FALKORDB_IMAGE:-falkordb/falkordb:v4.18.11}"
CONTAINER="machine-overlay-proof-$$"
LIVE_PORTS=" 3000 6379 6390 8000 8200 8300 "

refuse() { echo "REFUSED: $*" >&2; exit 2; }

for tool in docker redis-cli curl fuser flock setsid ss python3; do
  command -v "$tool" >/dev/null 2>&1 || refuse "$tool is not installed"
done
[ -x "$VENV_BIN/uvicorn" ] || refuse "no server venv at $VENV_BIN"
docker image inspect "$IMAGE" >/dev/null 2>&1 || refuse "image $IMAGE is not available locally"

# ── cleanup: whatever happens, nothing of ours stays ────────────────────────────────

WORK="$(mktemp -d)"
TREE="$WORK/tree"
FC="$TREE/falkor-chat"
FAKE_PID=""

holders() { fuser "$1" 2>/dev/null | tr -s ' ' '\n' | grep -E '^[0-9]+$'; }

stop_holders() {  # <lock file>: stop every process of the bring-up that holds it
  local lock="$1" pids signal=TERM start=$SECONDS
  [ -e "$lock" ] || return 0
  while pids="$(holders "$lock")"; [ -n "$pids" ]; do
    # A server with an unreachable provider outlives SIGTERM.
    [ $((SECONDS - start)) -ge 5 ] && signal=KILL
    [ $((SECONDS - start)) -ge 15 ] && { echo "WARNING: still running: $pids" >&2; return 1; }
    # shellcheck disable=SC2086
    kill -s "$signal" $pids 2>/dev/null
    sleep 0.3
  done
}

cleanup() {
  trap '' INT TERM HUP
  # First, so that a launch still in flight finds nothing to start.
  rm -f "$FC/scripts/start_agent_team.sh"
  local lock
  for lock in "$WORK"/state-*/graphmind-ai-lab/*.lock; do stop_holders "$lock"; done
  [ -n "$FAKE_PID" ] && kill "$FAKE_PID" 2>/dev/null
  docker rm -f "$CONTAINER" >/dev/null 2>&1  # by our own unique name; --rm drops the rest
  rm -rf "$WORK"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM HUP

# ── the scratch tree ────────────────────────────────────────────────────────────────

mkdir -p "$TREE/claude/teco/hooks" "$FC/server/.venv/bin" "$WORK/home/.config/opencode"
cp "$ROOT_DIR/claude/teco/hooks/ensure-environment.sh" "$TREE/claude/teco/hooks/"
cp -r "$REPO_DIR/scripts" "$REPO_DIR/config" "$FC/"
cp "$REPO_DIR/server/pyproject.toml" "$FC/server/"

cat >"$WORK/stub_start_falkordb.sh" <<EOF
#!/bin/sh
echo "\$*" >>"$WORK/start_falkordb.calls"
exit 1
EOF
chmod +x "$WORK/stub_start_falkordb.sh"
rm -f "$FC/scripts/start_falkordb.sh"
cp "$WORK/stub_start_falkordb.sh" "$FC/scripts/start_falkordb.sh"

for tool in python uvicorn; do
  printf '#!/bin/sh\nexport PYTHONDONTWRITEBYTECODE=1\nexec "%s" "$@"\n' "$VENV_BIN/$tool" \
    >"$FC/server/.venv/bin/$tool"
done
printf '#!/bin/sh\nexit 0\n' >"$FC/server/.venv/bin/pip"
chmod +x "$FC"/server/.venv/bin/*

OVERLAY="$WORK/home/.config/graphmind-ai-lab/models.json"
mkdir -p "$(dirname "$OVERLAY")"

# ── ports and the preflight ─────────────────────────────────────────────────────────

read -r FREE1 FREE2 DEAD_DB_PORT FAKE_PORT CLOSED_PORT < <(python3 - <<'EOF'
import socket
held = [socket.socket() for _ in range(5)]
for s in held:
    s.bind(("127.0.0.1", 0))
print(*(s.getsockname()[1] for s in held))
EOF
)
SERVER_PORT="${TEST_SERVER_PORT:-$FREE1}"
DB_PORT="${TEST_FALKORDB_PORT:-$FREE2}"
DOCKER_ENDPOINT="unix:///nonexistent.sock"

hook_env() {  # <state dir> <FalkorDB port>: fills HOOK_ENV, all the hook gets to see
  local proxy="http://127.0.0.1:$CLOSED_PORT"
  HOOK_ENV=(PATH="$PATH" HOME="$WORK/home" CLAUDE_PROJECT_DIR="$TREE" XDG_STATE_HOME="$1"
            AGENT_TEAM_PORT="$SERVER_PORT" FALKORDB_PORT="$2" DOCKER_HOST="$DOCKER_ENDPOINT"
            http_proxy="$proxy" https_proxy="$proxy" no_proxy=127.0.0.1)
}

preflight() {
  local port
  for port in "$SERVER_PORT" "$DB_PORT" "$DEAD_DB_PORT" "$FAKE_PORT" "$CLOSED_PORT"; do
    case "$LIVE_PORTS" in *" $port "*) refuse "port $port belongs to a live service" ;; esac
    [ -z "$(ss -ltnH "sport = :$port")" ] || refuse "port $port is in use"
  done
  cmp -s "$WORK/stub_start_falkordb.sh" "$FC/scripts/start_falkordb.sh" \
    || refuse "the scratch start_falkordb.sh is not the stub"
  hook_env "$WORK/state-preflight" "$DB_PORT"
  if env -i "${HOOK_ENV[@]}" docker ps >/dev/null 2>&1; then
    refuse "Docker is reachable from the hook's environment"
  fi
}

must_refuse() {  # <expected text> <output of a preflight that must refuse>
  case "$2" in
    "REFUSED: "*"$1"*) echo "preflight: $2" ;;
    *) refuse "the preflight does not refuse: $1 (got: ${2:-nothing})" ;;
  esac
}

preflight  # the real one, first: the refusals below need a setup that passes
for port in $LIVE_PORTS; do
  must_refuse "port $port belongs to a live service" "$( (SERVER_PORT="$port"; preflight) 2>&1 )"
done
must_refuse "Docker is reachable" "$( (
  DOCKER_ENDPOINT="$(docker context inspect --format '{{.Endpoints.docker.Host}}')"
  preflight) 2>&1 )"
rm "$FC/scripts/start_falkordb.sh"
must_refuse "is not the stub" "$( (preflight) 2>&1 )"
cp "$WORK/stub_start_falkordb.sh" "$FC/scripts/start_falkordb.sh"
preflight
echo "preflight: ok (server :$SERVER_PORT, FalkorDB :$DB_PORT)"

live_falkordb() {  # the live container's id and start time, or its absence
  docker inspect falkordb-dev --format '{{.Id}} {{.State.StartedAt}}' 2>/dev/null || echo absent
}
LIVE_BEFORE="$(live_falkordb)"

# ── the outside: a throwaway FalkorDB and a fake provider ───────────────────────────

wait_for() {  # <seconds> <command...>
  local limit=$((SECONDS + $1)); shift
  until "$@"; do
    [ "$SECONDS" -lt "$limit" ] || return 1
    sleep 0.2
  done
}
db() { redis-cli -h 127.0.0.1 -p "$DB_PORT" "$@"; }
db_up() { [ "$(db ping 2>/dev/null)" = PONG ]; }

docker run --rm -d --pull never --name "$CONTAINER" --memory 1g \
  -p "127.0.0.1:$DB_PORT:6379" "$IMAGE" >/dev/null || refuse "the throwaway FalkorDB did not start"
wait_for 60 db_up || refuse "the throwaway FalkorDB does not answer"

FAKE_LOG="$WORK/fake.log"
cat >"$WORK/fake_provider.py" <<'EOF'
"""OpenAI-compatible answers with no content; logs the model of every request."""
import http.server
import json
import sys


class Handler(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        model = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["model"]
        with open(sys.argv[2], "a") as log:
            log.write(model + "\n")
        if self.path == "/v1/embeddings":
            answer = {"data": [{"embedding": [0.1] * 1024}]}
        elif self.path == "/v1/chat/completions":
            answer = {"choices": [{"message": {
                "role": "assistant", "content": '{"entities": [], "relationships": []}'}}]}
        else:
            self.send_error(404)
            return
        body = json.dumps(answer).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


http.server.ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()
EOF
: >"$FAKE_LOG"
python3 "$WORK/fake_provider.py" "$FAKE_PORT" "$FAKE_LOG" &
FAKE_PID=$!
fake_up() { [ -n "$(ss -ltnH "sport = :$FAKE_PORT")" ]; }
wait_for 10 fake_up || refuse "the fake provider did not start"

cat >"$WORK/home/.config/opencode/opencode.local.json" <<EOF
{"provider": {
  "lmstudio": {"npm": "@ai-sdk/openai-compatible",
               "options": {"baseURL": "http://127.0.0.1:$FAKE_PORT", "apiKey": "dummy"}},
  "anthropic": {"npm": "@ai-sdk/openai-compatible",
                "options": {"baseURL": "http://127.0.0.1:$FAKE_PORT", "apiKey": "dummy"}}}}
EOF

# ── one case ────────────────────────────────────────────────────────────────────────

shipped_default() {  # <kind>: the shipped "<provider>/<model>"
  python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["defaults"][sys.argv[2]])' \
    "$REPO_DIR/config/models.json" "$1"
}
SHIPPED_EMBEDDING="$(shipped_default embedding)"
SHIPPED_EXTRACTION="$(shipped_default extraction)"

write_overlay() {  # <kind> <ref>: the shipped file with one default changed
  python3 -c '
import json, sys
doc = json.load(open(sys.argv[1]))
doc["defaults"][sys.argv[3]] = sys.argv[4]
json.dump(doc, open(sys.argv[2], "w"))' "$REPO_DIR/config/models.json" "$OVERLAY" "$1" "$2"
}

server() { curl --noproxy '*' -s --max-time 5 "$@"; }
healthy() { [ "$(server -o /dev/null -w '%{http_code}' "http://127.0.0.1:$SERVER_PORT/health")" = 200 ]; }
port_refuses() { server -o /dev/null "http://127.0.0.1:$SERVER_PORT/health"; [ $? -eq 7 ]; }
unheld() { [ -z "$(holders "$LOCK")" ]; }
in_log() { grep -qE -- "$1" "$LOG" 2>/dev/null; }

FAILED=()
bad() { FAILED+=("$1"); echo "      FAIL: $1"; }

launch() {  # <FalkorDB port>: run the real hook once for this case
  port_refuses || { bad "port $SERVER_PORT answers before the launch"; return 1; }
  hook_env "$STATE" "$1"
  env -i "${HOOK_ENV[@]}" bash "$TREE/claude/teco/hooks/ensure-environment.sh" \
    </dev/null >"$STATE/hook.out" 2>&1
}

run_case() {  # <label> <title> <function...>
  local label="$1" title="$2"; shift 2
  STATE="$WORK/state-$label"
  LOG="$STATE/graphmind-ai-lab/agent-team-$SERVER_PORT.log"
  LOCK="$STATE/graphmind-ai-lab/agent-team-$SERVER_PORT.lock"
  FAILED=()
  mkdir -p "$STATE"
  rm -f "$OVERLAY" "$WORK/start_falkordb.calls"
  : >"$FAKE_LOG"
  # Through our own container, never through a port.
  docker exec "$CONTAINER" redis-cli FLUSHALL >/dev/null || bad "the scratch store was not emptied"
  echo "[$label] $title"
  "$@"
  stop_holders "$LOCK" || bad "the bring-up could not be stopped"
  wait_for 10 port_refuses || bad "port $SERVER_PORT still answers after the stop"
  if [ "${#FAILED[@]}" -eq 0 ]; then echo "      ok"
  else echo "      --- end of $LOG"; tail -n 15 "$LOG" 2>/dev/null | sed 's/^/      | /'; fi
}

# ── the cases ───────────────────────────────────────────────────────────────────────

stub_called() { [ -s "$WORK/start_falkordb.calls" ]; }

case_dead_falkordb() {
  launch "$DEAD_DB_PORT" || return
  wait_for 60 stub_called || { bad "the stubbed start_falkordb.sh was not called"; return; }
  wait_for 30 unheld || bad "the bring-up did not end"
  [ "$(live_falkordb)" = "$LIVE_BEFORE" ] || bad "falkordb-dev changed"
}

expect_refusal() {  # <message>: the bring-up refuses the overlay and writes nothing
  launch "$DB_PORT" || return
  # Step 3 is the first that writes: reaching it settles the case too.
  wait_for 60 in_log '^ERROR: |^\[3/5\]' || { bad "no ERROR line in the log"; return; }
  in_log '^\[3/5\]' && { bad "the bring-up went past the check"; return; }
  wait_for 30 unheld || bad "the bring-up did not end"
  grep -qF "ERROR: per-machine model overlay $OVERLAY: $1" "$LOG" || bad "the log lacks: $1"
  # A store that is down prints nothing on stdout, like an empty one.
  local graphs; graphs="$(db GRAPH.LIST)" || bad "the scratch store does not answer"
  [ -z "$graphs" ] || bad "graphs were created: $graphs"
}
case_invalid_json() { echo '{' >"$OVERLAY"; expect_refusal "cannot be loaded"; }
case_planted_graph() {  # control: the refusal is right, but the store is not empty
  docker exec "$CONTAINER" redis-cli GRAPH.QUERY planted 'CREATE (:Planted)' >/dev/null
  case_invalid_json
}
case_other_embedder() {
  write_overlay embedding lmstudio/other-embedder
  expect_refusal "embedding model must stay"
}

server_env() {  # <name>: that variable in the uvicorn process's environment
  local pid
  for pid in $(holders "$LOCK"); do
    if tr '\0' ' ' <"/proc/$pid/cmdline" 2>/dev/null | grep -q 'uvicorn falkorchat'; then
      tr '\0' '\n' <"/proc/$pid/environ" | sed -n "s/^$1=//p"
    fi
  done
}
json_field() { python3 -c 'import json, sys; print(json.load(sys.stdin).get(sys.argv[1], ""))' "$1" 2>/dev/null; }
document_status() { server "http://127.0.0.1:$SERVER_PORT/documents/$1" | json_field status; }
processed() { local s; s="$(document_status "$1")"; [ -n "$s" ] && [ "$s" != processing ]; }

expect_models() {  # <text> <extraction ref>: ingest a document, then compare the models called
  local id status called expected
  id="$(server -X POST -H 'Content-Type: application/json' \
    -d "{\"title\": \"proof\", \"text\": \"$1\", \"producedBy\": \"architect\"}" \
    "http://127.0.0.1:$SERVER_PORT/documents" | json_field documentId)"
  [ -n "$id" ] || { bad "POST /documents returned no document"; return; }
  wait_for 60 processed "$id" || bad "the document is still processing"
  status="$(document_status "$id")"
  [ "$status" = ready ] || bad "document status is '$status', not ready"
  expected="$(printf '%s\n' "${2#*/}" "${SHIPPED_EMBEDDING#*/}" | sort)"
  # Embedding and extraction are separate background calls: give the later one time.
  models_called() { [ "$(sort -u "$FAKE_LOG")" = "$expected" ]; }
  wait_for 10 models_called
  called="$(sort -u "$FAKE_LOG")"
  [ "$called" = "$expected" ] || bad "models called: $(echo $called); expected: $(echo $expected)"
}

case_valid_file() {
  local seen pin
  write_overlay extraction anthropic/fake-chat
  launch "$DB_PORT" || return
  wait_for 60 healthy || { bad "the server did not come up"; return; }
  seen="$(server_env FALKORCHAT_MODEL_CONFIG)"
  [ "$seen" = "$OVERLAY" ] || bad "uvicorn has FALKORCHAT_MODEL_CONFIG='$seen'"
  pin="$(db --raw GRAPH.RO_QUERY ws:agent-team \
    'MATCH (c:WorkspaceConfig) RETURN c.embeddingModelOverride' | sed -n 2p)"
  [ "$pin" = "$SHIPPED_EMBEDDING" ] || bad "the workspace is pinned to '$pin'"
  expect_models "The overlay proof ingests this first text." anthropic/fake-chat
}

case_no_file() {
  launch "$DB_PORT" || return
  wait_for 60 healthy || { bad "the server did not come up"; return; }
  in_log 'shared default' || bad "the log does not say 'shared default'"
  expect_models "A second and different text, for the control." "$SHIPPED_EXTRACTION"
}

TITLE1="dead FalkorDB port: nothing real is started"
TITLE2="invalid JSON: refused, nothing written"
TITLE3="another embedding model: refused, nothing written"
TITLE4="valid file: the server uses it"
TITLE5="no file: the shipped models"

result=0
settle() { [ "${#FAILED[@]}" -eq 0 ] || result=1; }
run_case 1 "$TITLE1" case_dead_falkordb; settle
run_case 2 "$TITLE2" case_invalid_json; settle
run_case 3 "$TITLE3" case_other_embedder; settle
run_case 4 "$TITLE4" case_valid_file; settle
run_case 5 "$TITLE5" case_no_file; settle

# ── negative controls: the same cases must go red ───────────────────────────────────

HELPER="$FC/scripts/shlib/model_overlay.sh"
break_helper() {  # <exact line> <replacement>, in the scratch copy only
  cp "$REPO_DIR/scripts/shlib/model_overlay.sh" "$HELPER"
  python3 - "$HELPER" "$1" "$2" <<'EOF' || refuse "control: '$1' is not in the helper exactly once"
import sys
path, old, new = sys.argv[1:]
lines = open(path).read().split("\n")
if lines.count(old) != 1:
    sys.exit(1)
lines[lines.index(old)] = new
open(path, "w").write("\n".join(lines))
EOF
}
settle_red() {  # [<message>]: with one, it must be the only failure
  if [ "${#FAILED[@]}" -eq 0 ]; then echo "      FAIL: this control should have gone red"; result=1
  elif [ $# -gt 0 ] && { [ "${#FAILED[@]}" -ne 1 ] || [ "${FAILED[0]}" != "$1" ]; }; then
    echo "      FAIL: this control should have gone red only with: $1"; result=1
  else echo "      red, as it must be"; fi
}
if [ "$CONTROLS" -eq 1 ]; then
  run_case 2-graph-planted "$TITLE2" case_planted_graph; settle_red "graphs were created: planted"
  # shellcheck disable=SC2016
  break_helper '  [ "${MODEL_OVERLAY_SOURCE:-}" = local ] || return 0' '  return 0'
  run_case 2-check-disabled "$TITLE2" case_invalid_json; settle_red
  run_case 3-check-disabled "$TITLE3" case_other_embedder; settle_red
  # shellcheck disable=SC2016
  break_helper '  if [ -n "${HOME:-}" ]; then' '  if false; then'
  run_case 4-local-tier-disabled "$TITLE4" case_valid_file; settle_red
  cp "$REPO_DIR/scripts/shlib/model_overlay.sh" "$HELPER"
fi

[ "$(live_falkordb)" = "$LIVE_BEFORE" ] || { echo "FAIL: falkordb-dev changed"; result=1; }
if [ "$result" -eq 0 ]; then echo "PASS"; else echo "FAIL"; fi
exit "$result"
