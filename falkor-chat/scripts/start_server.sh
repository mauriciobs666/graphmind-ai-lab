#!/usr/bin/env bash
set -euo pipefail

# One-shot script: ensure FalkorDB is up, bootstrap schema, seed what the server needs
# (the user, the AI agent, the workflow that answers a mention), and start the server
# (REST + MCP + AI responder). It loads no sample data: no demo channel or thread, no
# example workflow. ./scripts/load_sample_data.sh does that, by hand.
#
# Override defaults with env vars:
#   FALKORCHAT_WS_ID       (default: acme)
#   FALKORCHAT_USER_ID     (default: u1)
#   FALKORDB_PORT          (default: 6379)
#   FALKORDB_HOST          (default: 127.0.0.1)
#   EMBEDDING_DIM          (default: 1024)   — MUST match the workspace's vector
#                          index; ws:acme is bootstrapped at 1024 (Qwen3-Embedding).
#                          Exported to the app as FALKORCHAT_EMBEDDING_DIM so a
#                          wrong-dim embedding can't silently drop out of ANN.
#   FALKORCHAT_ENABLE_AGENT(default: 1)      — wire the live embedder + LLM + AI
#                          responder (@mention the agent to get a reply). Set 0 to
#                          serve the UI/REST without the AI loop.
#   FALKORCHAT_OPENCODE_CONFIG(default: resolved by scripts/shlib/opencode_config.sh)
#                          — K-042: an OpenCode providers file (providers only).
#                          Required whenever ENABLE_AGENT/WORKFLOW_ENABLED is on;
#                          the product itself has no default (see
#                          config/opencode.example.json for the shape). This script
#                          resolves: the env var as-is; else
#                          $HOME/.config/opencode/opencode.local.json if present
#                          (INFO line); else the shared opencode.json (WARNING).
#   FALKORCHAT_MODEL_CONFIG(default: resolved by scripts/shlib/model_overlay.sh)
#                          — K-042: falkor-chat's own overlay (per-kind
#                          defaults/settings). The env var as-is; else
#                          $HOME/.config/graphmind-ai-lab/models.json if present,
#                          checked before step 3 (chat models may differ per machine,
#                          the embedding model may not); else the shipped
#                          falkor-chat/config/models.json.
#   FALKORCHAT_WORKFLOW_ENABLED(default: 1)  — wire the M3 LLM-native workflow executor
#                          + trigger (@mention starts the triage run; a plain reply
#                          resumes a waiting one). Seeds the triage def first (a def MUST
#                          be published or @mention-to-start is a silent no-op). Set 0 to
#                          keep the M2 direct-reply wiring only.
#   FALKORCHAT_AGENT_ID    (default: assistant)
#   FALKORCHAT_AGENT_NAME  (default: Assistant) — the seeded Agent's display name;
#                          handed to seed_demo.sh only (the server never reads it).
#   FALKORCHAT_TRIGGER_DEF_KEY     (default: triage) — which def an @mention resolves/starts
#   FALKORCHAT_TRIGGER_DEF_VERSION (default: v1)       (config.TRIGGER_DEF_KEY/_VERSION).
#                          Override for a demo/QA session (e.g. `access-request`/`v1`) to
#                          point the trigger at a different def. It must already be in the
#                          workspace (load_sample_data.sh loads `access-request`), or an
#                          @mention starts nothing. K-037: this is
#                          fully decoupled from `seed_workflows.sh`'s own
#                          FALKORCHAT_TRIAGE_DEF_KEY/_VERSION — overriding this pair no
#                          longer affects what that script publishes.
#   FALKORCHAT_WORKFLOW_SWEEP_INTERVAL_S (default: 30) — K-028: how often the in-process
#                          sweep resumes a `wait`/`human` run past its declared
#                          `config.waitForSeconds`/`waitUntil` due time (config.
#                          WORKFLOW_SWEEP_INTERVAL_S). Only ticks when WORKFLOW_ENABLED is
#                          also on (the sweep needs the same executor the trigger does);
#                          `POST /workflow-runs/due` is the manual/cron entry point either way.
#   FALKORCHAT_DRAIN_FILE  (default: $HOME/.local/state/graphmind-ai-lab/drain) — while
#                          this file exists the server refuses every request that is not
#                          a read, MCP calls included, and pauses the sweep;
#                          `dev-env stop` creates it and removes it again
#                          (scripts/shlib/drain_file.sh).
#   AGENT_TEAM_FORCE_INSTALL (default: unset) — 1 runs pip even when the install stamp is
#                          current (scripts/shlib/server_venv.sh, shared with
#                          start_agent_team.sh).
#   UVICORN_ARGS           (default: --reload)
#   UVICORN_LOG_CONFIG     (default: falkor-chat/config/logging.json) — K-069: the
#                          dictConfig passed as uvicorn's --log-config. Every line
#                          gets an ISO 8601 timestamp with UTC offset and a level;
#                          falkorchat.* lines also name their logger. falkorchat.*
#                          and uvicorn's own error/access lines print at INFO; every
#                          other logger at WARNING, so mcp/httpx INFO (e.g. mcp's
#                          per-request lines) is dropped on purpose. Without it, the
#                          only root handler is the one FastMCP's import installs via
#                          basicConfig: INFO from every logger, printed bare (no
#                          time, level or logger name). Appended AFTER UVICORN_ARGS,
#                          never folded into its default, so it survives a caller's
#                          UVICORN_ARGS override; a caller who puts their own
#                          --log-config in UVICORN_ARGS wins and this one is not
#                          passed. uvicorn's --use-colors/--log-level do not reach
#                          this file's falkorchat.* settings: edit or swap the file.
#                          A missing file fails loudly before step 1.
#
# Example (custom workspace + headless FalkorDB):
#   FALKORCHAT_WS_ID=myws ./scripts/start_server.sh

usage() {
  cat <<EOF
Usage: start_server.sh [-h|--help]

Starts everything in one terminal:
  1. Starts FalkorDB (detached) if not already running
  2. Creates the Python venv in server/.venv; pip-installs only when pyproject.toml changed
  3. Bootstraps schema for the configured workspace (EMBEDDING_DIM)
  4. Seeds the user and the AI agent (idempotent)
  5. Seeds the M3 triage workflow def (idempotent)
  6. Starts uvicorn with the AI responder + workflow engine enabled (reload by default)

Loads no sample data. For the demo channel, its thread and the example workflow:
  ./scripts/load_sample_data.sh [<workspaceId>]

Stop with Ctrl+C; FalkorDB keeps running in the background.
Stop FalkorDB with the whole environment, saved first: dev-env/dev-env stop (repo root)

Env overrides: FALKORCHAT_WS_ID, FALKORCHAT_USER_ID, FALKORDB_HOST,
               FALKORDB_PORT, EMBEDDING_DIM (default 1024), UVICORN_ARGS,
               UVICORN_LOG_CONFIG (default falkor-chat/config/logging.json),
               FALKORCHAT_ENABLE_AGENT (default 1), FALKORCHAT_WORKFLOW_ENABLED
               (default 1), FALKORCHAT_AGENT_ID, FALKORCHAT_AGENT_NAME,
               FALKORCHAT_TRIGGER_DEF_KEY (default triage), FALKORCHAT_TRIGGER_DEF_VERSION
               (default v1), FALKORCHAT_OPENCODE_CONFIG (unset:
               ~/.config/opencode/opencode.local.json if present, else
               opencode.json), FALKORCHAT_MODEL_CONFIG (unset:
               ~/.config/graphmind-ai-lab/models.json if present, else
               falkor-chat/config/models.json), FALKORCHAT_DRAIN_FILE (default
               ~/.local/state/graphmind-ai-lab/drain)
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    *) echo "start_server.sh: unknown option '$1'" >&2; usage >&2; exit 2 ;;
  esac
  shift
done

# ── defaults ──────────────────────────────────────────────────────────────────
FALKORCHAT_WS_ID="${FALKORCHAT_WS_ID:-acme}"
FALKORCHAT_USER_ID="${FALKORCHAT_USER_ID:-u1}"
FALKORDB_HOST="${FALKORDB_HOST:-127.0.0.1}"
FALKORDB_PORT="${FALKORDB_PORT:-6379}"
EMBEDDING_DIM="${EMBEDDING_DIM:-1024}"
FALKORCHAT_ENABLE_AGENT="${FALKORCHAT_ENABLE_AGENT:-1}"
FALKORCHAT_WORKFLOW_ENABLED="${FALKORCHAT_WORKFLOW_ENABLED:-1}"
FALKORCHAT_AGENT_ID="${FALKORCHAT_AGENT_ID:-assistant}"
FALKORCHAT_AGENT_NAME="${FALKORCHAT_AGENT_NAME:-Assistant}"
# K-037/Finding 2: defaults match config.py's own TRIGGER_DEF_KEY/_VERSION defaults, so an
# unoverridden run's banner (stage 6 below) reflects reality. Declared here (not just left
# to config.py's own default) so the banner can interpolate the actual configured value
# instead of a hardcoded literal.
FALKORCHAT_TRIGGER_DEF_KEY="${FALKORCHAT_TRIGGER_DEF_KEY:-triage}"
FALKORCHAT_TRIGGER_DEF_VERSION="${FALKORCHAT_TRIGGER_DEF_VERSION:-v1}"
FALKORCHAT_WORKFLOW_SWEEP_INTERVAL_S="${FALKORCHAT_WORKFLOW_SWEEP_INTERVAL_S:-30}"
# `:-` substitutes the default on unset OR empty — UVICORN_ARGS="" does NOT disable --reload.
# Pass a genuinely non-empty override (e.g. UVICORN_ARGS="--timeout-keep-alive 5") to suppress
# it. Reload watches this whole tree and restarts the worker (killing in-flight background
# daemon threads) on any file write — see docs/SERVER.md §1.7 before a live QA/acceptance pass.
UVICORN_ARGS="${UVICORN_ARGS:---reload}"
# K-042 §4.1: the product carries no home-directory default (a default pointing into
# one specific user's home is the "works on my box" failure mode) — this dev script
# supplies the convenience default instead, so the stakeholder's day-to-day command
# stays unchanged while a bare `uvicorn` run must be explicit. K-083: env var →
# opencode.local.json → shared opencode.json, from shlib/opencode_config.sh.
# shellcheck source=shlib/opencode_config.sh
. "$(dirname "$0")/shlib/opencode_config.sh"
resolve_opencode_config
# shellcheck source=shlib/server_venv.sh
. "$(dirname "$0")/shlib/server_venv.sh"
# shellcheck source=shlib/model_overlay.sh
. "$(dirname "$0")/shlib/model_overlay.sh"
resolve_model_overlay
# shellcheck source=shlib/drain_file.sh
. "$(dirname "$0")/shlib/drain_file.sh"
resolve_drain_file

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
SERVER_DIR="$REPO_DIR/server"
VENV_DIR="$SERVER_DIR/.venv"

# K-069: the shipped log config rides outside UVICORN_ARGS so a caller's override keeps
# it; a --log-config the caller already put in UVICORN_ARGS wins. Resolved and checked
# here, before step 1, so a bad path fails before anything is seeded.
UVICORN_LOG_CONFIG="${UVICORN_LOG_CONFIG:-$REPO_DIR/config/logging.json}"
LOG_CONFIG_ARGS=()
# Whitespace normalized first, so a tab-separated --log-config is still seen.
case " ${UVICORN_ARGS//[[:space:]]/ } " in
  *" --log-config "*|*" --log-config="*)
    LOG_CONFIG_DESC="caller's own --log-config (in UVICORN_ARGS)" ;;
  *)
    if [ ! -f "$UVICORN_LOG_CONFIG" ]; then
      echo "ERROR: UVICORN_LOG_CONFIG=$UVICORN_LOG_CONFIG does not exist" >&2
      exit 1
    fi
    LOG_CONFIG_ARGS=(--log-config "$UVICORN_LOG_CONFIG")
    LOG_CONFIG_DESC="$UVICORN_LOG_CONFIG" ;;
esac

# ── 1. FalkorDB ───────────────────────────────────────────────────────────────
# Decided by port first, container name second (precedent: start_agent_team.sh,
# commit e7a020cc): whatever answers PONG on $FALKORDB_HOST:$FALKORDB_PORT counts as
# up, e.g. the falkor-chat/compose.yaml stack, which has no container_name. Starting
# falkordb-dev in that case would fail to bind the port and abort under set -e.
if redis-cli -h "$FALKORDB_HOST" -p "$FALKORDB_PORT" ping 2>/dev/null | grep -q PONG; then
  echo "[1/6] FalkorDB already serving on ${FALKORDB_HOST}:${FALKORDB_PORT} — ok"
else
  if docker inspect falkordb-dev --format '{{.State.Status}}' 2>/dev/null | grep -q running; then
    echo "[1/6] Container falkordb-dev is running but not answering yet — waiting"
  else
    echo "[1/6] Starting FalkorDB (detached)..."
    "$REPO_DIR/scripts/start_falkordb.sh" -d
  fi
  echo "      Waiting for FalkorDB to be ready..."
  for i in $(seq 1 30); do
    if redis-cli -h "$FALKORDB_HOST" -p "$FALKORDB_PORT" ping 2>/dev/null | grep -q PONG; then
      echo "      Ready."
      break
    fi
    if [ "$i" -eq 30 ]; then
      echo "ERROR: FalkorDB did not respond after 30s" >&2
      exit 1
    fi
    sleep 1
  done
fi

# ── 2. venv + deps ────────────────────────────────────────────────────────────
echo "[2/6] Setting up Python venv..."
ensure_server_venv "$SERVER_DIR"
# Before step 3, which pins the workspace's embedding model from the overlay.
check_model_overlay "$VENV_DIR/bin/python"

# ── 3. Bootstrap schema ───────────────────────────────────────────────────────
echo "[3/6] Bootstrapping schema for workspace '$FALKORCHAT_WS_ID' (dim $EMBEDDING_DIM)..."
EMBEDDING_DIM="$EMBEDDING_DIM" "$REPO_DIR/scripts/create_workspace.sh" "$FALKORCHAT_WS_ID"

# ── 4. Seed the user + agent (no demo channel/thread: that is sample data) ────
echo "[4/6] Seeding the user and agent '$FALKORCHAT_AGENT_ID'..."
FALKORCHAT_WS_ID="$FALKORCHAT_WS_ID" FALKORCHAT_USER_ID="$FALKORCHAT_USER_ID" \
FALKORCHAT_AGENT_ID="$FALKORCHAT_AGENT_ID" FALKORCHAT_AGENT_NAME="$FALKORCHAT_AGENT_NAME" \
FALKORDB_HOST="$FALKORDB_HOST" FALKORDB_PORT="$FALKORDB_PORT" \
  "$REPO_DIR/scripts/seed_demo.sh" --agent-only "$FALKORCHAT_WS_ID"

# ── 5. Seed the M3 triage workflow def ────────────────────────────────────────
# Must run before uvicorn: the trigger's @mention-to-start resolves the def by
# TRIGGER_DEF_KEY/VERSION; without a published def, a WORKFLOW_ENABLED @mention is a
# silent no-op. Idempotent (publish/materialize MERGE on the fixed key/version).
# Only FALKORCHAT_WS_ID/FALKORDB_HOST/FALKORDB_PORT are explicitly forwarded below, but
# seed_workflows.sh's own FALKORCHAT_TRIAGE_DEF_KEY/_VERSION (K-037) still reach it if the
# caller exported them before invoking this script — ordinary bash env inheritance, the
# same mechanism the original K-037 bug relied on, now pointed at the harmless var.
case "$(printf '%s' "$FALKORCHAT_WORKFLOW_ENABLED" | tr '[:upper:]' '[:lower:]')" in
  1|true|yes|on) WF_ON=1 ;;
  *) WF_ON=0 ;;
esac
if [ "$WF_ON" = "1" ]; then
  echo "[5/6] Seeding the triage workflow def..."
  FALKORCHAT_WS_ID="$FALKORCHAT_WS_ID" \
  FALKORDB_HOST="$FALKORDB_HOST" FALKORDB_PORT="$FALKORDB_PORT" \
    "$REPO_DIR/scripts/seed_workflows.sh" --only triage "$FALKORCHAT_WS_ID"
else
  echo "[5/6] Workflow engine disabled — skipping triage def seed."
fi

# ── 6. Start uvicorn ──────────────────────────────────────────────────────────
echo "[6/6] Starting uvicorn on http://localhost:8000..."
echo "      Workspace: $FALKORCHAT_WS_ID  |  User: $FALKORCHAT_USER_ID  |  Dim: $EMBEDDING_DIM"
echo "      AI agent:  enabled=$FALKORCHAT_ENABLE_AGENT  id=$FALKORCHAT_AGENT_ID (@mention to trigger)"
echo "      Model config: opencode=$FALKORCHAT_OPENCODE_CONFIG  overlay=${FALKORCHAT_MODEL_CONFIG:-<falkor-chat>/config/models.json}"
echo "      Workflow:  enabled=$FALKORCHAT_WORKFLOW_ENABLED (triage def ${FALKORCHAT_TRIGGER_DEF_KEY}@${FALKORCHAT_TRIGGER_DEF_VERSION})  sweep_interval=${FALKORCHAT_WORKFLOW_SWEEP_INTERVAL_S}s"
echo "      MCP endpoint: http://localhost:8000/mcp"
echo "      Web UI:       http://localhost:8000/"
echo "      Log config:   $LOG_CONFIG_DESC"
echo "      Stop with Ctrl+C (FalkorDB keeps running in background)"
echo ""
# FALKORCHAT_EMBEDDING_DIM MUST match the workspace's vector index (a wrong-dim
# vecf32 write is silently accepted then drops out of ANN — DEF in config.py).
export FALKORCHAT_WS_ID FALKORCHAT_USER_ID FALKORDB_HOST FALKORDB_PORT
export FALKORCHAT_EMBEDDING_DIM="$EMBEDDING_DIM"
export FALKORCHAT_ENABLE_AGENT FALKORCHAT_AGENT_ID
export FALKORCHAT_WORKFLOW_ENABLED
export FALKORCHAT_TRIGGER_DEF_KEY FALKORCHAT_TRIGGER_DEF_VERSION
export FALKORCHAT_WORKFLOW_SWEEP_INTERVAL_S
# K-042: the shared, pristine OpenCode file (providers only). FALKORCHAT_MODEL_CONFIG
# was already exported, or unset, by resolve_model_overlay.
export FALKORCHAT_OPENCODE_CONFIG
warn_drain_file
exec "$VENV_DIR/bin/uvicorn" falkorchat.app:app $UVICORN_ARGS ${LOG_CONFIG_ARGS[@]+"${LOG_CONFIG_ARGS[@]}"}
