#!/usr/bin/env bash
set -euo pipefail

# start_demo.sh — from-cold-box bring-up of the salesperson storefront demo
# (docs/plans/salesperson-ui.md S11). Stands up FalkorDB, bootstraps schema,
# seeds the demo agent/catalog/salesperson defs, preflight-verifies them,
# builds the SPA, and launches uvicorn as the storefront deployment — never
# the dev/API deployment `start_server.sh` produces.
#
# **Pins FALKORCHAT_WS_ID=demo, overridable but never left to config.py's
# `"acme"` default.** `ws:acme` is this repo's populated dev/demo workspace
# (seed_demo.sh's channel/thread, the M2/M5 hand-verification transcript) —
# serving the storefront there by omission would mix demo traffic into it.
# Every seed AND verify script below gets the workspace explicitly, even
# though the pin already makes their own default correct: defence in depth,
# not a load-bearing requirement (docs/plans/salesperson-ui.md §4.9 move 2).
#
# **Needs a chosen model (docs/plans/cyber-storefront.md §3.8).** The model that
# answers in the shop is a choice of the workspace, made once with
#   scripts/set_shop_model.sh <provider/model>     (--show, --clear)
# and needs no change of code. Step 3 stops without one, because the default
# model serves every workflow, and it stops for a paid model whose price is not
# known. It prints the model, also in the summary before the server starts.
#
# **Ensures LM Studio has the demo's models loaded before serving (K-066,
# step 3, scripts/ensure_demo_models.sh).** The set is the chosen model and the
# overlay's embedding default, at the lmstudio baseURL in
# FALKORCHAT_OPENCODE_CONFIG; for a hosted model there is nothing to load. A
# missing model is loaded (`lms load <id> -c 8192 --gpu max`); nothing is ever
# unloaded or reloaded — a foreign loaded model (e.g. qwen, which the :8200
# agent-team server may use) or the chosen one at the wrong context stops bring-up
# with what to unload yourself. Both already loaded: a read-only no-op that
# needs no CLI. No lms CLI and a model missing: stops with load-it-yourself
# instructions (load in the LM Studio app, re-run). An unreachable LM Studio URL
# stops it too — the config comes from the env var, else opencode.local.json, else
# the shared opencode.json (see FALKORCHAT_OPENCODE_CONFIG below).
# DEMO_ENSURE_MODELS=0 skips the step with a printed warning — for a
# non-LM-Studio provider only (the step exits 3 and says so); a live audience
# demo without it is the ~63% dead-turn JIT regime. The choice is checked anyway.
#
# Deliberately NOT run: seed_workflows.sh — this demo needs neither `triage`
# nor `access-request`, only `salesperson`/`order-fulfillment`.
#
# Override defaults with env vars:
#   FALKORCHAT_WS_ID       (default: demo)   — see the pin note above
#   FALKORCHAT_USER_ID     (default: u1)
#   FALKORDB_HOST          (default: 127.0.0.1)
#   FALKORDB_PORT          (default: 6379)
#   EMBEDDING_DIM          (default: 1024)   — MUST match the workspace's vector
#                          index (Qwen3-Embedding). Exported to the app as
#                          FALKORCHAT_EMBEDDING_DIM.
#   FALKORCHAT_AGENT_ID    (default: assistant)
#   FALKORCHAT_AGENT_NAME  (default: Assistant) — the seeded Agent's display name;
#                          handed to seed_demo.sh only (the server never reads it).
#   FALKORCHAT_TRIGGER_DEF_KEY     (default: salesperson) — pinned so an @mention
#   FALKORCHAT_TRIGGER_DEF_VERSION (default: v10)          starts the demo agent,
#                          not the dev deployment's `triage`.
#   FALKORCHAT_TRIGGER_RESPONDER_FALLTHROUGH (default: 0) — OFF: the M2 responder's
#                          workspace-wide retrieval must stay structurally
#                          unreachable in the storefront (§4.3 part 4).
#   FALKORCHAT_ENABLE_AGENT    (default: 1)
#   FALKORCHAT_WORKFLOW_ENABLED(default: 1)
#   FALKORCHAT_WORKFLOW_SWEEP_INTERVAL_S (default: 30)
#   FALKORCHAT_STOREFRONT_ENABLED (default: 1) — pinned on: this IS the storefront
#                          deployment, so the legacy REST/`/`/`/mcp` surfaces are
#                          not registered (§4.9 move 1).
#   FALKORCHAT_STOREFRONT_DIR (default: <repo-root>/salesperson/dist) — the BUILT
#                          SPA output, never the source tree. Overriding this to a
#                          directory with no `index.html` is a loud failure below,
#                          not a silent 404 once uvicorn is up.
#   FALKORCHAT_STOREFRONT_TURN_WORKERS (default: 2 for a model on this machine or
#                          network, 16 for a hosted one)
#                          — how many storefront turns run at once. Capped at 2 for
#                          a local model because LM Studio's 8,192-token KV pool is shared
#                          by every in-flight call: 3-way concurrent turns overflow it
#                          and every in-flight call dies together; 2-way leaves ~22%
#                          headroom. A third concurrent customer queues instead
#                          (docs/reviews/salesperson-cart-product-id-rca.md DEF-1, O1).
#   FALKORCHAT_STOREFRONT_PRESENTER_KEY (default: unset — no presenter surface;
#                          export it yourself, this script sets no default so a
#                          demo secret is never invented on the operator's behalf)
#   FALKORCHAT_OPENCODE_CONFIG(default: resolved by scripts/shlib/opencode_config.sh,
#                          same as start_server.sh/start_agent_team.sh) — the env
#                          var as-is; else $HOME/.config/opencode/opencode.local.json
#                          if present (INFO line); else the shared opencode.json
#                          (WARNING). Required whenever ENABLE_AGENT/WORKFLOW_ENABLED
#                          is on (K-042 §4.1); the product itself has no default.
#   FALKORCHAT_MODEL_CONFIG(default: resolved by scripts/shlib/model_overlay.sh) —
#                          the env var as-is; else
#                          $HOME/.config/graphmind-ai-lab/models.json if present,
#                          checked before step 3 (chat models may differ per machine,
#                          the embedding model may not); else the shipped
#                          falkor-chat/config/models.json.
#   DEMO_ENSURE_MODELS     (default: 1) — 0 skips step 3's LM Studio model ensure,
#                          not its check that a model is chosen
#                          (see the K-066 note above); anything else runs it.
#   LMS_CLI                (default: unset — `lms`, then `lms.exe`, on PATH) — the
#                          lms CLI step 3 loads a missing model with, e.g. under
#                          WSL /mnt/c/Users/<you>/.lmstudio/bin/lms.exe. Only
#                          needed when a demo model is not loaded yet.
#   SALESPERSON_DIR        (default: <repo-root>/salesperson) — the SPA component
#   SALESPERSON_BUILD_ARGS (default: empty) — extra args forwarded to
#                          salesperson/build.sh, e.g. `--skip-install`
#   UVICORN_ARGS           (default: --host 0.0.0.0) — MUST be non-empty: `:-`
#                          substitutes the default on unset OR empty, so
#                          UVICORN_ARGS="" does NOT disable --reload. The default
#                          here is deliberately not `--reload` (R7): a live demo
#                          must not have its in-flight background work silently
#                          killed by a file write under falkor-chat/ mid-session.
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
# Example (custom workspace):
#   FALKORCHAT_WS_ID=myws ./scripts/start_demo.sh

usage() {
  cat <<EOF
Usage: start_demo.sh [-h|--help]

From a cold box, brings up the full salesperson storefront demo in one
terminal:
  1. Starts FalkorDB (detached) if not already running
  2. Creates/updates the server's Python venv
  3. Checks that a model is chosen for the shop (set_shop_model.sh) and, for a
     local one, that LM Studio has the demo's two models loaded (loads a
     missing one; never unloads; stops on a foreign model or wrong context)
  4. Bootstraps schema for the demo workspace (EMBEDDING_DIM)
  5. Seeds the demo agent + channel/thread, then verifies the Agent exists
  6. Seeds the product catalog, then preflight-verifies it
  7. Seeds the salesperson + order-fulfillment workflow defs, then
     preflight-verifies both against 'reference'
  8. Builds the SPA (salesperson/build.sh) and checks the built bundle exists
  9. Starts uvicorn as the storefront deployment (--reload OFF)

Stop with Ctrl+C; FalkorDB keeps running in the background.
Stop FalkorDB with the whole environment, saved first: dev-env/dev-env stop (repo root)

Every env override is documented in this script's own header comment.
The workspace defaults to 'demo', never falkorchat.config's 'acme' default —
see the pin note at the top of this file.
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    *) echo "start_demo.sh: unknown option '$1'" >&2; usage >&2; exit 2 ;;
  esac
  shift
done

# ── defaults ──────────────────────────────────────────────────────────────────
FALKORCHAT_WS_ID="${FALKORCHAT_WS_ID:-demo}"
FALKORCHAT_USER_ID="${FALKORCHAT_USER_ID:-u1}"
FALKORDB_HOST="${FALKORDB_HOST:-127.0.0.1}"
FALKORDB_PORT="${FALKORDB_PORT:-6379}"
EMBEDDING_DIM="${EMBEDDING_DIM:-1024}"
FALKORCHAT_AGENT_ID="${FALKORCHAT_AGENT_ID:-assistant}"
FALKORCHAT_AGENT_NAME="${FALKORCHAT_AGENT_NAME:-Assistant}"
FALKORCHAT_TRIGGER_DEF_KEY="${FALKORCHAT_TRIGGER_DEF_KEY:-salesperson}"
FALKORCHAT_TRIGGER_DEF_VERSION="${FALKORCHAT_TRIGGER_DEF_VERSION:-v10}"
FALKORCHAT_TRIGGER_RESPONDER_FALLTHROUGH="${FALKORCHAT_TRIGGER_RESPONDER_FALLTHROUGH:-0}"
FALKORCHAT_ENABLE_AGENT="${FALKORCHAT_ENABLE_AGENT:-1}"
FALKORCHAT_WORKFLOW_ENABLED="${FALKORCHAT_WORKFLOW_ENABLED:-1}"
FALKORCHAT_WORKFLOW_SWEEP_INTERVAL_S="${FALKORCHAT_WORKFLOW_SWEEP_INTERVAL_S:-30}"
FALKORCHAT_STOREFRONT_ENABLED="${FALKORCHAT_STOREFRONT_ENABLED:-1}"
# FALKORCHAT_STOREFRONT_TURN_WORKERS gets its default in step 3: it depends on the model.
DEMO_ENSURE_MODELS="${DEMO_ENSURE_MODELS:-1}"
# K-042 §4.1: no product default pointing into one user's home — this dev/demo
# script supplies the convenience default. K-083: env var → opencode.local.json →
# shared opencode.json, from the one shared definition in shlib/opencode_config.sh.
# shellcheck source=shlib/opencode_config.sh
. "$(dirname "$0")/shlib/opencode_config.sh"
resolve_opencode_config
# shellcheck source=shlib/model_overlay.sh
. "$(dirname "$0")/shlib/model_overlay.sh"
resolve_model_overlay
# `:-` substitutes on unset OR empty — see the header note. Default is
# deliberately not `--reload`.
UVICORN_ARGS="${UVICORN_ARGS:---host 0.0.0.0}"

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"          # .../falkor-chat
ROOT_DIR="$(cd "$REPO_DIR/.." && pwd)"                # monorepo root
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
SALESPERSON_DIR="${SALESPERSON_DIR:-$ROOT_DIR/salesperson}"
FALKORCHAT_STOREFRONT_DIR="${FALKORCHAT_STOREFRONT_DIR:-$SALESPERSON_DIR/dist}"

TOTAL_STEPS=9

# ── 1. FalkorDB ───────────────────────────────────────────────────────────────
# Decided by port first, container name second (precedent: start_agent_team.sh,
# commit e7a020cc): whatever answers PONG on $FALKORDB_HOST:$FALKORDB_PORT counts as
# up, e.g. the falkor-chat/compose.yaml stack, which has no container_name. Starting
# falkordb-dev in that case would fail to bind the port and abort under set -e.
echo "[1/$TOTAL_STEPS] FalkorDB"
if redis-cli -h "$FALKORDB_HOST" -p "$FALKORDB_PORT" ping 2>/dev/null | grep -q PONG; then
  echo "      Already serving on ${FALKORDB_HOST}:${FALKORDB_PORT} — ok"
elif docker inspect falkordb-dev --format '{{.State.Status}}' 2>/dev/null | grep -q running; then
  echo "      Container falkordb-dev is running but not answering yet — waiting"
else
  echo "      Starting FalkorDB (detached)..."
  "$REPO_DIR/scripts/start_falkordb.sh" -d
fi
echo "      Waiting for FalkorDB to be ready..."
falkordb_ready=0
for i in $(seq 1 30); do
  if redis-cli -h "$FALKORDB_HOST" -p "$FALKORDB_PORT" ping 2>/dev/null | grep -q PONG; then
    echo "      Ready."
    falkordb_ready=1
    break
  fi
  sleep 1
done
if [ "$falkordb_ready" -ne 1 ]; then
  echo "ERROR: FalkorDB did not respond at ${FALKORDB_HOST}:${FALKORDB_PORT} after 30s" >&2
  exit 1
fi

# ── 2. venv + deps ────────────────────────────────────────────────────────────
echo "[2/$TOTAL_STEPS] Python venv (server)"
if [ ! -d "$VENV_DIR" ]; then
  python3 -m venv "$VENV_DIR"
fi
"$VENV_DIR/bin/pip" install -q -e "$SERVER_DIR[dev]"
# Before step 3, which loads the overlay's embedding model.
check_model_overlay "$VENV_DIR/bin/python"

# ── 3. The shop's model, and LM Studio's part of it (K-066) ───────────────────
# Before any seeding, so a refusal costs nothing. Never unloads — see header.
echo "[3/$TOTAL_STEPS] The shop's model"
shop_model="$(FALKORCHAT_WS_ID="$FALKORCHAT_WS_ID" FALKORDB_HOST="$FALKORDB_HOST" \
  FALKORDB_PORT="$FALKORDB_PORT" FALKORCHAT_OPENCODE_CONFIG="$FALKORCHAT_OPENCODE_CONFIG" \
  "$REPO_DIR/scripts/set_shop_model.sh" --check)" || shop_model=""
if ! [[ "$shop_model" =~ ^model=([^[:space:]]+)$'\n'turn_workers=([1-9][0-9]*)$ ]]; then
  echo "ERROR: the shop's model is not ready — see the message above." >&2
  exit 1
fi
SHOP_MODEL="${BASH_REMATCH[1]}"
# 2 for a local model: its shared KV pool overflows at 3-way (header, RCA DEF-1).
FALKORCHAT_STOREFRONT_TURN_WORKERS="${FALKORCHAT_STOREFRONT_TURN_WORKERS:-${BASH_REMATCH[2]}}"
echo "      The shop's agent uses $SHOP_MODEL (change it: scripts/set_shop_model.sh)"
if [ "$DEMO_ENSURE_MODELS" = "0" ]; then
  echo "      WARNING: DEMO_ENSURE_MODELS=0 — skipping the model ensure. Unless the demo's"
  echo "      models are already resident, the first turns JIT-load them (the dead-turn regime)."
else
  ensure_rc=0
  FALKORCHAT_WS_ID="$FALKORCHAT_WS_ID" FALKORDB_HOST="$FALKORDB_HOST" \
  FALKORDB_PORT="$FALKORDB_PORT" FALKORCHAT_OPENCODE_CONFIG="$FALKORCHAT_OPENCODE_CONFIG" \
    "$REPO_DIR/scripts/ensure_demo_models.sh" || ensure_rc=$?
  if [ "$ensure_rc" -ne 0 ]; then
    echo "ERROR: the demo's LM Studio models are not ready — see the message above." >&2
    # The bypass is offered ONLY when the URL is not LM Studio at all (exit 3) —
    # never on a foreign-model / wrong-context refusal the step exists to enforce.
    if [ "$ensure_rc" -eq 3 ]; then
      echo "       Not an LM Studio server: for another provider, DEMO_ENSURE_MODELS=0 skips this step." >&2
    else
      echo "       Fix it as the message says and re-run." >&2
    fi
    exit 1
  fi
fi

# ── 4. Bootstrap schema ───────────────────────────────────────────────────────
echo "[4/$TOTAL_STEPS] Bootstrapping schema for workspace '$FALKORCHAT_WS_ID' (dim $EMBEDDING_DIM)..."
EMBEDDING_DIM="$EMBEDDING_DIM" FALKORDB_HOST="$FALKORDB_HOST" FALKORDB_PORT="$FALKORDB_PORT" \
  "$REPO_DIR/scripts/create_workspace.sh" "$FALKORCHAT_WS_ID"

# ── 5. Seed the agent + demo channel/thread, verify the Agent exists ─────────
echo "[5/$TOTAL_STEPS] Seeding agent '$FALKORCHAT_AGENT_ID' + demo channel/thread..."
FALKORCHAT_WS_ID="$FALKORCHAT_WS_ID" FALKORCHAT_USER_ID="$FALKORCHAT_USER_ID" \
FALKORCHAT_AGENT_ID="$FALKORCHAT_AGENT_ID" FALKORCHAT_AGENT_NAME="$FALKORCHAT_AGENT_NAME" \
FALKORDB_HOST="$FALKORDB_HOST" FALKORDB_PORT="$FALKORDB_PORT" \
  "$REPO_DIR/scripts/seed_demo.sh" "$FALKORCHAT_WS_ID"

# No standing verify_demo.sh exists (unlike catalog/salesperson/workflows) —
# this is this script's own read-only check for the sixth failure mode the
# plan's done-condition names ("the demo Agent"), GRAPH.RO_QUERY only.
echo "      Verifying Agent '${FALKORCHAT_AGENT_ID}' exists in ws:${FALKORCHAT_WS_ID}..."
agent_check="$(redis-cli -h "$FALKORDB_HOST" -p "$FALKORDB_PORT" GRAPH.RO_QUERY "ws:${FALKORCHAT_WS_ID}" \
  "CYPHER agentId='${FALKORCHAT_AGENT_ID}' MATCH (a:Agent {agentId: \$agentId}) RETURN a.agentId" --compact 2>&1)" || {
  echo "ERROR: could not query ws:${FALKORCHAT_WS_ID} for Agent '${FALKORCHAT_AGENT_ID}':" >&2
  echo "$agent_check" >&2
  exit 1
}
if ! printf '%s\n' "$agent_check" | grep -q "$FALKORCHAT_AGENT_ID"; then
  echo "ERROR: demo Agent '${FALKORCHAT_AGENT_ID}' not found in ws:${FALKORCHAT_WS_ID} after seeding." >&2
  echo "       @mention-to-start will silently no-op without it. Re-run:" >&2
  echo "         ./scripts/seed_demo.sh ${FALKORCHAT_WS_ID}" >&2
  exit 1
fi
echo "      Agent present — ok"

# ── 6. Seed + verify the product catalog ─────────────────────────────────────
echo "[6/$TOTAL_STEPS] Seeding product catalog..."
FALKORDB_HOST="$FALKORDB_HOST" FALKORDB_PORT="$FALKORDB_PORT" \
  "$REPO_DIR/scripts/seed_catalog.sh" "$FALKORCHAT_WS_ID"
echo "      Preflight: verify_catalog.sh"
if ! FALKORDB_HOST="$FALKORDB_HOST" FALKORDB_PORT="$FALKORDB_PORT" \
     "$REPO_DIR/scripts/verify_catalog.sh"; then
  echo "ERROR: catalog verification failed — see output above." >&2
  exit 1
fi

# ── 7. Seed + verify the salesperson + order-fulfillment defs ────────────────
echo "[7/$TOTAL_STEPS] Seeding salesperson + order-fulfillment defs..."
FALKORCHAT_WS_ID="$FALKORCHAT_WS_ID" \
FALKORDB_HOST="$FALKORDB_HOST" FALKORDB_PORT="$FALKORDB_PORT" \
  "$REPO_DIR/scripts/seed_salesperson.sh" "$FALKORCHAT_WS_ID"
echo "      Preflight: verify_salesperson.sh"
if ! FALKORCHAT_WS_ID="$FALKORCHAT_WS_ID" \
     FALKORDB_HOST="$FALKORDB_HOST" FALKORDB_PORT="$FALKORDB_PORT" \
     "$REPO_DIR/scripts/verify_salesperson.sh" "$FALKORCHAT_WS_ID"; then
  echo "ERROR: salesperson/order-fulfillment def verification failed — see output above." >&2
  exit 1
fi

# ── 8. Build the SPA ──────────────────────────────────────────────────────────
echo "[8/$TOTAL_STEPS] Building the SPA ($SALESPERSON_DIR)..."
if [ ! -d "$SALESPERSON_DIR" ]; then
  echo "ERROR: salesperson component not found at $SALESPERSON_DIR" >&2
  echo "       Set SALESPERSON_DIR if the component lives elsewhere." >&2
  exit 1
fi
if [ ! -x "$SALESPERSON_DIR/build.sh" ]; then
  echo "ERROR: $SALESPERSON_DIR/build.sh not found or not executable." >&2
  echo "       The SPA scaffold (plan step S5) is expected to have landed it." >&2
  exit 1
fi
# build.sh itself fails loudly and specifically when Node is missing, wrong,
# or resolves to the WSL2 Windows shim (see salesperson/AGENTS.md) — no need
# to duplicate that check here. It also verifies its own dist/index.html.
# shellcheck disable=SC2086
( cd "$SALESPERSON_DIR" && ./build.sh ${SALESPERSON_BUILD_ARGS:-} )

# Redundant top-level guard: FALKORCHAT_STOREFRONT_DIR may have been overridden
# to point somewhere other than what build.sh just produced — fail loudly here
# rather than let uvicorn come up and 404 every /shop request silently.
if [ ! -f "$FALKORCHAT_STOREFRONT_DIR/index.html" ]; then
  echo "ERROR: no built bundle at $FALKORCHAT_STOREFRONT_DIR/index.html" >&2
  echo "       (FALKORCHAT_STOREFRONT_DIR=$FALKORCHAT_STOREFRONT_DIR)" >&2
  exit 1
fi
echo "      Bundle present at $FALKORCHAT_STOREFRONT_DIR — ok"

# ── 9. Start uvicorn (storefront deployment) ─────────────────────────────────
echo "[9/$TOTAL_STEPS] Starting uvicorn on http://localhost:8000..."
echo ""
echo "      ══════════════════════════════════════════════════════════════"
echo "      Workspace: ws:${FALKORCHAT_WS_ID}  (pinned — never config.py's 'acme' default)"
echo "      User:      $FALKORCHAT_USER_ID   |  Dim: $EMBEDDING_DIM"
echo "      AI agent:  enabled=$FALKORCHAT_ENABLE_AGENT  id=$FALKORCHAT_AGENT_ID"
echo "      Workflow:  enabled=$FALKORCHAT_WORKFLOW_ENABLED  trigger=${FALKORCHAT_TRIGGER_DEF_KEY}@${FALKORCHAT_TRIGGER_DEF_VERSION}  fallthrough=${FALKORCHAT_TRIGGER_RESPONDER_FALLTHROUGH}"
echo "      Model:     $SHOP_MODEL"
echo "      Storefront: enabled=$FALKORCHAT_STOREFRONT_ENABLED  dir=$FALKORCHAT_STOREFRONT_DIR"
echo "      Turn workers: $FALKORCHAT_STOREFRONT_TURN_WORKERS  (concurrent storefront turns)"
echo "      Model config: opencode=$FALKORCHAT_OPENCODE_CONFIG  overlay=${FALKORCHAT_MODEL_CONFIG:-<falkor-chat>/config/models.json}"
echo "      Shop:      http://localhost:8000/shop"
if [ -z "${FALKORCHAT_STOREFRONT_PRESENTER_KEY:-}" ]; then
  echo "      Presenter: no presenter page, because FALKORCHAT_STOREFRONT_PRESENTER_KEY is not set."
  echo "                 Cost notices of paid models still appear in this terminal and on the dashboard."
  echo "                 Totals: $REPO_DIR/scripts/shop_spend.sh"
  echo "                 Clear a notice: $REPO_DIR/scripts/shop_spend.sh --dismiss 10   (its US\$ step)"
fi
echo "      UVICORN_ARGS: $UVICORN_ARGS  (--reload OFF)"
echo "      Log config:   $LOG_CONFIG_DESC"
echo "      Stop with Ctrl+C (FalkorDB keeps running in background)"
echo "      ══════════════════════════════════════════════════════════════"
echo ""

export FALKORCHAT_WS_ID FALKORCHAT_USER_ID FALKORDB_HOST FALKORDB_PORT
export FALKORCHAT_EMBEDDING_DIM="$EMBEDDING_DIM"
export FALKORCHAT_ENABLE_AGENT FALKORCHAT_AGENT_ID
export FALKORCHAT_WORKFLOW_ENABLED FALKORCHAT_WORKFLOW_SWEEP_INTERVAL_S
export FALKORCHAT_TRIGGER_DEF_KEY FALKORCHAT_TRIGGER_DEF_VERSION
export FALKORCHAT_TRIGGER_RESPONDER_FALLTHROUGH
export FALKORCHAT_STOREFRONT_ENABLED FALKORCHAT_STOREFRONT_DIR FALKORCHAT_STOREFRONT_TURN_WORKERS
export FALKORCHAT_OPENCODE_CONFIG
# FALKORCHAT_STOREFRONT_PRESENTER_KEY is intentionally NOT defaulted here —
# it is exported only if the caller already set it in their environment.
exec "$VENV_DIR/bin/uvicorn" falkorchat.app:app $UVICORN_ARGS ${LOG_CONFIG_ARGS[@]+"${LOG_CONFIG_ARGS[@]}"}
