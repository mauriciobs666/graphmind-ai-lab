#!/usr/bin/env bash
# ensure_demo_models.sh — K-066: make sure LM Studio has the storefront demo's
# models loaded, with the demo settings, before the storefront serves.
# start_demo.sh runs it before uvicorn; it is also safe to run on its own.
#
# The demo set is derived as the server resolves it (never from a copy):
#   chat model — the choice made with set_shop_model.sh in ws:$FALKORCHAT_WS_ID, else the
#                salesperson def's own model, else the overlay's `step` default. One that is
#                not on this machine or a private network is not in LM Studio: everything
#                below is skipped with a notice, exit 0 (the storefront never embeds)
#   embedder   — the overlay's `embedding` default (FALKORCHAT_MODEL_CONFIG)
# resolved through ModelGateway, so the LM Studio URL it checks is the lmstudio
# baseURL in FALKORCHAT_OPENCODE_CONFIG — the one the server will call.
#
# Behaviour: reads GET <lmstudio>/api/v0/models, then
#   - stops (exit 1) if any model OUTSIDE the set is loaded (e.g. qwen, which the
#     :8200 agent-team server may be using), or the chat model is loaded with a
#     context other than 8192 — it never unloads or reloads anything;
#   - loads whichever demo model is missing, each at its own context: `lms load <id>
#     -c <ctx> --gpu max --identifier <id> -y`, ctx 8192 for the chat model and 2048
#     for the embedder (it embeds one text at a time; 2048 fits every document chunk and
#     stored message, longer ones are left to K-100 chunking — K-099 and
#     docs/test-reports/embedder-context-report.md), then re-reads the API
#     to confirm (waiting up to 30 s while a just-loaded model still reports `loading`;
#     ENSURE_DEMO_MODELS_SETTLE_S / _INTERVAL_S override it for tests; a value that
#     isn't a finite number of seconds — > 0 for the interval, >= 0 for the wait — is
#     a refusal);
#   - does nothing when both are already loaded (idempotent; no CLI needed);
#   - then, on success, checks the embedder's real context with `lms ps --json` (the
#     API misreports it as 2048) and only WARNS, with the reload command, when it isn't
#     2048 — the embedder is shared with the :8200 agent-team server, so a mismatch is
#     never a refusal or a reload. No CLI -> a "not checked" note.
# GPU offload is not observable — see scripts/ensure_demo_models.py's docstring.
#
# Env vars:
#   LMS_CLI                    path to the lms CLI (lms or lms.exe). Unset: `lms`, then
#                              `lms.exe`, on PATH. Needed when a load is needed (absent
#                              then -> stop with load-it-yourself instructions) and for
#                              the advisory embedder-context check (absent -> skipped).
#                              WSL example: LMS_CLI=/mnt/c/Users/<you>/.lmstudio/bin/lms.exe
#   FALKORCHAT_OPENCODE_CONFIG gives the LM Studio baseURL; must match what the server gets.
#                              Unset: $HOME/.config/opencode/opencode.local.json if present
#                              (INFO line), else the shared opencode.json (WARNING) — the
#                              same order as start_demo.sh (scripts/shlib/opencode_config.sh).
#   FALKORCHAT_MODEL_CONFIG    the overlay. Unset: $HOME/.config/graphmind-ai-lab/models.json
#                              if present, checked before anything is loaded; else the
#                              shipped falkor-chat/config/models.json
#                              (scripts/shlib/model_overlay.sh).
#
#   FALKORCHAT_WS_ID           the shop's workspace (default: demo), read from
#                              FALKORDB_HOST:FALKORDB_PORT (127.0.0.1:6379)
#
# Options: --print-set   print the derived set and LM Studio URL as JSON, then exit.
#          --model REF   check this <provider/model> instead; the workspace is not read.
#
# Exit: 0 ready · 1 refused/failed (the message says what to do) · 2 usage ·
#       3 the URL answered but is not LM Studio — HTTP 404/405, or a 200 that is not
#         LM Studio's JSON (only then is DEMO_ENSURE_MODELS=0 apt; any other HTTP error,
#         or an answer cut off mid-body, is 1).

usage() { sed -n '2,/^$/p' "$0" | sed 's/^# \{0,1\}//'; }
case "${1:-}" in -h|--help) usage; exit 0 ;; esac

set -euo pipefail

# shellcheck source=shlib/opencode_config.sh
. "$(dirname "$0")/shlib/opencode_config.sh"
resolve_opencode_config
# shellcheck source=shlib/model_overlay.sh
. "$(dirname "$0")/shlib/model_overlay.sh"
resolve_model_overlay

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
PY="$REPO_DIR/server/.venv/bin/python"

[ -x "$PY" ] || {
  echo "ERROR: venv missing at $REPO_DIR/server/.venv — run: cd server && python3 -m venv .venv && .venv/bin/pip install -e '.[dev]'" >&2
  exit 1
}
check_model_overlay "$PY"

export FALKORCHAT_OPENCODE_CONFIG
exec "$PY" "$REPO_DIR/scripts/ensure_demo_models.py" "$@"
