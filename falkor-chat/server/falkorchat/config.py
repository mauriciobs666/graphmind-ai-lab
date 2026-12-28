"""Configuration and the single auth/tenancy seam (DESIGN §14.3).

The hardcoded M1 scope lives here and is injected at exactly one place
(`api.get_context`). When real auth lands (token -> user + workspace claim,
or the `identity` graph as source of truth) only `get_context` changes —
services and the repository already take `ws`/`actor` as parameters.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from . import spend

# ── M1 single hardcoded tenant (DESIGN §14.1) ──────────────────────────────────
WS_ID: str = os.environ.get("FALKORCHAT_WS_ID", "acme")
USER_ID: str = os.environ.get("FALKORCHAT_USER_ID", "u1")

# ── Reference graph name (GAL-I01-D0001) ───────────────────────────────────────
# The global reference graph's NAME is configurable so a test suite can point at a
# throwaway graph instead of the live one. Default `reference` leaves production
# byte-identical; `tests/conftest.py` and `scripts/test_queries.sh` set a throwaway.
REFERENCE_GRAPH: str = os.environ.get("FALKORCHAT_REFERENCE_GRAPH", "reference")

# ── FalkorDB connection ────────────────────────────────────────────────────────
FALKORDB_HOST: str = os.environ.get("FALKORDB_HOST", "127.0.0.1")
FALKORDB_PORT: int = int(os.environ.get("FALKORDB_PORT", "6379"))
# Client socket timeouts in seconds (DEF-2). An unreachable instance must fail
# fast and loud — on WSL2 a dead port can blackhole (no RST) instead of
# refusing, so without a connect timeout startup hangs for minutes with zero
# output. `SOCKET_TIMEOUT` bounds each command round-trip client-side; long
# GraphRAG reads that need more pass a per-query `timeout=` override instead
# (DESIGN §10 posture).
FALKORDB_CONNECT_TIMEOUT: float = float(os.environ.get("FALKORDB_CONNECT_TIMEOUT", "5"))
FALKORDB_SOCKET_TIMEOUT: float = float(os.environ.get("FALKORDB_SOCKET_TIMEOUT", "10"))

# ── GraphRAG / embeddings (K-008, DESIGN §1.3) ─────────────────────────────────
# The embedding dimension is FIXED at vector-index creation and must match the
# workspace's `Message.embedding`/`Chunk.embedding` indexes. Default tracks the
# model-neutral bootstrap default (1536); real M2 GraphRAG workspaces are created
# at 1024 (Qwen3-Embedding-0.6B) — set FALKORCHAT_EMBEDDING_DIM to match, because
# a wrong-dim vecf32 write is silently accepted and then drops out of ANN.
#
# NOT touched by K-042/FR-20: this is DDL-time/write-path input (§4.5), a different
# thing from a model's own declared output width (which the overlay's per-model
# `dim` now carries, authoritative when present — this stays the fallback).
EMBEDDING_DIM: int = int(os.environ.get("FALKORCHAT_EMBEDDING_DIM", "1536"))

# ── LLM/embedding provider & model config (K-042, FR-1/FR-2/FR-11/FR-20) ───────
# Model choice is no longer an env var (FR-20) — see `modelconfig.ModelGateway`.
# Two files: the pristine shared OpenCode file (no product default — a home-dir
# default is the "works on my box" failure mode; `scripts/start_server.sh` supplies
# the dev convenience default) and falkor-chat's own overlay (in-repo default).
OPENCODE_CONFIG_PATH: str | None = os.environ.get("FALKORCHAT_OPENCODE_CONFIG")
_DEFAULT_MODEL_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "models.json"
MODEL_CONFIG_PATH: str = os.environ.get(
    "FALKORCHAT_MODEL_CONFIG", str(_DEFAULT_MODEL_CONFIG_PATH)
)

# AC-13 tripwire: the four env vars K-042 replaced. Kept as a tuple (not inlined into
# the function below) so a test can assert against the exact list.
LEGACY_MODEL_ENV_VARS: tuple[str, ...] = (
    "FALKORCHAT_LLM_BASE_URL", "FALKORCHAT_LLM_MODEL",
    "FALKORCHAT_EMBEDDING_BASE_URL", "FALKORCHAT_EMBEDDING_MODEL",
)


def assert_no_legacy_model_env() -> None:
    """FR-20/AC-13: refuse to start if a legacy model-config env var is set.

    Called from `ModelGateway.from_env()` — i.e. only when an LLM consumer is
    actually being wired (§4.1's "required only when wired" rule), so a library
    import with no consumer enabled never trips this. Names every legacy var that
    is set (not just the first) and points at the two replacement files.
    """
    present = [name for name in LEGACY_MODEL_ENV_VARS if name in os.environ]
    if present:
        raise RuntimeError(
            "legacy model configuration env var(s) " + ", ".join(present) +
            " are set, but K-042 replaced them with two config files: "
            "FALKORCHAT_OPENCODE_CONFIG (providers, no product default) and "
            f"FALKORCHAT_MODEL_CONFIG (falkor-chat overlay, default "
            f"{MODEL_CONFIG_PATH}). Unset the legacy var(s) and configure models "
            "via those two files instead — see config/opencode.example.json and "
            "config/models.json."
        )

# ── AI agent participant (K-013/K-014, DESIGN §M2) ─────────────────────────────
# The workspace Agent the responder posts as. `AGENT_ID` must match the `agentId`
# registered in the workspace (see `scripts/seed_demo.sh`) and is wired into
# `AgentResponder(agent_id=…)`; `@mention`-ing it in a message triggers a reply.
AGENT_ID: str = os.environ.get("FALKORCHAT_AGENT_ID", "assistant")


def _env_flag(name: str, default: bool = False) -> bool:
    """Parse a boolean env var. Truthy: 1/true/yes/on (case-insensitive)."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_count(name: str, default: int) -> int:
    """Parse an env var that is a number of things, at least 1."""
    raw = os.environ.get(name) or str(default)
    if not raw.strip().isdecimal() or int(raw) < 1:
        raise ValueError(f"{name}={raw!r} must be a whole number, at least 1")
    return int(raw)


def _env_csv(name: str, default: tuple[str, ...]) -> tuple[str, ...]:
    """Parse a comma-separated env var into an order-preserving tuple.

    An unset **or effectively empty** value (blank, `","`, all-whitespace) falls
    back to `default`: the one consumer is the storefront's locale enum, and an
    empty tuple there would reject every language a participant could pick,
    turning a typo in the operator's shell into a demo where nobody can join.
    """
    raw = os.environ.get(name)
    if raw is None:
        return default
    parts = tuple(part.strip() for part in raw.split(",") if part.strip())
    return parts or default


# Whether `falkorchat.app:app` wires the live LM-Studio-backed embedder + LLM +
# responder. **Off by default** so importing the module (and the pytest baseline)
# stays network-free — the served app turns it on via `FALKORCHAT_ENABLE_AGENT=1`
# (see `scripts/start_server.sh`). Constructing the clients is itself offline; the
# network is only touched when a posted message schedules the background tasks.
ENABLE_AGENT: bool = _env_flag("FALKORCHAT_ENABLE_AGENT", default=False)

# ── M3 workflow engine (K-022/K-023) ───────────────────────────────────────────
# Whether `falkorchat.app:app` wires the LLM-native workflow executor + trigger. When
# on, an `@mention` of `AGENT_ID` starts (or a plain reply resumes) a run of the
# `TRIGGER_DEF_KEY`@`TRIGGER_DEF_VERSION` def; when off (the default) the app is exactly
# the M2 wiring and the import + pytest baseline stay network-free. The trigger holds the
# responder for its no-workflow fall-through, so exactly one handler fires per message.
WORKFLOW_ENABLED: bool = _env_flag("FALKORCHAT_WORKFLOW_ENABLED", default=False)
# The materialized def an `@mention` starts — must match the seeded `key`/`version`
# (see `scripts/seed_workflows.sh`) or the trigger's @mention-to-start step never fires.
TRIGGER_DEF_KEY: str = os.environ.get("FALKORCHAT_TRIGGER_DEF_KEY", "triage")
TRIGGER_DEF_VERSION: str = os.environ.get("FALKORCHAT_TRIGGER_DEF_VERSION", "v1")
# Whether `WorkflowTrigger` keeps the M2 responder for its step-4 fall-through
# (`trigger.py` rule 4). **On by default** — every existing deployment keeps the
# behaviour it has today. Off (`FALKORCHAT_TRIGGER_RESPONDER_FALLTHROUGH=0`) wires
# `WorkflowTrigger(responder=None)`, so a message that matches no workflow reaches
# nothing at all. The storefront demo is **designed** to turn it off
# (`salesperson-ui.md` §4.3 part 4) but **nothing sets it yet** — the launcher that
# would, `scripts/start_demo.sh`, is S11, so today an operator clears it by hand.
# The reason it must be cleared there: the responder's retrieval is workspace-WIDE
# (`services.hybrid_search` with `channel_id=None`), which would let one
# participant's question surface another participant's messages — so the
# fall-through is to be made structurally unreachable rather than merely unlikely.
TRIGGER_RESPONDER_FALLTHROUGH: bool = _env_flag(
    "FALKORCHAT_TRIGGER_RESPONDER_FALLTHROUGH", default=True
)
# K-028 — how often the in-process sweep tick runs (seconds), read only where
# `WORKFLOW_ENABLED` is already read (`app._build_default_app`). `POST
# /workflow-runs/due` (the manual/cron entry point) is unaffected by this value.
WORKFLOW_SWEEP_INTERVAL_S: float = float(
    os.environ.get("FALKORCHAT_WORKFLOW_SWEEP_INTERVAL_S", "30")
)

# ── Salesperson storefront deployment (salesperson-ui §4.9) ──────────────────
# Whether `falkorchat.app:app` is the *storefront* deployment rather than the dev
# one. **Off by default**, so `uvicorn falkorchat.app:app` and the whole existing
# test suite keep today's app shape. When on, `_build_default_app` derives BOTH
# `create_app(mount_mcp=...)` and `create_app(dev_surface=...)` from it as
# `not STOREFRONT_ENABLED`, so the unauthenticated surfaces — `api.build_router`,
# the `/` static mount and `/mcp` — are not registered at all.
#
# Note what is deliberately absent: there is **no env var for `dev_surface`**. It is
# a `create_app` parameter only (§4.9 move 1), so no operator setting can put the
# legacy surface back while storefront participants exist — the dangerous
# configuration is not expressible, rather than merely discouraged.
STOREFRONT_ENABLED: bool = _env_flag("FALKORCHAT_STOREFRONT_ENABLED", default=False)

# The **served** SPA build directory, mounted at `/shop` by `create_app` and the
# root of the product-image manifest (`<dir>/products/`, §4.7). `None` when unset
# — deliberately not `""`, which `Path("")` turns into the process working
# directory and would silently serve whatever the operator happened to `cd` into.
# The storefront deployment must set it (`scripts/start_demo.sh`, S11); it is the
# *built* output (`salesperson/dist/`), never the source tree, because the image
# manifest is built from what is actually served (§4.7).
STOREFRONT_DIR: str | None = os.environ.get("FALKORCHAT_STOREFRONT_DIR") or None

# The single operator secret for the presenter surface (§4.3, OQ-5) — exchanged at
# `POST /shop/api/presenter/session` for a presenter bearer token. That route is
# delivered, so setting a key today makes presenter login work by `curl` or test;
# the `/shop/presenter` **screen** that types it is **not built yet — S12b/S12d**.
# It is demo-session scoping, not authentication: no accounts, no per-user
# credentials.
#
# **Empty means "no presenter surface", and must never authenticate.** Every
# check of it goes through `hmac.compare_digest`, and `compare_digest("", "")` is
# `True` — so a presenter login path must reject an unset key *before* comparing,
# or an unconfigured deployment hands the reset-everyone button to whoever sends
# an empty key first.
STOREFRONT_PRESENTER_KEY: str = os.environ.get("FALKORCHAT_STOREFRONT_PRESENTER_KEY", "")

# §4.4 measure 1 — **delivered.** `max_workers` of the storefront's own bounded
# turn executor (`Storefront.__init__`), which is where every agent turn runs:
# `POST /shop/api/messages` reserves the turn, writes the message, submits and
# answers, so a deep turn queue never touches anyio's default thread limiter and
# poll reads stay instant. **Changing it moves two things a participant can
# see: how many turns run at once, and the `turn.queuePosition`
# `GET /shop/api/state` reports.** The second is easy to miss, because this
# constant is not a term in that number — `Storefront.turn_payload` derives it
# from the turn map alone, counting the `queued` entries booked earlier than
# this one and never reading `turn_workers` (§5.2 *The queue position*). What it
# does read is *which* entries are still `queued`, and a running turn occupies a
# worker rather than a place in line, so it is left out of the count: raising
# this moves turns out of the waiting line sooner and every position behind them
# falls. Measured against the delivered `turn_payload`, five simultaneous
# arrivals, the fifth one's position — `turn_workers=1` → `3`, `=2` → `2`,
# `=4` → `0` (`docs/reviews/salesperson-ui-impl.md` `## Pass 20`, P20-2).
# **Absence from the derivation is not independence:** the claim that setting
# this leaves `turn.queuePosition` alone stood in this comment until Pass 20
# measured it false; do not write it back. The definition
# this comment carried until S9a-fix — *a position is how many accepted turns
# were unfinished when this one arrived* — told a fifth arrival behind four
# running turns `4` while it was first in line
# (`docs/reviews/salesperson-ui-impl.md` `## Pass 17`, P17-2). Sized to LM
# Studio's configured parallelism: that is the reason for the default, which
# tracks the model server, not anything about the web tier. `start_demo.sh` sets 16
# for a hosted model and 2 for a local one (`scripts/set_shop_model.py`).
STOREFRONT_TURN_WORKERS: int = int(os.environ.get("FALKORCHAT_STOREFRONT_TURN_WORKERS", "4"))

# §4.8/§7 of the graph note: how long either reset waits for in-flight turns to
# drain before giving up and changing nothing (`503 quiesce_timeout`). S9 wired
# `Storefront.set_turn_state` into the turn executor, so the turn map is
# populated for every turn and this wait has something to act on — measured
# both ways (`docs/test-reports/salesperson-ui-s9-report.md`, finding D-1): a
# short window against a held turn answers the `503` and resets nothing; a
# window that comfortably covers the turn instead waits it out and then
# resets. While a turn is live, a second post from the same participant
# answers `409 turn_in_progress` and is not written, and `GET /shop/api/state`
# reports the turn as `thinking`, not idle.
# The **stop-intake** designed to precede the wait is still S10's. The value is
# chosen comfortably under the model call's own limit (45 s for the hosted shop
# model, 180 s for a local one), so a stuck turn cannot hold
# the reset past the point where the presenter gives up on it.
STOREFRONT_QUIESCE_S: float = float(os.environ.get("FALKORCHAT_STOREFRONT_QUIESCE_S", "30"))

# S10's presenter-login rate limiter: a fixed delay `Storefront.presenter_login`
# sleeps on **every** attempt, wrong key or right, so response timing cannot
# distinguish the two any more than `hmac.compare_digest` already refuses to.
# Decided rather than left open (`docs/reviews/salesperson-ui.md` `## Pass 7`,
# P7-5): the rejected alternative is a lockout after N failed attempts, which
# — with exactly one shared presenter key (§4.3) — is a self-DoS: anyone on
# the LAN could lock the presenter out of their own demo mid-show. So the
# counter this delay pairs with
# (`Storefront.presenter_login_failures`) is logged and exposed to the operator
# and never changes what a login attempt answers.
STOREFRONT_PRESENTER_LOGIN_DELAY_S: float = float(
    os.environ.get("FALKORCHAT_STOREFRONT_PRESENTER_LOGIN_DELAY_S", "1.0")
)

# The languages a participant may join in (FR-3/AC-9) — the enum `POST
# /shop/api/session` validates against and the set the SPA ships bundles for
# (S12c). Comma-separated; order is the UI's offer order.
STOREFRONT_LOCALES: tuple[str, ...] = _env_csv(
    "FALKORCHAT_STOREFRONT_LOCALES", ("en", "pt-BR", "es")
)

# The spending record (cyber-storefront §3.9, FR-19): with the storefront enabled, every model
# call to an address outside this machine and its private networks is counted in this SQLite
# file, and each further FALKORCHAT_SPEND_WARN_USD dollars (default 5; kept here in billionths
# of a dollar) raises a warning. The dashboard and `scripts/shop_spend.sh` read the same file,
# so the path must be absolute.
SPEND_DB: str = spend.db_path_from_env()
SPEND_WARN_STEP: int = spend.warn_step_from_env()

# How many messages of the conversation the shop's agent is sent (cyber-storefront note §7.1).
STOREFRONT_THREAD_WINDOW: int = _env_count("FALKORCHAT_STOREFRONT_THREAD_WINDOW", 12)

# The record of a measured run (cyber-storefront §3.10, `turn_record.py`): an absolute path
# outside the repository, because the file holds chat texts. Unset, nothing is recorded.
TURN_RECORD: str | None = os.environ.get("FALKORCHAT_TURN_RECORD") or None

# §4.4 measure 2 — **delivered.** `create_app`'s `_lifespan` assigns this to
# `anyio.to_thread.current_default_thread_limiter().total_tokens` **before
# `yield`**, which is the only place it can be done: the limiter is event-loop
# scoped and raises `anyio.NoEventLoopError` outside a running loop. So setting
# it changes how many sync endpoints FastAPI will offload concurrently — anyio's
# own default is 40 — on **every** deployment this app builds, not only the
# storefront one. Headroom for the poll path, explicitly **not** load-bearing:
# measure 1's turn executor is what keeps agent turns off this limiter in the
# first place, which is why the value is generous rather than tuned.
THREAD_LIMIT: int = int(os.environ.get("FALKORCHAT_THREAD_LIMIT", "100"))

# ── Stopping without losing work (GAL-F0080) ───────────────────────────────────
# While this file exists the server refuses every request that is not a read and pauses the
# workflow sweep; `/health` then also shows what is unfinished (`inflight.py`). Both everyday
# start scripts set it. Unset or empty: none of that, and `/health` is `{"status": "ok"}`.
DRAIN_FILE: str | None = os.environ.get("FALKORCHAT_DRAIN_FILE") or None


@dataclass(frozen=True)
class CallContext:
    """The resolved actor + workspace for one call.

    `ws` is the workspace id (graph key is ``ws:{ws}``); `actor` is the member
    id (a `userId` or an `agentId`) attributed as author / reader.
    """

    ws: str
    actor: str


def get_context() -> CallContext:
    """The single auth/tenancy seam (DESIGN §14.3).

    M1 resolves every call to one hardcoded tenant. Both front doors (REST and
    MCP) attribute calls through here, so when real auth lands (token -> user +
    workspace claim) only this function changes. MCP ignores any client-supplied
    `from` and attributes to this configured actor (plan Q#1).
    """
    return CallContext(ws=WS_ID, actor=USER_ID)
