"""Domain logic — the invariants live here (DESIGN §14.2).

`services.py` is the only layer that:
  * generates ids and timestamps (server clock — never client-supplied),
  * picks the first-vs-subsequent §4 message write variant,
  * validates that mentions resolve to known members before writing,
  * constructs `cursorId` and decides read-only vs read-write for `read_messages`.

Both front doors (`api.py` REST, `mcp.py` MCP tools) are thin adapters over
these methods; they carry no business logic.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import unicodedata
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import RedisError, ResponseError
from redis.exceptions import TimeoutError as RedisTimeoutError

from . import chunking, config, extraction, pricing, proof_defs, update_detection
from .config import CallContext
from .guards import CMP_KINDS, WorkflowConfigError, validate_cmp
from .modelconfig import ModelConfigError, ModelResolutionError

# `MemberIdCollisionError`/`EmbeddingDimensionError`/`WorkflowDef*Error` are
# re-exported (redundant-alias idiom) as part of the service error surface: the
# repository owns them (the §2/§7 status-row contract, the §6 embedding-write
# validation, the §11 workflow error types); they live there only to avoid an
# import cycle.
from .querygen import CompiledQuery
from .repository import EmbeddingDimensionError as EmbeddingDimensionError
from .repository import MemberIdCollisionError as MemberIdCollisionError
from .repository import Repository
from .repository import StepBudgetExceededError as StepBudgetExceededError
from .repository import WorkflowDefConflictError as WorkflowDefConflictError
from .repository import WorkflowDefNotFoundError as WorkflowDefNotFoundError
from .repository import WorkflowDefSpecError as WorkflowDefSpecError
from .repository import WorkflowInputRejectedError as WorkflowInputRejectedError
from .repository import WorkflowRunNotFoundError as WorkflowRunNotFoundError
from .repository import WorkflowRunNotWaitingError as WorkflowRunNotWaitingError

# `MAX_CONFIG_LEN`/`DEFAULT_SWEEP_LIMIT` are opaque-payload/batch-size bounds
# declared once at the REST boundary; the service reuses those numbers for
# bounds pydantic structurally CANNOT enforce (the size of the **merged** run
# ctx, plan m-5; `sweep_due_workflow_runs`'s own `limit` default, K-028).
# `schemas.py` is a leaf module (pydantic only), so this import adds no cycle
# and no layering inversion: the constant flows boundary → service, never
# logic service → boundary. `MAX_SWEEP_LIMIT` (the REST-only upper bound on
# `SweepDueWorkflowRunsIn.limit`) stays in `schemas.py` alone — the service
# itself never caps `limit` (an MCP/direct caller is trusted the same way
# every other service method already is). (K-028 v3's plan text describes the
# reverse direction — `services.py` defining these two and `schemas.py`
# importing them — but that deadlocks at import time in every module-load
# order, since `services.py` already imports from `schemas.py` here; verified
# empirically while wiring `schemas.SweepDueWorkflowRunsIn`. Keeping both
# constants on the boundary side, mirrored the same direction as
# `MAX_CONFIG_LEN`, is the only shape that doesn't deadlock.)
from .schemas import (
    DEFAULT_SWEEP_LIMIT,
    MAX_BATCH_SIZE,
    MAX_CONFIG_LEN,
    MAX_DIFF_PREVIEW,
    MAX_DOCUMENT_CHARS,
    MAX_KEY_LEN,
    MAX_MENTIONS,
    MAX_NAME_LEN,
    MAX_SOURCE_FORMAT_LEN,
    MAX_TEXT_LEN,
)
from .transport import ProviderCallError

_log = logging.getLogger(__name__)

# ── §11 workflow spec whitelists (plan §B5 / DESIGN §6.1) ───────────────────────
WORKFLOW_KINDS: frozenset[str] = frozenset({"conversation", "process"})
# `agent` is the M3 LLM-native node kind (§3) — a plain-language system prompt the
# model runs as a bounded, tool-scoped agent. `type` stays opaque in-graph (rule 8);
# this whitelist only gates what a def may declare at publish time.
STEP_TYPES: frozenset[str] = frozenset(
    {"prompt", "tool", "decision", "human", "message", "wait", "agent"}
)
# Step types that park the run pending an outside actor (a person for `human`, a
# signalling system for `wait` — mechanically identical to the engine, K-024 D-C). Both
# MUST declare `config.waitsForHuman: true`: the executor's OUTCOME B keys on exactly
# that flag, so a parking step without it self-loops (OUTCOME C) until the step budget
# kills the run — a silent, expensive footgun best caught at authoring time.
WAITING_STEP_TYPES: frozenset[str] = frozenset({"human", "wait"})

# ── §12 run-ctx keys the engine owns — never caller-supplied (K-024 M-2/F-6) ────
# `threadId` is the resume denorm anchor: `_drive_loop`'s suspend copies it into
# `WorkflowRun.waitingThreadId`, and `trigger.py` step 2 resumes ANY waiting run
# whose `waitingThreadId` matches a posted message's thread — before it even looks
# at mentions. A caller-set `threadId` would therefore park a process run against a
# live chat thread and let the next ordinary human message drive it one step with
# no input and no guard data. `error` is the diagnostic note `fail_run` stamps.
# Enforced in the SERVICE (both the start ctx and submitted input), not only in
# `schemas.py`: MCP tools and direct service callers never see those REST models.
#
# `timerFired` (K-028 v3, `docs/plans/workflow-timers.md` §3.3) is the sweep's
# step-scoped escalation marker — `Services.sweep_due_workflow_runs` is the ONLY
# writer, via `resume_run_with_ctx` (§12.13). Its structural guarantee (a human/API
# caller can never set or spoof it) is exactly this reservation: both ctx-mutating
# entry points (`start_workflow_run`'s untriggered ctx, `submit_workflow_input`'s
# input) already reject any `RESERVED_CTX_KEYS` member before merging anything, so
# one frozenset addition closes both paths with no other code change. This is what
# makes the escalation guard (`ctx.timerFired == "<step's own key>"`) genuinely
# false until a real sweep-triggered resume happens — see the guard's own publish-
# time invariant below for the full mechanism.
TIMER_FIRED_CTX_KEY = "timerFired"
RESERVED_CTX_KEYS: frozenset[str] = frozenset({"threadId", "error", TIMER_FIRED_CTX_KEY})

# The keys `start_workflow_run`'s CHAT path writes into the initial run ctx itself
# (salesperson-ui S2/F-3). Every one of them MUST be a member of `RESERVED_CTX_KEYS`
# above: that membership is precisely what makes `_reject_reserved_keys` a complete
# guard for the merge, and therefore what makes the merge *direction* a safety net
# rather than the only thing standing between a caller and the §2.4 resume anchor.
# Add a non-reserved anchor key here (a `channelId`, a `locale`) and the direction
# becomes silently load-bearing. The invariant is pinned by test — see
# `test_chat_start_anchor_keys_are_all_reserved` — not by this comment.
CHAT_START_ANCHOR_KEYS: frozenset[str] = frozenset({"threadId"})

# Statuses a run may legitimately hold after the executor's M-1 fault net has
# stamped it (K-024 D-G / m-12). Anything else — notably a still-`running` zombie —
# means the fault escaped before `fail_run` landed, and the service re-raises so the
# caller gets a 500 rather than a success-shaped envelope describing a broken run.
TERMINAL_OR_PARKED_STATUSES: frozenset[str] = frozenset({"failed", "done", "waiting"})


class WorkflowEngineDisabledError(RuntimeError):
    """The workflow executor is not wired into this app (K-024 D-G, folds OQ-1).

    A **named** `RuntimeError` subclass on purpose: it maps cleanly to 503 in
    `app._register_error_handlers` without a blanket `RuntimeError` handler that
    would mask genuine bugs, and any existing `pytest.raises(RuntimeError)` stays
    green. Lives here, not in `repository.py`: wiring the engine is a service-layer
    concern and no repository code can raise it.
    """


class SearchNotAvailableError(RuntimeError):
    """`search_documents` has no `ModelGateway` wired (K-050 M5 Stage 2).

    Same posture as `WorkflowEngineDisabledError` — a **named** `RuntimeError`
    subclass, not a `ServiceError`, because this is a deployment-configuration
    gap (no embedding model resolvable), not a caller mistake: maps to 503 in
    `app._register_error_handlers`, mirroring the workflow-engine precedent
    exactly rather than the generic `ServiceError` 400 default.
    """

# ── GraphRAG read posture (K-007 TIMEOUT / DESIGN §10) ──────────────────────────
# The FalkorDB global TIMEOUT default is 1000 ms and writes ignore it; GraphRAG
# reads (ANN seed + traversal) can legitimately run longer, so they pass a single
# per-query client `timeout=` override here rather than ad-hoc per call. Uncapped
# while the deployment keeps `TIMEOUT_MAX=0`.
RAG_QUERY_TIMEOUT_MS = 5000

# ── document-ingestion2 Stage C (plan §3.3): `search_chunks` caller over-fetch ──
# `repository.search_chunks` now excludes superseded-document chunks
# post-`YIELD` (AC-4), so requesting only `k=limit` ANN candidates — the
# posture both callers below originally had, when "there is no downstream
# scope traversal to over-fetch for" still held — can under-fill below
# `limit` in a workspace with many superseded chunks ranking highly. `3` is
# an implementer-tunable RAM/recall trade-off, not load-bearing (mirrors this
# plan's own posture toward similar constants, e.g. `MAX_DOCUMENT_CHARS`) —
# picked over the plan's own `2` example for a bit more headroom against a
# heavily-superseded corpus, at negligible extra ANN cost (`k` bounds the
# candidate scan, not the response size).
#
# Shared, deliberately, by both of `search_chunks`'s production callers —
# `search_documents` below and `hybrid_search`'s `chunk_hits` pool (Stage
# C-fix Blocker 2, docs/reviews/document-ingestion2-impl.md Pass 3): both
# face the identical under-fill defect for the identical reason, so a fix to
# one without the other just moves the bug rather than closing it.
SEARCH_DOCUMENTS_OVERFETCH = 3

# ── K-039 item 3: readiness "recent triage post-success" sample size ────────────
# Last-N terminal runs of the `@mention`-triggered def sampled by
# `check_demo_readiness`'s `postSuccess` field (repository.read_recent_post_success,
# QUERIES.md §12.15). A plain module constant, mirroring RAG_QUERY_TIMEOUT_MS above
# — nobody has asked to tune this per-deployment.
POST_SUCCESS_SAMPLE_SIZE = 20

# ── K-028 — workflow timers / scheduled wakeups (docs/plans/workflow-timers.md) ──
# `MAX_WAIT_FOR_SECONDS`: the publish-time bound on `config.waitForSeconds`
# (§3.3) — 180 days, generous for an SLA/escalation use case, defensively bounded
# against an authoring typo producing an absurd duration. `DEFAULT_SWEEP_LIMIT`
# (imported above, from `schemas.py`) is `sweep_due_workflow_runs`'s own
# `limit` default (§3.5/§3.6) — `schemas.SweepDueWorkflowRunsIn` shares the
# identical number, not a duplicated one; its sibling `MAX_SWEEP_LIMIT` bounds
# the REST body field only (`schemas.py`), since the service method itself
# never caps `limit`.
MAX_WAIT_FOR_SECONDS = 180 * 24 * 3600

# ── K-078 — catalog index on a `lookup_product_fact` miss ───────────────────────
# Upper bound on `catalog_index` (docs/plans/salesperson-cart-product-id.md D5):
# comfortably above the ~15-product demo catalog. Silent truncation at this
# limit is the same posture `filter_products` already has.
CATALOG_INDEX_LIMIT = 50

# ── errors ─────────────────────────────────────────────────────────────────────


class ServiceError(Exception):
    """Base class for service-layer validation errors."""


class ChannelNotFoundError(ServiceError):
    pass


class ThreadNotFoundError(ServiceError):
    pass


class UnknownMemberError(ServiceError):
    """Raised when a mention does not resolve to a known member."""


class UnknownQuotedMessageError(ServiceError):
    """Raised when a post's `quoted_id` is not a message in the target thread.

    Decided inside the §4 write (`quotedFound=false`), so nothing was written.
    The detail is model-read (MCP) and shared by REST, so it names neither
    `quotedId` nor `quoted_id`, and says how to recover (plan
    `message-quoting.md` §3.3; asserted literally by the tests).
    """

    def __init__(self, quoted_id: str, thread_id: str) -> None:
        super().__init__(
            f"quoted message {quoted_id!r} is not a message in thread {thread_id!r}; "
            "nothing was posted. Retry without the quote, or quote the msgId of a message "
            "read from this thread."
        )


class UnknownActorError(ServiceError):
    """Raised when the context actor does not resolve to a known member.

    Guards the silent-no-op failure mode: the §4 write queries anchor on
    `MATCH (author …)`, and a missing author makes the whole write a no-op
    while the transport would still report success.
    """


class InvalidSearchQueryError(ServiceError):
    """Raised when the full-text query is rejected by RediSearch syntax."""


class DocumentTooLargeError(ServiceError):
    """Raised when `ingest_document`'s text exceeds `MAX_DOCUMENT_CHARS` (plan §3.5).

    Enforced in the service, not only at the REST pydantic boundary, so every
    front door (REST, MCP, in-process callers) is bound by the same cap — the
    `InputBoundError` posture (K-101).
    """


class MessageTooLongError(ServiceError):
    """Raised when `post_message`'s text exceeds `MAX_TEXT_LEN` (K-099).

    Same posture as `DocumentTooLargeError`: enforced in the service, not only
    at the REST pydantic boundary (`PostMessageIn.text = Field(max_length=
    MAX_TEXT_LEN)`, a 422 there), so every front door into `post_message` is
    bound by the same cap whatever its own schema declares. The cap bounds
    what reaches the embedder but does not make it fit: the embedder loads at
    2048 tokens (K-099), which a dense `MAX_TEXT_LEN` message can exceed — LM
    Studio then silently embeds only its head; chunking is K-100.
    """


class InputBoundError(ServiceError):
    """Raised when a caller-supplied value that gets stored is outside its bound (K-101).

    Every bound on a stored value is a service invariant, checked before any
    repository call, so REST, MCP and in-process callers are bound alike
    (`docs/reviews/mcp-input-bounds-rca.md` §5.2): message text (non-blank —
    stricter than REST's `min_length=1`, a stakeholder decision) and mentions
    (counted as sent, before dedup), channel name and thread title, and
    `ingest_document`'s `title`/`source_format`/`source_label`. REST's pydantic
    models still answer 422 first for the bounds they declare; whitespace-only
    message text passes them and reaches this check, a 400. Through
    `ingest_documents` a violation becomes that item's own receipt.

    `field`, `size` and `limit` name the offending value: for a too-long value
    `size` is its length and `limit` the maximum; for an empty one `size` is
    its length and `limit` the minimum. Older per-bound classes
    (`MessageTooLongError`, `DocumentTooLargeError`, `EmptyDocumentError`,
    `BatchTooLargeError`) predate this one and keep their names.
    """

    def __init__(self, field: str, size: int, limit: int, message: str) -> None:
        super().__init__(message)
        self.field = field
        self.size = size
        self.limit = limit


def _check_length(field: str, value: object, *, min_len: int, max_len: int) -> None:
    """Raise `InputBoundError` unless `value` is a string of `min_len..max_len` chars."""
    if not isinstance(value, str):
        raise InputBoundError(
            field, 0, min_len, f"{field} must be a string, got {type(value).__name__}"
        )
    if len(value) < min_len:
        raise InputBoundError(field, len(value), min_len, f"{field} must not be empty")
    if len(value) > max_len:
        raise InputBoundError(
            field, len(value), max_len,
            f"{field} is {len(value)} characters, exceeding the {max_len} limit",
        )


class MatchNotFoundError(ServiceError):
    """Raised when `confirm_match`/`reject_match` is given a `match_id` with
    no `SAME_AS` edge (K-050 M5 Stage 4, FR-10).

    `recheck_match` does NOT raise this — its repository read cannot
    distinguish "no such matchId" from "exists but isn't `rejected`," and
    both are equally a no-op there (`Repository.recheck_match` docstring).
    """


class DocumentNotFoundError(ServiceError):
    """Raised when `delete_document` is given a `document_id` with no
    matching `Document` (document-ingestion2 plan §3.5/§4 Stage A, FR-4).

    Mirrors `MatchNotFoundError`'s shape/posture exactly — an explicit-id
    lookup/action that found nothing maps to 404, not a silent no-op.
    """


class AgentNotFoundError(ServiceError):
    """Raised when `ingest_document`/`ingest_documents`'s optional `produced_by`
    names no existing `Agent` (agent-knowledge-base-strategy plan §4.1, FR-8's
    per-producer attribution).

    Mirrors `DocumentNotFoundError`'s shape/posture: an explicit-id lookup that
    resolves nothing is a loud 404, never a silent no-op or a fallback to
    `ctx.actor` — `produced_by`'s whole point is differentiating the writing
    agent from the single, process-pinned configured actor `get_context()`
    always returns, so silently attributing to `ctx.actor` instead would
    defeat exactly what it exists to fix. `repository.
    create_document_with_auto_supersede`'s `produced_by` branch guards the
    entire `Document`/`Chunk` `CREATE` on the same `ok` flag
    `UnknownActorError`'s check already relies on, so no partial `Document`
    is ever written when this fires.
    """


class DocumentUpdateNotFoundError(ServiceError):
    """Raised when `confirm_document_update`/`reject_document_update` is
    given a `match_id` with no `SUPERSEDES` edge (document-ingestion2 plan
    §3.4/§3.8/§4 Stage B, FR-3/AC-3).

    A **distinct class from `MatchNotFoundError`**, not reused — that
    class's message says "match," a confusing/wrong term for a
    document-update suggestion (plan §3.8). `recheck_document_update` does
    NOT raise this, for the same reason `recheck_match` doesn't: its
    repository read cannot distinguish "no such matchId" from "exists but
    isn't `rejected`," and both are equally a no-op there.
    """


class EmptyDocumentError(ServiceError):
    """Raised when `ingest_document`'s text is empty or whitespace-only.

    `IngestDocumentIn.text = Field(min_length=1, ...)` blocks a literal ``""``
    at the REST boundary but not a whitespace-only string; this check binds
    every front door, REST and MCP alike.
    Without it, `chunking.split_into_chunks` happily returns `[]` (it has no
    opinion on validity, by design) and `create_document` would write a real
    `Document` with zero `Chunk`s, permanently stuck at `status:'processing'`
    since nothing downstream can ever advance a chunkless document
    (`docs/reviews/document-ingestion-impl.md` MAJOR finding).
    """


class BatchTooLargeError(ServiceError):
    """Raised when `ingest_documents`'s batch exceeds `MAX_BATCH_SIZE` (plan
    §3.5/§3.6, K-050 M5 Stage 6a).

    Same posture as `DocumentTooLargeError`: enforced in the service, not
    only at the REST pydantic boundary (`IngestDocumentsIn.documents =
    Field(max_length=MAX_BATCH_SIZE)`). The MCP `items` argument is untyped on
    purpose (typing it would lose the per-item receipts), so this is the one
    place both transports are bound by the same cap.
    """


class UnknownOrderTransitionError(ServiceError):
    """Raised when the `transition` of an order isn't `fulfill`/`deliver`/`cancel`
    (§3.4 of the owning plan's graph note — the only three guarded-CAS writes
    `repository.py` §16 implements). A caller/def-authoring mistake, not a
    runtime race — a *valid* transition attempted from the wrong prior status
    is a normal, silent no-op (the repository CAS methods return `None`), not
    this error.
    """


def _default_id() -> str:
    return uuid.uuid4().hex


def _default_clock() -> int:
    """Server clock in milliseconds since the epoch."""
    return int(time.time() * 1000)


def _dedup(items: list[str]) -> list[str]:
    """Order-preserving de-duplication."""
    return list(dict.fromkeys(items))


def _serialize_opaque(value: Any) -> str:
    """Serialize a `config`/`guard` value to the opaque string stored in-graph.

    §11 rule 8: `Step.config` and `TRANSITION.guard` are flat serialized strings
    stored verbatim and never queried inside. `None`/missing → `""`; an existing
    string passes through unchanged (already-serialized); anything else is
    compact JSON (stable key order) so re-publishing the same spec is a no-op.
    """
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, separators=(",", ":"), sort_keys=True)


def _summary_text(summary: dict[str, Any] | None) -> str | None:
    """What was shown to the visitor, as the text stored on the cart (`None`: nothing).

    **The only place that writes a summary as text.** `repository.place_order` compares
    texts, so a second way of writing it would refuse every order. The default escaping
    stays: an address holding half an emoji cannot be sent to the graph raw.
    """
    return None if summary is None else json.dumps(summary, sort_keys=True)


def _load_json_dict(raw: Any) -> dict[str, Any]:
    """Deserialize an opaque stored `ctx` into a dict; `{}` for anything unusable.

    A run's `ctx` is a flat serialized string (rule 8). Never raise here — a run
    whose ctx got corrupted must still be advanceable rather than permanently 500.
    """
    parsed = _normalize_opaque(raw) if raw else None
    return parsed if isinstance(parsed, dict) else {}


def _str_values(value: Any) -> list[str]:
    """A defensive list-of-strings view over author-supplied config data."""
    if not isinstance(value, list):
        return []
    return [v for v in value if isinstance(v, str)]


def _normalize_opaque(value: Any) -> Any:
    """The inverse of `_serialize_opaque`, for validating a spec before it is written.

    `_validate_def_spec` sees `config`/`guard` **heterogeneously typed** (M-7), because
    serialization to opaque strings happens *after* it, in `publish_workflow_def`: the
    REST front door types both as `str` (`schemas.py`), while service-layer and MCP
    callers hand over dicts. Validating without normalizing would either blow up on a
    string (`AttributeError` → a 500 on `POST /workflow-defs`) or — worse — skip every
    string-shaped value, letting **every REST-published def escape the invariants**
    silently. So: a `str` is parsed as JSON when it can be, and returned unchanged when
    it cannot (an opaque `"raw-string"` config stays exactly that); anything else is
    already parsed and passes through.
    """
    if isinstance(value, str):
        try:
            return json.loads(value)
        except (ValueError, TypeError):
            return value
    return value


def _wait_due_at(
    step_type: str, config_raw: Any, parked_at: int | None
) -> int | None:
    """K-028 — the sweep's pure due-ness computation (plan §3.2/§5 step 2).

    Returns the step's due epoch-ms, or `None` when there is nothing to be due
    about: `step_type` is not in `WAITING_STEP_TYPES`, the config declares
    neither `waitForSeconds` nor `waitUntil` (today's forever-park def — the
    additive-only case), or `parked_at` is `None` (defensive: should never
    happen for a genuinely parked run per §2's finding that a suspend always
    writes a fresh `LAST_STEP_RUN`, but a cheap pure function should never
    trust a graph read blindly). No repo access, no clock call — the caller
    (`Services.sweep_due_workflow_runs`) supplies both `parked_at`
    (`StepRun.startedAt`) and compares the result against its own injected
    `now`, which is what makes this helper trivially unit-testable.

    `waitUntil` (absolute epoch-ms) is checked first and, when present, wins
    outright — `parked_at` plays no role in the absolute form. `waitForSeconds`
    (relative) needs `parked_at` to anchor `dueAt = parked_at + waitForSeconds *
    1000`. Publish-time validation (`_validate_def_spec`) already rejects a step
    declaring both keys, so in practice at most one of these branches is ever
    live for a validly-published def; this function stays defensive about that
    regardless, the same posture `_validate_def_spec`'s own K-027 check takes
    toward a hand-crafted graph write.
    """
    if step_type not in WAITING_STEP_TYPES:
        return None
    cfg = _normalize_opaque(config_raw)
    if not isinstance(cfg, dict):
        return None
    wait_until = cfg.get("waitUntil")
    if isinstance(wait_until, (int, float)) and not isinstance(wait_until, bool):
        return int(wait_until)
    wait_for_seconds = cfg.get("waitForSeconds")
    if (
        isinstance(wait_for_seconds, (int, float))
        and not isinstance(wait_for_seconds, bool)
        and parked_at is not None
    ):
        return int(parked_at) + int(wait_for_seconds * 1000)
    return None


# ── §11 def/snapshot structure canonicalization + diff (K-031) ──────────────────
# Ordering and comparison live HERE, not in `repository.py`: the repository stays
# a 1:1 mirror of QUERIES.md, and §11.2's steps/transitions are unordered at the
# source by design (F6 — "the app reconstructs order"). Deterministic ordering is
# also what makes the structure endpoints diffable by hand (`curl … | jq`).


def _canonical_structure(
    raw: dict[str, Any], *, source: str, key: str, version: str
) -> dict[str, Any]:
    """Canonical, camelCase view of a repository structure read.

    Steps sorted by `key`; transitions by `(from, order, to, on)`; `startKeys`
    lexicographically, with `startKey` = `startKeys[0]` **after** sorting — the
    meta query has no `ORDER BY`, so an unsorted list would make `startKey`
    nondeterministic between two calls and could report a false divergence on
    list order alone (the exact failure the server-side diff exists to prevent).

    `stepCount`/`transitionCount` count what is **stored**. The identically-named
    fields on the publish/materialize receipt count what was **submitted**
    (`_PUBLISH_CYPHER`'s `count(st)`/`count(rel)` sit immediately after the
    `UNWIND`s). A divergence between the two is a **signal, not a bug** — see
    K-034.

    `config`/`guard` pass through verbatim (rule 8).
    """
    steps = sorted(
        (
            {"key": s["key"], "type": s["type"], "config": s["config"]}
            for s in raw["steps"]
        ),
        key=lambda s: s["key"],
    )
    transitions = sorted(
        (
            {
                "from": t["from"], "to": t["to"], "on": t["on"],
                "order": t["order"], "guard": t["guard"],
            }
            for t in raw["transitions"]
        ),
        key=lambda t: (t["from"], t["order"], t["to"], t["on"]),
    )
    start_keys = sorted(raw.get("start_keys") or [])
    out: dict[str, Any] = {
        "source": source, "key": key, "version": version,
        "name": raw["name"], "kind": raw["kind"],
        "startKey": start_keys[0] if start_keys else None,
    }
    # Omitted entirely for the ordinary single-`START` case; the routes declare
    # `response_model_exclude_unset=True` so "absent" survives serialization.
    if len(start_keys) > 1:
        out["startKeys"] = start_keys
    out["stepCount"] = len(steps)
    out["transitionCount"] = len(transitions)
    out["steps"] = steps
    out["transitions"] = transitions
    return out


def _diff_preview(value: Any) -> str | None:
    """A bounded preview of a difference value (never the payload)."""
    if value is None:
        return None
    text = ",".join(value) if isinstance(value, list) else str(value)
    if len(text) > MAX_DIFF_PREVIEW:
        return text[:MAX_DIFF_PREVIEW] + "…"
    return text


def _transition_path(tr: dict[str, Any]) -> str:
    return f"transitions[{tr['from']}->{tr['to']}@{tr['on']}#{tr['order']}]"


def _diff_structures(
    def_s: dict[str, Any], snap_s: dict[str, Any]
) -> list[dict[str, Any]]:
    """Enumerate the differences between two canonical structures.

    Pure function. Identity rules come from `_PUBLISH_CYPHER`'s `MERGE` keys, not
    from intuition: a **step**'s identity is its `key`; a **transition**'s is the
    4-tuple `(from, to, on, order)` and its only comparable payload is `guard`.
    (A client keying on `(from, to)` would mis-report an added parallel edge as a
    modified one — which is why this comparator is server-side.)

    `config`/`guard` are compared by **exact string equality**, never normalized
    JSON (rule 8 — the bytes in the graph are the contract).

    Path grammar: `meta.<field>` · `steps[<key>]` (presence) ·
    `steps[<key>].<type|config>` · `transitions[<from>-><to>@<on>#<order>]`
    (presence) · `transitions[…].guard`. Presence uses `"present"`/`"absent"`.
    """
    diffs: list[dict[str, Any]] = []

    for field in ("name", "kind", "startKey", "startKeys"):
        left, right = def_s.get(field), snap_s.get(field)
        if left != right:
            diffs.append({
                "path": f"meta.{field}",
                "def": _diff_preview(left),
                "snapshot": _diff_preview(right),
            })

    def_steps = {s["key"]: s for s in def_s["steps"]}
    snap_steps = {s["key"]: s for s in snap_s["steps"]}
    for step_key in sorted(set(def_steps) | set(snap_steps)):
        left, right = def_steps.get(step_key), snap_steps.get(step_key)
        if left is None or right is None:
            diffs.append({
                "path": f"steps[{step_key}]",
                "def": "present" if left is not None else "absent",
                "snapshot": "present" if right is not None else "absent",
            })
            continue
        for field in ("type", "config"):
            if left[field] != right[field]:
                diffs.append({
                    "path": f"steps[{step_key}].{field}",
                    "def": _diff_preview(left[field]),
                    "snapshot": _diff_preview(right[field]),
                })

    def _identity(tr: dict[str, Any]) -> tuple[str, str, str, int]:
        return (tr["from"], tr["to"], tr["on"], tr["order"])

    def_trs = {_identity(t): t for t in def_s["transitions"]}
    snap_trs = {_identity(t): t for t in snap_s["transitions"]}
    for ident in sorted(
        set(def_trs) | set(snap_trs), key=lambda i: (i[0], i[3], i[1], i[2])
    ):
        left, right = def_trs.get(ident), snap_trs.get(ident)
        if left is None or right is None:
            diffs.append({
                "path": _transition_path(left or right),
                "def": "present" if left is not None else "absent",
                "snapshot": "present" if right is not None else "absent",
            })
            continue
        if left["guard"] != right["guard"]:
            diffs.append({
                "path": f"{_transition_path(left)}.guard",
                "def": _diff_preview(left["guard"]),
                "snapshot": _diff_preview(right["guard"]),
            })

    return diffs


def _structural_diffs(diffs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Filter `_diff_structures`' output to topology-changing entries only (K-034).

    `meta.startKey`/`meta.startKeys` and a bare `steps[<key>]`/`transitions[...]`
    presence row are structural — exactly what `_PUBLISH_CYPHER`'s `MERGE`
    patterns can mint as *parallel* structure on a differing re-publish. `meta.name`/
    `meta.kind` and any `.type`/`.config`/`.guard`-suffixed row are property-only —
    `ON CREATE SET` already makes those safely create-only; re-publish stays a
    silent no-op on them (K-031-pinned, unchanged by this filter).
    """
    return [
        d for d in diffs
        if d["path"] in ("meta.startKey", "meta.startKeys")
        or (d["path"].startswith("steps[") and not d["path"].endswith((".type", ".config")))
        or (d["path"].startswith("transitions[") and not d["path"].endswith(".guard"))
    ]


def _check_no_structural_conflict(
    *, existing_raw: dict[str, Any] | None, candidate_raw: dict[str, Any],
    key: str, version: str, resource: str,
) -> None:
    """Raise `WorkflowDefConflictError` if `candidate_raw`'s topology differs from
    what's already stored at `(key, version)`. No-op when nothing is stored yet
    (`existing_raw is None`) — a first-time publish/materialize is unaffected.
    `resource` is "workflow def" or "workspace snapshot", for the message only.
    """
    if existing_raw is None:
        return
    existing = _canonical_structure(existing_raw, source="existing", key=key, version=version)
    candidate = _canonical_structure(candidate_raw, source="candidate", key=key, version=version)
    diffs = _structural_diffs(_diff_structures(existing, candidate))
    if diffs:
        paths = ", ".join(d["path"] for d in diffs)
        raise WorkflowDefConflictError(
            f"{resource} {key!r} version {version!r} is already published with a "
            f"different topology ({len(diffs)} difference(s): {paths}) — a published "
            f"version's structure is immutable; publish a new version instead of "
            f"editing this one, or inspect the mismatch with "
            f"GET /workflow-defs/{key}/versions/{version}"
        )


# ── K-042 L2-4 (FR-9) — publish-time model-resolvability check ──────────────────
# `_declared_model_refs` collects every model/role a def *names*; `_check_models_
# resolvable` resolves each through the gateway. Split so the "what did this def
# declare" question is independently testable/readable from "is it resolvable".


def _declared_model_refs(
    *, steps: list[dict[str, Any]], transitions: list[dict[str, Any]],
) -> list[tuple[str, str, str]]:
    """Every `(kind, locator, ref)` a spec declares — a step's `config.model` (kind
    `'step'`, matching the gateway's per-kind vocabulary — this is the executor's
    `type:'agent'` node resolution point, not the `agent`/chat-participant kind) and
    an `{"kind":"llm"}` guard's `model` (kind `'guard'`). Uses `_normalize_opaque`
    so a REST-published def (`config`/`guard` arrive as JSON strings) is covered
    the same as a service/MCP caller passing dicts directly (M-7) — the exact gap a
    prior defect existed to close. A step with no `config.model`, or a guard that
    is not `{"kind":"llm"}` or names no model, declares nothing and is skipped —
    silently, not an error.
    """
    declared: list[tuple[str, str, str]] = []
    for step in steps:
        cfg = _normalize_opaque(step.get("config"))
        if not isinstance(cfg, dict):
            continue
        ref = cfg.get("model")
        if isinstance(ref, str) and ref:
            declared.append(("step", f"step {step['key']!r}", ref))
    for tr in transitions:
        guard = _normalize_opaque(tr.get("guard"))
        if not isinstance(guard, dict) or guard.get("kind") != "llm":
            continue
        ref = guard.get("model")
        if isinstance(ref, str) and ref:
            locator = (
                f"transition {tr['from']!r}->{tr['to']!r} on {tr.get('on')!r}"
            )
            declared.append(("guard", locator, ref))
    return declared


def _check_models_resolvable(
    models: Any, *, steps: list[dict[str, Any]], transitions: list[dict[str, Any]],
    key: str, version: str,
) -> None:
    """FR-9: reject a publish naming an unresolvable model/role — a typo'd
    *provider/role* is caught here, at publish time; a typo'd *model id* is only
    caught at call time (§4.4's deliberate asymmetry). Called from
    `publish_workflow_def` **immediately before `self._repo.publish_def(...)`,
    after `_check_no_structural_conflict`** (§2.7 — M-4): a republish that both
    changes topology and names an unresolvable model must return K-034's 409, not
    this check's 400 — the 409 is the diagnostically important one (publish a new
    version, don't fix a typo). Nothing is written by either check, so running this
    one last costs nothing.

    Resolves each declared ref with `models.resolve(kind, requested=ref)` — no
    `ws=`/`overrides=`. This is a hard boundary (`-graph.md` §6.3): a def is
    published into the global `reference` graph, and a workspace override is
    per-workspace state that has no business gating a global publish.

    `models` may be `None` — a `Services` built without a gateway (e.g. a
    config-validation-only tool, or an app builder that never wires one). The
    pass is then **skipped**, which is intentional, but if the def declares any
    model/role, a WARNING is logged naming the def and the unchecked identifiers
    (m-7) — so "validation didn't run" is never silently invisible to whoever
    reads the logs. The skip must never itself block a publish.
    """
    declared = _declared_model_refs(steps=steps, transitions=transitions)
    if not declared:
        return

    if models is None:
        idents = ", ".join(f"{locator}: {ref!r}" for _, locator, ref in declared)
        _log.warning(
            "publish_workflow_def %r v%r: no ModelGateway wired — skipping the "
            "FR-9 model-resolvability check for %s",
            key, version, idents,
        )
        return

    for kind, locator, ref in declared:
        try:
            models.resolve(kind, requested=ref)
        except (ModelResolutionError, ModelConfigError) as exc:
            raise WorkflowDefSpecError(
                f"{locator} names an unresolvable model {ref!r}: {exc}"
            ) from exc


# ── FR-10 workspace readiness (web-api-coverage plan §3.1c / U2) ────────────────
# `check_demo_readiness` is the HTTP form of `scripts/verify_workflows.sh`: same
# expected pairs, same `diff_def_snapshot` + structure-read composition, same
# "cold graph key / absent def" tolerance, same problem-string wording — so the
# script and the endpoint can never disagree about the defs. Only the endpoint knows
# whether its server runs the workflow engine (`state`).

# The defs both checks cover: the one an `@mention` starts, which `start_server.sh`
# seeds, and the example `scripts/load_sample_data.sh` adds. `verify_workflows.sh`
# imports this pair and `is_sample_def` rather than declaring its own, so the two
# checks cannot drift apart silently.
DEMO_EXPECTED_DEFS: tuple[tuple[str, str], ...] = (
    (config.TRIGGER_DEF_KEY, config.TRIGGER_DEF_VERSION),
    (proof_defs.ACCESS_REQUEST_DEF["key"], proof_defs.ACCESS_REQUEST_DEF["version"]),
)


def is_sample_def(key: str, version: str) -> bool:
    """Whether this def is sample data: a workspace with no copy of it is still ready.

    Not when it is the def an `@mention` starts (`FALKORCHAT_TRIGGER_DEF_KEY`).
    """
    example = proof_defs.ACCESS_REQUEST_DEF
    return (key, version) == (example["key"], example["version"]) and (
        key, version) != (config.TRIGGER_DEF_KEY, config.TRIGGER_DEF_VERSION)


_ABSENT_DIFF: dict[str, Any] = {
    "defPresent": False, "snapshotPresent": False, "inSync": False,
    "differences": [], "differenceCount": 0,
}


def _read_or_absent(fn: Callable[[], Any], absent: Any = None) -> Any:
    """Read-only probe: a cold graph key or an absent def is 'nothing there'.

    Mirrors `scripts/verify_workflows.sh`'s own `read()` helper byte-for-byte —
    a `WorkflowDefNotFoundError` (both sides absent) or a FalkorDB "empty key"
    `ResponseError` (the `reference`/`ws:{id}` graph key was never created) both
    mean "nothing there yet", not a fault worth a 500.
    """
    try:
        return fn()
    except WorkflowDefNotFoundError:
        return absent
    except ResponseError as exc:
        if "empty key" in str(exc):
            return absent
        raise


@dataclass(frozen=True)
class Opener:
    """The message with which the shop opens a conversation, in one language. Its parts are
    always written together (`docs/plans/cyber-storefront.md` §3.5, §3.6 e): the visible
    `text`, its two parts, and what it asks to confirm, whose `messageId` must be the
    opener's own (`language_state` gives it). `summary` is `None` when there is nothing to
    order; an older summary is then cleared.
    """

    text: str
    shop_facts: str
    agent_text: str
    summary: dict[str, Any] | None

    def __post_init__(self) -> None:
        for part in ("text", "shop_facts", "agent_text"):
            if not isinstance(getattr(self, part), str):
                raise ValueError(f"an opener needs its {part} (a string, may be empty)")


class Services:
    def __init__(
        self,
        repo: Repository,
        *,
        clock: Callable[[], int] = _default_clock,
        id_gen: Callable[[], str] = _default_id,
        executor: Any = None,
        models: Any = None,
    ) -> None:
        self._repo = repo
        self._clock = clock
        self._id = id_gen
        self._ts_lock = threading.Lock()
        self._last_ts = 0
        # The workflow-run engine (M3 §12). Injected — and, because the executor
        # holds a back-reference to these services (post/retrieve seams), it can be
        # bound late via `set_executor` when the app wires both (avoids a
        # construction cycle). Off by default so the M1/M2 surface is untouched.
        self._executor = executor
        # The `ModelGateway` (K-042 L2-4, FR-9) — used only by
        # `publish_workflow_def`'s model-resolvability pass. Injected, and may be
        # late-bound via `set_models` for the same reason `executor` is:
        # `app._build_default_app` builds `Services(repo)` before the gateway
        # exists (the gateway is only constructed when `config.ENABLE_AGENT` is
        # on), so unconditionally requiring it at `Services.__init__` would force
        # every disabled-agent deployment to read the two config files it is
        # documented never to touch (plan §4.1). `None` here (the default, and
        # every existing `Services(...)` construction site) means the FR-9 pass is
        # skipped — see `_check_models_resolvable`.
        self._models = models

    def set_executor(self, executor: Any) -> None:
        """Late-bind the workflow executor (Phase-4 app wiring — see `__init__`)."""
        self._executor = executor

    def set_models(self, models: Any) -> None:
        """Late-bind the `ModelGateway` (K-042 L2-4 — see `__init__`)."""
        self._models = models

    def _next_ts(self) -> int:
        """Monotonic per-process ms clock — makes same-ms message ties impossible
        (K-007 item 4a). Used only for message `createdAt`; channel/thread stamps
        keep the plain clock (ties there are harmless). Lock-guarded because
        FastAPI runs sync endpoints on a threadpool."""
        with self._ts_lock:
            ts = max(self._clock(), self._last_ts + 1)
            self._last_ts = ts
            return ts

    # ── health ──────────────────────────────────────────────────────────────────

    def ping(self, ctx: CallContext) -> bool:
        """True when the workspace graph answers a trivial read."""
        return self._repo.ping(ctx.ws)

    # ── members ─────────────────────────────────────────────────────────────────

    def ensure_actor(self, ctx: CallContext) -> None:
        """Project the context actor into the workspace as a `User` (idempotent).

        Called at app startup so the configured actor exists before the first
        write — the §4 write paths refuse an unknown author. The configured
        actor is projected as a `User`; Agent actors (seeded via
        `repo.ensure_agent`) post with role `assistant` — real per-client agent
        auth is still to come.
        """
        self._repo.ensure_user(ctx.ws, user_id=ctx.actor)

    def list_thread_participants(
        self, ctx: CallContext, *, thread_id: str
    ) -> list[dict[str, Any]]:
        """A thread's participants = its parent channel's roster (RO). QUERIES.md
        §2 "List thread participants" (K-036 — web-api-coverage FR-8).

        Validates the thread exists first, raising `ThreadNotFoundError`
        exactly like `_validate_and_derive_role` does before a §4 write —
        reused here rather than inventing a second idiom. Normalizes the
        repository's raw `type` (`labels(u)`, a list) down to a single `kind`
        string (`type[0]`) — the same `User`/`Agent` derivation
        `resolve_member_kinds` already does in Cypher for its own case
        (QUERIES.md §2), done here in Python because this read's repository
        method stays a literal mirror of its query's column names.
        """
        if not self._repo.thread_exists(ctx.ws, thread_id=thread_id):
            raise ThreadNotFoundError(thread_id)
        rows = self._repo.list_thread_participants(ctx.ws, thread_id=thread_id)
        return [
            {
                "memberId": row["memberId"],
                "displayName": row["displayName"],
                "kind": row["type"][0] if row["type"] else None,
            }
            for row in rows
        ]

    # ── channels ────────────────────────────────────────────────────────────────

    def create_channel(self, ctx: CallContext, *, name: str) -> dict[str, Any]:
        _check_length("channel name", name, min_len=1, max_len=MAX_NAME_LEN)
        channel_id = self._id()
        now = self._clock()
        self._repo.create_channel(
            ctx.ws, channel_id=channel_id, name=name, created_at=now
        )
        return {"channelId": channel_id, "name": name, "createdAt": now}

    def list_channels(self, ctx: CallContext, *, limit: int = 50) -> list[dict[str, Any]]:
        return self._repo.list_channels(ctx.ws, limit=limit)

    # ── threads ─────────────────────────────────────────────────────────────────

    def create_thread(
        self, ctx: CallContext, *, channel_id: str, title: str
    ) -> dict[str, Any]:
        _check_length("thread title", title, min_len=1, max_len=MAX_NAME_LEN)
        if not self._repo.channel_exists(ctx.ws, channel_id=channel_id):
            raise ChannelNotFoundError(channel_id)
        thread_id = self._id()
        now = self._clock()
        self._repo.create_thread(
            ctx.ws, channel_id=channel_id, thread_id=thread_id,
            title=title, created_at=now,
        )
        return {
            "threadId": thread_id, "channelId": channel_id,
            "title": title, "createdAt": now,
        }

    def list_threads(
        self, ctx: CallContext, *, channel_id: str, limit: int = 50
    ) -> list[dict[str, Any]]:
        return self._repo.list_threads(ctx.ws, channel_id=channel_id, limit=limit)

    # ── messages ────────────────────────────────────────────────────────────────

    def _validate_and_derive_role(
        self, ctx: CallContext, *, thread_id: str, mentions: list[str] | None,
    ) -> tuple[list[str], str]:
        """Shared §4 pre-write validation: thread exists, actor + mentions known.

        Returns `(wanted_mentions, role)` — `role` derived from the actor's node
        label (`User → user`, `Agent → assistant`; agents author first-class).
        Raises the same errors as the write paths would silently no-op on.
        """
        if not self._repo.thread_exists(ctx.ws, thread_id=thread_id):
            raise ThreadNotFoundError(thread_id)

        wanted = _dedup(list(mentions or []))
        # One member-kind lookup covers the author and every mention. The author
        # check is load-bearing: an unknown author makes the v2 write refuse
        # (authorFound=false) — validate before writing.
        kinds = self._repo.resolve_member_kinds(ctx.ws, ids=[ctx.actor, *wanted])
        actor_kind = kinds.get(ctx.actor)
        if actor_kind is None:
            raise UnknownActorError(ctx.actor)
        role = "user" if actor_kind == "User" else "assistant"
        unknown = [m for m in wanted if kinds.get(m) is None]
        if unknown:
            raise UnknownMemberError(unknown)
        return wanted, role

    def _dispatch_write(
        self, ctx: CallContext, *, thread_id: str, msg_id: str,
        first_write: Callable[..., Any], subsequent_write: Callable[..., Any],
        write_kwargs: dict[str, Any],
    ) -> None:
        """Run the §4 v2 first/subsequent dispatch loop (QUERIES.md §4 contract).

        Shared by `post_message` and `post_agent_answer` — the only difference is
        which write-path pair is passed in (plain §4 vs the §10 EMITTED-carrying
        variants) and the extra `write_kwargs` (e.g. `seeds`). Dispatch:
        `dupMsg` = idempotent retry success; `hadHead` = lost the first-post race
        → re-dispatch as subsequent; subsequent with no TAIL → `None` → re-dispatch
        as first; otherwise `quotedFound=false` → `UnknownQuotedMessageError`
        (checked after `hadHead`, so a lost race re-decides the quote; the §10.1
        rows have no `quotedFound`, whose default `True` never raises). The loop bound is a tripwire — ping-pong is impossible by
        contract (a headed thread always has a TAIL).
        """
        use_first = not self._repo.thread_has_head(ctx.ws, thread_id=thread_id)
        for _attempt in range(4):
            write = first_write if use_first else subsequent_write
            st = write(ctx.ws, thread_id=thread_id, msg_id=msg_id, **write_kwargs)
            if st is None:
                if use_first:                    # thread anchor vanished (TOCTOU)
                    raise ThreadNotFoundError(thread_id)
                use_first = True                 # no TAIL yet — retry as first-post
                continue
            if st.written or st.dup_msg:         # dup_msg = idempotent success (OQ2)
                return
            if not st.author_found:              # belt-and-suspenders vs the pre-check
                raise UnknownActorError(ctx.actor)
            if st.had_head:                      # lost the first-post race
                use_first = False                # (subsequent then decides the quote)
                continue
            if not st.quoted_found:              # quote missing / other thread / headless
                raise UnknownQuotedMessageError(write_kwargs.get("quoted_id"), thread_id)
            raise RuntimeError(f"unexpected write status {st!r} (thread={thread_id!r})")
        raise RuntimeError(
            "message write dispatch did not converge "
            f"(thread={thread_id!r}, msg={msg_id!r})"
        )

    def post_message(
        self, ctx: CallContext, *, thread_id: str, text: str,
        mentions: list[str] | None = None, quoted_id: str | None = None,
    ) -> dict[str, Any]:
        """Post a message into an existing thread.

        Rejects, before any read or write, `text` longer than `MAX_TEXT_LEN`
        (`MessageTooLongError`, K-099), `text` that is empty or whitespace-only
        and more than `MAX_MENTIONS` mentions counted as sent, before dedup
        (both `InputBoundError`, K-101). Every front door is bound alike. REST's
        `PostMessageIn` 422s an over-long text, `""` and 51 mentions first, but
        its `min_length=1` admits `"   "`, which this check turns into a 400
        (a stakeholder decision: stricter than REST's own model). Validates the
        actor and mentions, derives `role` from the actor's node label
        (`User → user`, `Agent → assistant` — agents can author), then
        dispatches on the §4 v2 status row via `_dispatch_write`. An optional
        `quoted_id` (K-094) is resolved and written as `REPLY_TO` inside that same
        write, same thread only; one that does not resolve raises
        `UnknownQuotedMessageError` and nothing is posted. The result carries
        `quotedId` (None without a quote).

        Agent/LLM-generated replies do not come through here: the responder and
        the workflow `post_message` tool write via `post_agent_answer`, which
        this cap does not touch.
        """
        if len(text) > MAX_TEXT_LEN:
            raise MessageTooLongError(
                f"message text is {len(text)} characters, "
                f"exceeding the {MAX_TEXT_LEN} limit; "
                f"split it into several messages"
            )
        if not text.strip():
            raise InputBoundError(
                "message text", len(text), 1,
                "message text must not be empty or whitespace-only",
            )
        if mentions is not None and len(mentions) > MAX_MENTIONS:
            raise InputBoundError(
                "mentions", len(mentions), MAX_MENTIONS,
                f"mentions has {len(mentions)} items, exceeding the {MAX_MENTIONS} limit",
            )
        wanted, role = self._validate_and_derive_role(
            ctx, thread_id=thread_id, mentions=mentions
        )
        msg_id, now = self._id(), self._next_ts()
        self._dispatch_write(
            ctx, thread_id=thread_id, msg_id=msg_id,
            first_write=self._repo.post_first_message,
            subsequent_write=self._repo.post_subsequent_message,
            write_kwargs={
                "author_id": ctx.actor, "text": text, "role": role,
                "created_at": now, "mentions": wanted, "quoted_id": quoted_id,
            },
        )
        return {
            "msgId": msg_id, "threadId": thread_id, "authorId": ctx.actor,
            "text": text, "role": role, "createdAt": now, "mentions": wanted,
            "quotedId": quoted_id,
        }

    def post_agent_answer(
        self, ctx: CallContext, *, thread_id: str, text: str,
        mentions: list[str] | None = None,
        seeds: list[tuple[str, float]] | None = None,
        shop_facts: str | None = None, agent_text: str | None = None,
        agent_cart: str | None = None,
    ) -> dict[str, Any]:
        """Post an agent-authored answer with §10 `EMITTED` provenance (K-013).

        `ctx.actor` is the answering Agent — the responder swaps the actor to the
        agent id so `role` derives to `assistant` here exactly like `post_message`
        (never trusted from the caller). Same §4 dispatch (`_dispatch_write`) over
        the §10.1 EMITTED-carrying write paths; `seeds` (`[(seedId, score)]` in
        rank order — `seedId` is a `Message.msgId` or a `Chunk.chunkId`, K-050 M5
        Stage 5) ride inside the single GRAPH.QUERY (atomicity). `seeds=[]` is a
        verified no-op — the message still commits.

        `shop_facts` and `agent_text` are the two parts in which the storefront's reply goes
        back to the model later (`docs/plans/cyber-storefront.md` §3.6 e); `text` stays the
        whole visible reply. Both or neither, else `ValueError`: facts without own words
        have `agent_text=""`. `agent_cart` is the cart without the clicks of that turn, a JSON
        string that only the turn policy reads (§3.6 a). All are stored, and returned by
        `read_thread` alone.
        """
        if (shop_facts is None) != (agent_text is None):
            raise ValueError("shop_facts and agent_text belong together: give both or neither")
        wanted, role = self._validate_and_derive_role(
            ctx, thread_id=thread_id, mentions=mentions
        )
        ordered_seeds = list(seeds or [])
        msg_id, now = self._id(), self._next_ts()
        self._dispatch_write(
            ctx, thread_id=thread_id, msg_id=msg_id,
            first_write=self._repo.post_agent_answer_first,
            subsequent_write=self._repo.post_agent_answer,
            write_kwargs={
                "author_id": ctx.actor, "text": text, "role": role,
                "created_at": now, "mentions": wanted, "seeds": ordered_seeds,
                "shop_facts": shop_facts, "agent_text": agent_text,
                "agent_cart": agent_cart,
            },
        )
        return {
            "msgId": msg_id, "threadId": thread_id, "authorId": ctx.actor,
            "text": text, "role": role, "createdAt": now, "mentions": wanted,
            "seeds": ordered_seeds,
        }

    def read_messages(
        self, ctx: CallContext, *, thread_id: str | None = None,
        since: int | None = None, limit: int = 50, advance: bool = True,
    ) -> list[dict[str, Any]]:
        """Read messages since a cursor/timestamp.

        Modes:
          * explicit ``since`` → pure read with plain ``>`` timestamp semantics;
            the cursor is never touched. May re-deliver or skip messages within
            that exact millisecond (OQ3 contract) — agents that need lossless
            catch-up use cursor mode.
          * no ``since`` + ``thread_id`` → read from the member's per-thread
            composite cursor ``(lastReadAt, lastReadMsgId)`` (or the epoch base
            ``(0, '')``), then, when ``advance`` is set, move the cursor forward
            to the newest ``(createdAt, msgId)`` pair actually delivered (a
            write). Never the server clock — that would permanently skip rows a
            ``limit`` truncated. An empty page advances nothing. Cursor-driven
            reads never skip or re-deliver, even across millisecond ties.
          * no ``since`` + no ``thread_id`` → room-wide read from epoch 0. There
            is no room-wide cursor in M1, so nothing is advanced.
        """
        explicit_since = since is not None

        if thread_id is not None:
            cursor_id = f"{ctx.actor}:{thread_id}"
            if explicit_since:
                return self._repo.read_thread_since(
                    ctx.ws, thread_id=thread_id, me_id=ctx.actor,
                    since=since, since_msg_id=None, limit=limit,  # plain `>`
                )
            pair = self._repo.get_cursor(ctx.ws, cursor_id=cursor_id)
            eff_since, eff_msg = pair if pair is not None else (0, None)
            rows = self._repo.read_thread_since(
                ctx.ws, thread_id=thread_id, me_id=ctx.actor,
                since=eff_since or 0, since_msg_id=eff_msg or "", limit=limit,
            )
            if advance and rows:
                last = rows[-1]  # rows are ORDER BY (createdAt, msgId) — the max pair
                self._repo.advance_cursor(
                    ctx.ws, me_id=ctx.actor, thread_id=thread_id,
                    cursor_id=cursor_id,
                    now=last["createdAt"], now_msg_id=last["msgId"],
                )
            return rows

        # room-wide: no cursor, defaults to epoch 0, never advances (plain `>`)
        eff_since = since if explicit_since else 0
        return self._repo.read_ws_since(
            ctx.ws, me_id=ctx.actor, since=eff_since, since_msg_id=None, limit=limit
        )

    def search_messages(
        self, ctx: CallContext, *, query: str, limit: int = 50
    ) -> list[dict[str, Any]]:
        """Workspace-wide full-text keyword search. QUERIES.md §5.

        RediSearch parses the query string; its syntax errors (unbalanced
        quotes, stray operators) are a caller problem, not a server fault.
        """
        try:
            return self._repo.search_messages(ctx.ws, query=query, limit=limit)
        except ResponseError as exc:
            raise InvalidSearchQueryError(str(exc)) from exc

    def hybrid_search(
        self, ctx: CallContext, *, q_vec: list[float], k: int = 10,
        limit: int = 10, channel_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """GraphRAG hybrid retrieval (QUERIES.md §6): vector ANN + scope traversal,
        merged with `Chunk` ANN seeds (K-050 M5 Stage 5, FR-2).

        Passes the single service-layer `RAG_QUERY_TIMEOUT_MS` override on both RO
        queries (DESIGN §10). `repository.hybrid_search` (Message seeds, scope
        traversal) and `repository.search_chunks` (Chunk seeds, shipped Stage 2 —
        no scope traversal) are both queried
        with the same `q_vec`/`k`, then **merged app-side** by `score` ascending
        (cosine distance — lower is better) and truncated to `limit`. There is no
        combined-ANN Cypher shape for this (graph-dba's note is scoped to the
        `EMITTED` generalization only, `document-ingestion-graph.md` §3) — this is
        deliberately an application-layer merge, not a new repository query.
        `channel_id` scopes only the `Message` pool; `Chunk` seeds have no
        channel/thread scope to filter by (a chunk belongs to a `Document`, not a
        `Channel`), so a channel-scoped call still searches the full `Chunk` ANN
        index unscoped.

        Each merged item is tagged `seedKind: 'Message'|'Chunk'` (neither repo
        method returns this key) so a caller (`responder.maybe_respond`) can
        resolve the right id generically.

        **Tie-break (undocumented until Pass 5's review NIT):** `list.sort` is
        stable (a documented Python guarantee), and the `Message` pool is
        concatenated before the `Chunk` pool, so two rows with an exactly-equal
        `score` keep `Message` ahead of `Chunk` in the merged order. Relied on
        implicitly, not tested for — a caller that needs a different tie-break
        must sort the result itself.

        **Sequential, not concurrent (Pass 5 NIT).** The two RO queries run one
        after the other, matching this codebase's existing synchronous-call
        convention (no other RO-query pair here is fired concurrently either) —
        not a defect, but it roughly doubles worst-case retrieval latency versus
        firing both in parallel. Re-measure once real ingestion volume exists
        (mirrors the plan's own §6 RAM-posture "re-measure at scale" callout);
        not a concern at M5's current corpus sizes.
        """
        msg_hits = self._repo.hybrid_search(
            ctx.ws, q_vec=q_vec, k=k, limit=limit, channel_id=channel_id,
            timeout=RAG_QUERY_TIMEOUT_MS,
        )
        # `search_chunks` over-fetches by SEARCH_DOCUMENTS_OVERFETCH too (Stage
        # C-fix Blocker 2, plan §3.3 rationale applied here as well): its post-
        # `YIELD` `documentCurrent` filter can discard rows from this pool
        # exactly like it can for `search_documents`, so `k` alone would
        # under-fill `chunk_hits` whenever superseded chunks rank first in the
        # ANN pool. `msg_hits` above needs no such treatment — `repository.
        # hybrid_search`'s `Thread`/`Channel` scope matches are required, not
        # optional, but (a) the `Thread` match holds for any message carrying a
        # `threadId` (every write path stamps it; `backfill_thread_ids.sh` for
        # older data), and (b) a
        # channel-scoped match narrowing to fewer results is the caller's own
        # intended scope, not a staleness exclusion — so neither currently has
        # this under-fill shape.
        chunk_hits = self._repo.search_chunks(
            ctx.ws, q_vec=q_vec, k=k * SEARCH_DOCUMENTS_OVERFETCH, limit=limit,
            timeout=RAG_QUERY_TIMEOUT_MS,
        )
        # Message pool concatenated first — see the tie-break note above.
        merged = (
            [{**row, "seedKind": "Message"} for row in msg_hits]
            + [{**row, "seedKind": "Chunk"} for row in chunk_hits]
        )
        merged.sort(key=lambda row: row["score"])
        return merged[:limit]

    # ── reads (thin passthroughs) ───────────────────────────────────────────────

    def read_thread(self, ctx: CallContext, *, thread_id: str) -> list[dict[str, Any]]:
        return self._repo.read_thread(ctx.ws, thread_id=thread_id)

    def get_message(self, ctx: CallContext, *, msg_id: str) -> dict[str, Any] | None:
        return self._repo.get_message(ctx.ws, msg_id=msg_id)

    # ── §14 Documents & Chunks (K-050 M5 Stage 1) ─────────────────────────────────

    def ingest_document(
        self, ctx: CallContext, *, text: str, title: str | None = None,
        source_format: str = "text", source_label: str | None = None,
        produced_by: str | None = None,
    ) -> dict[str, Any]:
        """Split, chunk, and write a document (FR-1/FR-4/FR-13, plan §3.2/§3.5).

        Rejects empty/whitespace-only text (`EmptyDocumentError`) and text over
        `MAX_DOCUMENT_CHARS` (`DocumentTooLargeError`) before any split/write
        happens, and then (`InputBoundError`, K-101) a `title` over
        `MAX_NAME_LEN`, a `source_format` outside 1..`MAX_SOURCE_FORMAT_LEN`
        or a `source_label` over `MAX_NAME_LEN` — `IngestDocumentIn`'s bounds,
        enforced here too so every front door is bound the same way. `title`
        and `source_label` may be `None`; `source_format` may not. `title` falls back to
        `source_label` (a caller-supplied descriptive source name, e.g. a
        filename) when omitted, and to `""` when neither is given —
        `Document.title` has no other natural default. `Document.status`
        starts `'processing'`; nothing in this stage flips it to `'ready'`
        (that's a later stage's background pipeline, plan §3.6).

        **FR-2/AC-1 auto-tier update detection (document-ingestion2 Stage D,
        plan §3.4):** computes `text_normalized_hash =
        update_detection.content_hash(update_detection.normalize_text(text))`
        app-side (mirrors how `nameNormalized` is computed app-side by the
        caller, not inside `repository.py`) and writes the document via
        `repository.create_document_with_auto_supersede` — the atomic call
        that also resolves the exact-identity auto tier and, when a
        `currentVersion` document shares the same hash, auto-supersedes it
        in the same round trip (`decidedBy='system'`, no confirmation
        needed). The receipt is extended with `autoSuperseded`/
        `supersededDocumentId` so a caller sees immediately, in the same
        response, when their ingest just superseded something. The
        suggested tier (FR-2/AC-2) is **not** triggered here — it is a
        background job (`background._safe_detect_update`) the transport
        layer (`api.py`/`mcp.py`) schedules only when `autoSuperseded` is
        `False`, alongside the existing per-chunk embed/extract scheduling
        (plan §3.4's "not touched by this job" scope note — detection has no
        place on this synchronous write path).

        **`produced_by`** (optional — `agent-knowledge-base-strategy.md` §4.1):
        when given, attribution resolves ONLY against an existing `Agent` (never
        the `ctx.actor` `User`/`Agent` coalesce) and raises `AgentNotFoundError`
        — loudly, no silent fallback to `ctx.actor` — if no such `Agent` exists
        yet. Omitted, behavior is unchanged: `INGESTED_BY` resolves `ctx.actor`
        exactly as before.
        """
        if not text.strip():
            raise EmptyDocumentError("document text must not be empty or whitespace-only")
        if len(text) > MAX_DOCUMENT_CHARS:
            raise DocumentTooLargeError(
                f"document text is {len(text)} characters, "
                f"exceeding the {MAX_DOCUMENT_CHARS} limit"
            )
        if title is not None:
            _check_length("title", title, min_len=0, max_len=MAX_NAME_LEN)
        _check_length(
            "source_format", source_format, min_len=1, max_len=MAX_SOURCE_FORMAT_LEN,
        )
        if source_label is not None:
            _check_length("source_label", source_label, min_len=0, max_len=MAX_NAME_LEN)
        chunk_texts = chunking.split_into_chunks(text)
        document_id = self._id()
        now = self._clock()
        chunks = [
            {"chunkId": self._id(), "text": chunk_text, "seq": seq}
            for seq, chunk_text in enumerate(chunk_texts)
        ]
        text_normalized_hash = update_detection.content_hash(
            update_detection.normalize_text(text)
        )
        lsh_bands = update_detection.document_lsh_bands(text)
        result = self._repo.create_document_with_auto_supersede(
            ctx.ws, document_id=document_id, title=title or source_label or "",
            text=text, text_normalized_hash=text_normalized_hash,
            source_format=source_format, ingested_by=ctx.actor,
            created_at=now, chunks=chunks, match_id=self._id(),
            lsh_bands=lsh_bands, produced_by=produced_by,
        )
        if not result["ingestorFound"]:
            if produced_by is not None:
                raise AgentNotFoundError(produced_by)
            raise UnknownActorError(ctx.actor)
        return {
            "documentId": document_id, "chunkCount": len(chunks),
            "status": "processing",
            "autoSuperseded": result["autoSuperseded"],
            "supersededDocumentId": result["supersededDocumentId"],
        }

    def ingest_documents(
        self, ctx: CallContext, *, documents: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Bulk-ingest FR-11 (plan §3.6, K-050 M5 Stage 6a).

        Loops `ingest_document` per item and returns **one receipt per
        item**, in the same order as `documents` — no special "batch-aware"
        fusion logic is needed here, because fusion always checks the
        graph's *current* state (including sibling documents from the same
        batch, once their entities land), never a batch-local view; AC-8's
        cross-document fusion happens naturally once each item's independent
        background extraction runs (plan §3.6, exactly as designed).

        Each item in `documents` takes the same keyword shape as
        `ingest_document`'s own parameters: `text` (required), `title`,
        `source_format` (defaults `"text"`), `source_label`, `produced_by` —
        all optional except `text`. `produced_by` is per-item, not a
        batch-level default (`agent-knowledge-base-strategy.md` §4.1) — every
        other optional field here is already per-item, and a caller that wants
        one producer for every item in a batch just repeats the same string in
        each item's dict.

        **The `isinstance(doc.get("produced_by"), (str, type(None)))` check
        below is a deliberate, slightly-stricter addition versus `title`/
        `source_format`/`source_label`'s existing untyped `.get(...)` calls**
        — those rely purely on the wide `except` clause for defense in depth.
        This feature's entire point is "fail loudly on misattribution, never
        silently" (`AgentNotFoundError`); a wrong-typed `produced_by` (e.g. a
        list) reaching the repository call risks surfacing as some
        driver-level exception type outside the wide `except` tuple, aborting
        the whole batch rather than isolating one item's receipt — a worse
        failure mode here specifically than it would be for a cosmetic field
        like `source_label`. Cheap to add, so add it explicitly rather than
        leaning on the existing net.

        **Per-item error handling (implementer's call, plan §3.6 leaves this
        open):** one bad document does NOT abort the whole batch. Each item
        is ingested independently and a failure — `EmptyDocumentError`,
        `DocumentTooLargeError`, `UnknownActorError`, or any other
        `ServiceError` `ingest_document` raises — is caught and turned into
        that item's own receipt (`{"status": "error", "error": ...,
        "errorType": ...}`) rather than propagating and losing every
        already-processed sibling ahead of it in the list. Reasoning: a batch
        submitted via FR-11 is typically several independently-authored
        documents (e.g. a folder of files) with no reason to be all-or-
        nothing — a caller ingesting 20 documents should not lose 19 good
        ones because item 5 was empty. This mirrors the failure-isolation
        posture already used throughout this codebase for independent units
        of work (`background._safe_*`'s per-chunk/per-entity isolation), just
        applied synchronously here since batch ingestion (unlike embed/
        extract) has no background component of its own — the receipts are
        returned directly, not scheduled.

        **A malformed item (missing/non-string `text`, or a non-dict entry)
        is isolated the same way, not just a `ServiceError` (Pass 6 review
        BLOCKER fix).** The REST transport can't reach this — `IngestDocumentIn`
        guarantees `text: str` before `Services.ingest_documents` is ever
        called — but the MCP tool (`mcp.ingest_documents(items:
        list[dict[str, Any]])`) accepts raw dicts with zero schema
        validation, exactly the transport this whole method's error-isolation
        guarantee exists for. `doc["text"]` used to be evaluated *before* the
        `try` could catch anything, so a missing key raised a bare `KeyError`
        that aborted the entire batch — including losing the receipt (though
        not the write) of every already-ingested sibling ahead of it. Each
        item's shape is now validated explicitly before dispatch, and the
        `except` clause is widened to `(ServiceError, KeyError, TypeError,
        AttributeError)` as defense in depth for any other shape-access
        failure that isn't the explicit check's exact shape (e.g. a
        non-string `title`/`source_format`/`source_label`).

        The batch itself is capped at `MAX_BATCH_SIZE` (`BatchTooLargeError`)
        — enforced here, not only at the REST `IngestDocumentsIn` pydantic
        boundary, so the untyped MCP `items` argument is bound the same way,
        mirroring `MAX_DOCUMENT_CHARS`/`DocumentTooLargeError`'s exact
        posture above. This check runs before any item is processed, so a
        batch that is too large writes nothing at all (all-or-nothing at the
        batch-size boundary, independent of the item-level all-or-nothing
        posture above).
        """
        if len(documents) > MAX_BATCH_SIZE:
            raise BatchTooLargeError(
                f"batch contains {len(documents)} documents, "
                f"exceeding the {MAX_BATCH_SIZE} limit"
            )
        receipts: list[dict[str, Any]] = []
        for doc in documents:
            try:
                if (
                    not isinstance(doc, dict)
                    or not isinstance(doc.get("text"), str)
                    or not isinstance(doc.get("produced_by"), (str, type(None)))
                ):
                    receipt = {
                        "status": "error",
                        "error": "each batch item must be a dict with a string 'text' "
                                 "key and an optional string 'produced_by' key",
                        "errorType": "MalformedItemError",
                    }
                else:
                    receipt = self.ingest_document(
                        ctx, text=doc["text"], title=doc.get("title"),
                        source_format=doc.get("source_format", "text"),
                        source_label=doc.get("source_label"),
                        produced_by=doc.get("produced_by"),
                    )
            except (ServiceError, KeyError, TypeError, AttributeError) as exc:
                receipt = {
                    "status": "error", "error": str(exc),
                    "errorType": type(exc).__name__,
                }
            receipts.append(receipt)
        return receipts

    def get_document(self, ctx: CallContext, *, document_id: str) -> dict[str, Any] | None:
        return self._repo.get_document(ctx.ws, document_id=document_id)

    def list_document_chunks(
        self, ctx: CallContext, *, document_id: str
    ) -> list[dict[str, Any]]:
        """Thin passthrough (mirrors `get_document`) — the internal seam
        `api.py`/`mcp.py` use to fetch a just-ingested document's chunks for
        background embedding scheduling (K-050 M5 Stage 2). Not part of the
        public MCP/REST surface — see `Repository.list_document_chunks`.
        """
        return self._repo.list_document_chunks(ctx.ws, document_id=document_id)

    def search_documents(
        self, ctx: CallContext, *, query: str, limit: int = 20,
    ) -> list[dict[str, Any]]:
        """FR-3 standalone KB search: rank ingested `Chunk`s by similarity to
        `query` (plan §3.5/§3.7; K-050 M5 Stage 2's done-condition).

        Embeds `query` through the injected `ModelGateway` first — mirrors
        `GraphragRetrieveTool`/`AgentResponder`'s own text→`q_vec` step
        (`tools.py`/`responder.py`), since `repository.search_chunks` (like
        `hybrid_search`) takes a vector, not text.

        **Over-fetches `k` (document-ingestion2 Stage C, plan §3.3):**
        `repository.search_chunks` now excludes superseded-document chunks
        post-`YIELD`, so `k=limit` alone (this method's original posture, when
        "there is no downstream scope traversal to over-fetch for" still
        held) can under-fill below `limit`. `k = limit *
        SEARCH_DOCUMENTS_OVERFETCH` requests a larger bounded ANN candidate
        pool while `limit` still caps the final response. `Services.
        hybrid_search`'s `chunk_hits` pool applies the identical
        `SEARCH_DOCUMENTS_OVERFETCH` treatment to the same underlying
        `repository.search_chunks` call, for the same reason — **not**,
        despite the similar-sounding "over-fetch, then filter, then cap at a
        separate `limit`" shape, the idiom `repository.hybrid_search` itself
        uses for its own scope join: that join's `Thread`/`Channel` matches
        are required, not optional, but (a) the `Thread` match holds for any
        message carrying a `threadId` (every write path stamps it;
        `backfill_thread_ids.sh` for older data), and (b) a channel-scoped
        match narrowing to fewer results is
        the caller's own intended scope, not a staleness exclusion — so
        neither currently has this under-fill risk to over-fetch against.

        Raises `SearchNotAvailableError` when no gateway is wired (`Services`
        built with `models=None`, e.g. `FALKORCHAT_ENABLE_AGENT` off) — mirrors
        `WorkflowEngineDisabledError`'s "deployment gap, not a caller mistake"
        posture (503, not 400).
        """
        if self._models is None:
            raise SearchNotAvailableError(
                "search_documents requires a configured ModelGateway (no "
                "embedding model wired into this deployment)"
            )
        embedder = self._models.embedder("embedding", ws=ctx.ws)
        q_vec = embedder.embed(query)
        return self._repo.search_chunks(
            ctx.ws, q_vec=q_vec, k=limit * SEARCH_DOCUMENTS_OVERFETCH,
            limit=limit, timeout=RAG_QUERY_TIMEOUT_MS,
        )

    # ── §14.7 Delete + list (document-ingestion2 Stage A, FR-4/FR-8) ─────────────

    def delete_document(self, ctx: CallContext, *, document_id: str) -> dict[str, Any]:
        """FR-4 — real hard delete, explicit-id only (plan §3.5). Raises
        `DocumentNotFoundError` when nothing matched (unknown id, or already
        deleted) — mirrors `MatchNotFoundError`'s existing 404 posture."""
        deleted = self._repo.delete_document(
            ctx.ws, document_id=document_id, deleted_by=ctx.actor,
            deleted_at=self._clock(),
        )
        if not deleted:
            raise DocumentNotFoundError(document_id)
        return {"documentId": document_id, "deleted": True}

    def get_document_deletion(
        self, ctx: CallContext, *, document_id: str
    ) -> dict[str, Any] | None:
        """FR-8 — the audit record for a hard-deleted document. Returns
        `None` if `document_id` was never deleted (cannot and does not need
        to distinguish "still exists" from "never existed")."""
        return self._repo.get_document_deletion(ctx.ws, document_id=document_id)

    def list_documents(
        self, ctx: CallContext, *, current_only: bool = True, limit: int = 50,
    ) -> list[dict[str, Any]]:
        """§3.7 supporting capability — document summaries, thin passthrough."""
        return self._repo.list_documents(
            ctx.ws, current_only=current_only, limit=limit
        )

    # ── §14.8 SUPERSEDES version history + confirm/reject/recheck ────────────────
    # (document-ingestion2 Stage B, FR-3/FR-5, plan §3.4/§3.7/§3.8) — thin
    # passthroughs, same shape as the §14.6 SAME_AS review-surface methods
    # below. `decidedBy=ctx.actor`, never `'system'`, on this human/agent-
    # driven path (the auto tier's `'system'` stamp is Stage D's, folded
    # into `create_document_with_auto_supersede` itself).

    def get_document_history(
        self, ctx: CallContext, *, document_id: str
    ) -> list[dict[str, Any]]:
        """FR-5 — every version in the confirmed `SUPERSEDES` chain
        containing `document_id`, oldest to newest. Thin passthrough."""
        return self._repo.get_document_history(ctx.ws, document_id=document_id)

    def list_pending_document_updates(
        self, ctx: CallContext, *, limit: int = 50
    ) -> list[dict[str, Any]]:
        """OQ-3's dedicated review surface — `status='pending'` document-
        update suggestions only."""
        return self._repo.list_pending_document_updates(ctx.ws, limit=limit)

    def list_document_updates(
        self, ctx: CallContext, *, status: str | None = None, limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Status-filterable (or unfiltered) `SUPERSEDES` listing — audit
        parity with `list_matches`, the only way to discover the
        auto-superseded (`status='confirmed', decidedBy='system'`) tier
        once Stage D lands."""
        return self._repo.list_document_updates(ctx.ws, status=status, limit=limit)

    def confirm_document_update(
        self, ctx: CallContext, *, match_id: str
    ) -> dict[str, Any]:
        """FR-3/AC-3 — confirm a `pending` (or previously `rejected`)
        document-update suggestion. `decidedBy` is stamped from the calling
        actor, never `'system'`."""
        result = self._repo.confirm_document_update(
            ctx.ws, match_id=match_id, decided_by=ctx.actor, decided_at=self._clock(),
        )
        if result is None:
            raise DocumentUpdateNotFoundError(match_id)
        return result

    def reject_document_update(
        self, ctx: CallContext, *, match_id: str
    ) -> dict[str, Any]:
        """FR-3/AC-3 — reject a document-update suggestion. Never deletes
        the `SUPERSEDES` edge (OQ-3 parity)."""
        result = self._repo.reject_document_update(
            ctx.ws, match_id=match_id, decided_by=ctx.actor, decided_at=self._clock(),
        )
        if result is None:
            raise DocumentUpdateNotFoundError(match_id)
        return result

    def recheck_document_update(
        self, ctx: CallContext, *, match_id: str
    ) -> dict[str, Any] | None:
        """§3.4's reversed scope call — manually reopen a `rejected`
        document-update suggestion back to `pending`.

        Returns `None` on a no-op (no such `matchId`, or it isn't currently
        `rejected`) rather than raising — mirrors
        `Repository.recheck_document_update`'s own inability to distinguish
        the two cases.
        """
        return self._repo.recheck_document_update(
            ctx.ws, match_id=match_id, at=self._clock()
        )

    # ── §14.6 Entity fusion — SAME_AS review surface (K-050 M5 Stage 4) ──────────
    # FR-8 (auto-merge)/FR-9 (suggested) are written as a side effect of
    # `IngestionPipeline.extract_chunk` directly against `repo` (plan §2.2's
    # "background components write via repo, not through Services" posture,
    # `ingestion.py`'s own docstring) — nothing here triggers fusion itself.
    # These five thin passthroughs are the FR-10 confirm/reject/recheck +
    # OQ-2 review-discovery surface (plan §3.5).

    def confirm_match(self, ctx: CallContext, *, match_id: str) -> dict[str, Any]:
        """FR-10 — confirm a `pending` (or previously `rejected`) suggestion.
        `decidedBy` is stamped from the calling actor, never `'system'`."""
        result = self._repo.confirm_match(
            ctx.ws, match_id=match_id, decided_by=ctx.actor, decided_at=self._clock(),
        )
        if result is None:
            raise MatchNotFoundError(match_id)
        return result

    def reject_match(self, ctx: CallContext, *, match_id: str) -> dict[str, Any]:
        """FR-10 — reject a suggestion. Never deletes the `SAME_AS` edge (OQ-3)."""
        result = self._repo.reject_match(
            ctx.ws, match_id=match_id, decided_by=ctx.actor, decided_at=self._clock(),
        )
        if result is None:
            raise MatchNotFoundError(match_id)
        return result

    def recheck_match(self, ctx: CallContext, *, match_id: str) -> dict[str, Any] | None:
        """OQ-3's manual reopen — flips a `rejected` match back to `pending`.

        Returns `None` on a no-op (no such `matchId`, or it isn't currently
        `rejected`) rather than raising — mirrors `Repository.recheck_match`'s
        own inability to distinguish the two cases; both are equally
        "nothing to do" from the caller's perspective.
        """
        return self._repo.recheck_match(ctx.ws, match_id=match_id, at=self._clock())

    def list_pending_matches(
        self, ctx: CallContext, *, limit: int = 50
    ) -> list[dict[str, Any]]:
        """OQ-2's dedicated review surface — `status='pending'` matches only."""
        return self._repo.list_pending_matches(ctx.ws, limit=limit)

    def list_matches(
        self, ctx: CallContext, *, status: str | None = None, limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Status-filterable (or unfiltered) match listing — the plan-gate
        review's MAJOR-finding fix, the only way to discover the auto-merged
        (`status='confirmed', decidedBy='system'`) tier (plan §3.5)."""
        return self._repo.list_matches(ctx.ws, status=status, limit=limit)

    # ── §11 Workflow definitions & snapshots (M3 Slice 1) ────────────────────────
    #
    # Def authoring/reading is GLOBAL (the `reference` graph; repo methods omit
    # `ws`, plan F3); only materialization + snapshot reads consume `ctx.ws`.
    # `CallContext`/`config.get_context` are unchanged.

    @staticmethod
    def _validate_key_lengths(
        key: str, version: str, steps: list[dict[str, Any]],
        transitions: list[dict[str, Any]],
    ) -> None:
        """Reject any caller-supplied string that would land in a `UNIQUE`-
        constrained property once it reaches `reference` — K-049,
        `docs/plans/oversized-indexed-property-guard-graph.md` §5.1.

        `pydantic` already bounds these at the REST boundary
        (`schemas.py`'s `MAX_KEY_LEN=200` on `PublishWorkflowDefIn.key/version`,
        `WorkflowStepIn.key`, `WorkflowTransitionIn.from_/to`), but every
        non-REST caller (tests, scripts, a future MCP tool whose signature
        omits the bound) reaches `Services` without REST's models — this
        mirrors the bound at
        the service layer, the same pattern `MAX_CONFIG_LEN`'s ctx-merge check
        already uses in `submit_workflow_input`/`sweep_due_workflow_runs`.

        Deliberately does **not** bound a transition's `on`: it never feeds
        `Step.stepUid`'s `MERGE` key the way `from`/`to` do, and this schema
        has zero `RELATIONSHIP`-type constraints on `TRANSITION` — it isn't at
        risk of the crash class this guard defends against (FalkorDB
        v4.18.11 SIGSEGVs the whole `redis-server` process on a `CREATE`/
        `MERGE` committing >4096 bytes into a `UNIQUE`-constrained property;
        `docs/reviews/unique-constraint-oversized-value-crash-rca.md`).
        Bounding it anyway would be harmless but is scope creep against a
        guard meant to close one specific crash vector precisely; pydantic's
        own `Field(max_length=MAX_KEY_LEN)` remains sufficient defense-in-
        depth for that field alone.
        """
        if len(key) > MAX_KEY_LEN:
            raise WorkflowDefSpecError(
                f"key would be {len(key)} characters, over the "
                f"{MAX_KEY_LEN}-character bound"
            )
        if len(version) > MAX_KEY_LEN:
            raise WorkflowDefSpecError(
                f"version would be {len(version)} characters, over the "
                f"{MAX_KEY_LEN}-character bound"
            )
        for step in steps:
            skey = step["key"]
            if len(skey) > MAX_KEY_LEN:
                raise WorkflowDefSpecError(
                    f"step key would be {len(skey)} characters, over the "
                    f"{MAX_KEY_LEN}-character bound"
                )
        for tr in transitions:
            for endpoint in ("from", "to"):
                val = tr[endpoint]
                if len(val) > MAX_KEY_LEN:
                    raise WorkflowDefSpecError(
                        f"transition {endpoint!r} would be {len(val)} "
                        f"characters, over the {MAX_KEY_LEN}-character bound"
                    )

    @staticmethod
    def _validate_def_spec(
        *, kind: str, steps: list[dict[str, Any]], transitions: list[dict[str, Any]],
    ) -> str:
        """Validate a def spec BEFORE any write; return the derived `start_key`.

        Raises `WorkflowDefSpecError` (nothing written) when: `kind` is not in
        `WORKFLOW_KINDS`; a step `type` is not in `STEP_TYPES`; step keys are not
        unique; not exactly one step is marked `start: True`; or a transition
        `from`/`to` references a key that is not a declared step. This is the
        service invariant that lets the repository's inner `MATCH (start/from/to
        …)` always resolve for a valid spec (QUERIES.md §11 note).

        Five further invariants run **last**, after all of the above: a `human`/
        `wait` step must declare `config.waitsForHuman: true` (K-024 U2); a
        step's `config.requiredTools`, when present, must be a list of strings
        naming tools also present in that step's own `config.tools`, and may only
        be declared on a step of type `"agent"` (K-027 item 2,
        `docs/plans/must-post-engine-contract.md`); a `cmp`-family transition
        guard must be structurally sound (K-024 U2, `guards.validate_cmp` →
        `WorkflowConfigError`); a `WAITING_STEP_TYPES` step declaring
        `config.waitForSeconds`/`waitUntil` must also declare an outgoing
        transition guarded on the canonical, step-scoped escalation marker
        `{"kind":"cmp","path":"ctx.timerFired","op":"eq","value":"<this step's
        own key>"}` (K-028 v3, `docs/plans/workflow-timers.md` §3.3 — replaces
        v2's defective "bare unconditional fallback" invariant, which made a
        timer-bearing step never park at all; see the inline comment at that
        check for the full mechanism); and a def must carry **at least one
        transition** (K-024 U4b, O-6). Running them last is load-bearing: an
        older check must keep failing for its **own** reason, so a new invariant
        can never mask — or make vacuous a test of — a pre-existing one.
        """
        if kind not in WORKFLOW_KINDS:
            raise WorkflowDefSpecError(
                f"invalid workflow kind {kind!r} — must be one of "
                f"{sorted(WORKFLOW_KINDS)}"
            )

        keys: list[str] = []
        start_keys: list[str] = []
        for step in steps:
            skey = step["key"]
            keys.append(skey)
            stype = step.get("type")
            if stype not in STEP_TYPES:
                raise WorkflowDefSpecError(
                    f"invalid step type {stype!r} for step {skey!r} — must be one "
                    f"of {sorted(STEP_TYPES)}"
                )
            if step.get("start"):
                start_keys.append(skey)

        declared = set(keys)
        if len(declared) != len(keys):
            dupes = sorted({k for k in keys if keys.count(k) > 1})
            raise WorkflowDefSpecError(
                f"duplicate step key(s) {dupes} — step keys must be unique within a def"
            )
        if len(start_keys) != 1:
            raise WorkflowDefSpecError(
                f"a def must declare exactly one start step (start: true); "
                f"found {len(start_keys)} ({start_keys})"
            )

        for tr in transitions:
            for endpoint in ("from", "to"):
                if tr[endpoint] not in declared:
                    raise WorkflowDefSpecError(
                        f"transition {endpoint} {tr[endpoint]!r} is not a declared "
                        f"step key {sorted(declared)}"
                    )

        # ── K-024 U2 invariants — deliberately LAST (see the docstring) ─────────
        for step in steps:
            if step.get("type") not in WAITING_STEP_TYPES:
                continue
            cfg = _normalize_opaque(step.get("config"))
            if not isinstance(cfg, dict) or not cfg.get("waitsForHuman"):
                raise WorkflowDefSpecError(
                    f"step {step['key']!r} of type {step['type']!r} must declare "
                    f"config.waitsForHuman: true — a parking step without it "
                    f"self-loops until the step budget fails the run"
                )

        # ── K-027 item 2 — must-post engine contract (must-post-engine-contract.md
        # §3.4) — also deliberately LAST, for the same reason as the check above.
        for step in steps:
            cfg = _normalize_opaque(step.get("config"))
            if not isinstance(cfg, dict):
                continue
            required = cfg.get("requiredTools")
            if not required:
                continue
            if not isinstance(required, list) or not all(
                isinstance(t, str) for t in required
            ):
                raise WorkflowDefSpecError(
                    f"step {step['key']!r} config.requiredTools must be a list "
                    f"of strings, got {required!r}"
                )
            if step.get("type") != "agent":
                raise WorkflowDefSpecError(
                    f"step {step['key']!r} of type {step.get('type')!r} declares "
                    f"config.requiredTools — only an 'agent' step has an executor "
                    f"code path that can ever satisfy the obligation"
                )
            granted = set(_str_values(cfg.get("tools")))
            missing = sorted(set(required) - granted)
            if missing:
                raise WorkflowDefSpecError(
                    f"step {step['key']!r} declares config.requiredTools "
                    f"{missing} not present in its own config.tools "
                    f"{sorted(granted)}"
                )

        for tr in transitions:
            guard = _normalize_opaque(tr.get("guard"))
            # A guard that does not normalize to a dict, or that carries no `kind`, is
            # **not a declaration this validator owns** — `{"expr":"x>0"}` and an opaque
            # `"raw-string"` publish exactly as before. Only the cmp family is validated
            # here; `{"kind":"llm"}`/`{"kind":"expr"}` keep their drive-time semantics.
            if isinstance(guard, dict) and guard.get("kind") in CMP_KINDS:
                validate_cmp(guard)

        # ── K-028 v3 — workflow timers / scheduled wakeups — also LAST, for the
        # same reason (docs/plans/workflow-timers.md §3.3 / §5 step 1). A
        # `wait`/`human` step may declare `config.waitForSeconds` (relative,
        # whole seconds) or `config.waitUntil` (absolute epoch-ms) to gain a
        # due-time `Services.sweep_due_workflow_runs` can resume it on,
        # independent of any external signal. Neither key is required — absent
        # both is today's forever-park behaviour, unchanged (additive-only,
        # K-028's own scope).
        #
        # **v3 replaces v2's defective "bare unconditional fallback" invariant**
        # (`docs/plans/workflow-timers.md`'s v2→v3 revision note; `docs/reviews/
        # workflow-timers.md` Pass 3). Traced against live source: `executor.
        # _drive_loop` calls `_select_transition` on EVERY evaluation of a step,
        # first arrival included (`executor.py:471-510`), and `guards.
        # evaluate_guard` fires an unconditional (`guard: ""`) transition
        # unconditionally whenever reached (`guards.py:223-224`) — there is no
        # "first arrival vs. resume" distinction anywhere in guard evaluation.
        # So a step with a bare unconditional fallback NEVER reaches OUTCOME B
        # (suspend) at all: on first arrival, before any real signal exists, the
        # real conditional guard is false, falls through to the unconditional
        # arm, which fires immediately — the step never parks, so there is
        # nothing for a timer or the sweep to ever act on. Confirmed empirically
        # against the real engine (`ws:test`), not just reasoned about.
        #
        # **The v3 fix: require a genuinely conditional escalation guard, keyed
        # to a step-scoped, engine-reserved ctx marker nothing but the sweep can
        # ever write.** A step declaring a timer key must also declare an
        # outgoing transition whose guard is exactly `{"kind":"cmp",
        # "path":"ctx.timerFired","op":"eq","value":"<this step's own key>"}`.
        # `TIMER_FIRED_CTX_KEY` is in `RESERVED_CTX_KEYS` (module top), so no
        # human/API caller can ever set or spoof it — `_reject_reserved_keys`
        # already runs at both `start_workflow_run`'s initial ctx and
        # `submit_workflow_input`'s input. This guard is therefore FALSE at
        # first arrival (nothing has written `timerFired` yet — the step
        # correctly parks, OUTCOME B), FALSE on any ordinary human/system resume
        # including an explicit-but-negative "not yet" reply (`proof_defs.py`'s
        # `provision` step pattern: `{"provisioned": false}` writes no
        # `timerFired`, so the step correctly re-parks — this composes cleanly
        # with a timer now, unlike v2's bare-unconditional-arm fix), and TRUE
        # only when `Services.sweep_due_workflow_runs` itself wins the resume
        # CAS for this exact run and writes `ctx.timerFired = step["key"]`
        # atomically as part of that same CAS (`resume_run_with_ctx`, §12.13) —
        # at which point a `cmp` `eq` guard is deterministic and fires with
        # certainty, guaranteeing the advance the original churn-risk finding
        # needed, without ever risking a false-positive escalation on an
        # unrelated resume.
        #
        # **Step-scoping (the marker's VALUE is the firing step's own `key`, not
        # a bare boolean) closes a leakage bug self-caught while designing this
        # fix.** A bare `ctx.timerFired = true` would leak across DIFFERENT
        # timer-bearing steps in the same run: once any step's timer fires, a
        # later, different timer-bearing step reached afterward would see the
        # stale `true` already set on its own first arrival and immediately
        # escalate — reproducing the original bug one level down. Scoping the
        # value to the firing step's own key means a later step's guard
        # (`ctx.timerFired == "<its own key>"`) never matches an earlier step's
        # stale value — guaranteed by `_validate_def_spec`'s own pre-existing
        # "duplicate step key" rejection (above), which already makes step keys
        # unique within one def. The one residual this does NOT close — a def
        # whose transitions cycle back to the SAME step after that step's own
        # timer already fired once — is a narrow, accepted, documented trade-off
        # (`docs/plans/workflow-timers.md` §8), not engineered around: closing it
        # would need clearing the marker via a second, non-atomic write outside
        # the SHA-locked `_drive_loop`, reopening exactly the race window this
        # whole design exists to avoid (§3.2).
        transitions_by_from: dict[str, list[dict[str, Any]]] = {}
        for tr in transitions:
            transitions_by_from.setdefault(tr["from"], []).append(tr)

        for step in steps:
            cfg = _normalize_opaque(step.get("config"))
            if not isinstance(cfg, dict):
                continue
            has_seconds = "waitForSeconds" in cfg
            has_until = "waitUntil" in cfg
            if not has_seconds and not has_until:
                continue
            skey = step["key"]
            stype = step.get("type")
            if stype not in WAITING_STEP_TYPES:
                raise WorkflowDefSpecError(
                    f"step {skey!r} of type {stype!r} declares "
                    f"config.waitForSeconds/waitUntil — only a 'wait'/'human' "
                    f"step's sweep-eligibility check ever reads these keys"
                )
            if has_seconds and has_until:
                raise WorkflowDefSpecError(
                    f"step {skey!r} declares both config.waitForSeconds and "
                    f"config.waitUntil — ambiguous, declare at most one"
                )
            if has_seconds:
                seconds = cfg.get("waitForSeconds")
                if (
                    not isinstance(seconds, (int, float))
                    or isinstance(seconds, bool)
                    or seconds <= 0
                    or seconds > MAX_WAIT_FOR_SECONDS
                ):
                    raise WorkflowDefSpecError(
                        f"step {skey!r} config.waitForSeconds must be a positive "
                        f"number <= {MAX_WAIT_FOR_SECONDS}, got {seconds!r}"
                    )
            if has_until:
                until = cfg.get("waitUntil")
                if (
                    not isinstance(until, (int, float))
                    or isinstance(until, bool)
                    or until <= 0
                ):
                    raise WorkflowDefSpecError(
                        f"step {skey!r} config.waitUntil must be a positive "
                        f"epoch-ms timestamp, got {until!r}"
                    )
            # The canonical escalation guard, checked field-by-field on the
            # NORMALIZED guard (M-7 shape matrix — matches the existing cmp-guard
            # structural check two blocks above, `services.py:1071`, which also
            # normalizes before inspecting). Permissive of any EXTRA field a def
            # author might include; strict on the four that matter.
            has_escalation_guard = any(
                isinstance((g := _normalize_opaque(tr.get("guard"))), dict)
                and g.get("kind") == "cmp"
                and g.get("path") == "ctx." + TIMER_FIRED_CTX_KEY
                and g.get("op") == "eq"
                and g.get("value") == skey
                for tr in transitions_by_from.get(skey, [])
            )
            if not has_escalation_guard:
                raise WorkflowDefSpecError(
                    f"step {skey!r} declares config.waitForSeconds/waitUntil "
                    f"but has no outgoing transition guarded on "
                    f"{{\"kind\":\"cmp\",\"path\":\"ctx.{TIMER_FIRED_CTX_KEY}\","
                    f"\"op\":\"eq\",\"value\":{skey!r}}} — this is what "
                    f"`sweep_due_workflow_runs` needs to guarantee a due resume "
                    f"actually advances the run (K-028 v3)"
                )

        # ── K-024 U4b (O-6) — also LAST, for the same reason ───────────────────
        # `repository._PUBLISH_CYPHER` ends in `UNWIND $transitions`, which collapses
        # the row stream to zero rows AFTER the `WorkflowDef`, its `Step`s and the
        # `START` edge have already been MERGEd. `publish_def` then indexes
        # `result_set[0]` ⇒ `IndexError` ⇒ 500 — and because publish is
        # `MERGE … ON CREATE SET`, re-publishing the corrected spec on the same
        # `(key, version)` is a silent no-op on the half-written def: the version is
        # permanently wrong and unrepairable. `POST /workflow-defs` accepts
        # `"transitions": []` (schemas.py defaults it), so this is reachable from the
        # public route. Rejecting here turns an unrepairable poisoning into a clean
        # 400 with nothing written. A terminal step is one with no *outgoing*
        # transition — never a def with no transitions at all.
        if not transitions:
            raise WorkflowDefSpecError(
                "a def must declare at least one transition — a zero-transition "
                "publish partially writes the def and then fails (see O-6); model a "
                "terminal outcome as a step with no outgoing transition instead"
            )

        return start_keys[0]

    def publish_workflow_def(
        self, ctx: CallContext, *, key: str, version: str, name: str, kind: str,
        steps: list[dict[str, Any]], transitions: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Validate + publish a def version into the global `reference` graph. §11.1.

        `_validate_key_lengths` runs first (K-049 — rejects any `key`/
        `version`/step-key/transition-endpoint that would overflow the
        `UNIQUE`-constrained properties this write eventually touches), then
        the spec is validated (`_validate_def_spec`) — on any violation
        nothing is written. `config`/`guard` are serialized to opaque strings.
        A step declares itself the start via `start: True` (exactly one required);
        that step's key becomes the repository `start_key`. Global write: no `ws`.

        **Every def must carry at least one transition** (O-6): the publish query
        ends in `UNWIND $transitions`, so an empty list would half-write the def and
        then fail — and since publish is `MERGE … ON CREATE SET`, that `(key,
        version)` could never be repaired by re-publishing. A terminal outcome is a
        step with no *outgoing* transition, not a def with none.

        **Topology-immutable per version (K-034).** After spec validation, a
        second read (`read_def_structure`) checks whether `(key, version)` is
        already published; if so, `_check_no_structural_conflict` rejects
        (`WorkflowDefConflictError`, 409, nothing written) a candidate whose step-
        key set, transition-identity set `(from,to,on,order)`, or start key differs
        from what's stored. A property-only difference (`name`, `kind`, a step's
        `type`/`config`, a transition's `guard`) is not a conflict — that stays
        create-only-on-properties, unchanged (K-031-pinned). This read-then-write
        is not atomic with the repository write below — see
        `WorkflowDefConflictError`'s docstring for the residual TOCTOU shape.
        """
        self._validate_key_lengths(key, version, steps, transitions)
        start_key = self._validate_def_spec(
            kind=kind, steps=steps, transitions=transitions
        )
        repo_steps = [
            {
                "key": s["key"], "type": s["type"],
                "config": _serialize_opaque(s.get("config")),
            }
            for s in steps
        ]
        repo_transitions = [
            {
                "from": tr["from"], "to": tr["to"], "on": tr["on"],
                "order": tr["order"], "guard": _serialize_opaque(tr.get("guard")),
            }
            for tr in transitions
        ]
        existing_raw = self._repo.read_def_structure(key=key, version=version)
        _check_no_structural_conflict(
            existing_raw=existing_raw,
            candidate_raw={
                "name": name, "kind": kind, "start_keys": [start_key],
                "steps": repo_steps, "transitions": repo_transitions,
            },
            key=key, version=version, resource="workflow def",
        )
        # K-042 L2-4 (FR-9) — deliberately LAST, after the K-034 conflict check
        # above and immediately before the write (§2.7, M-4): a republish that
        # both changes topology and names an unresolvable model must return the
        # 409 above, not this check's 400.
        _check_models_resolvable(
            self._models, steps=steps, transitions=transitions,
            key=key, version=version,
        )
        return self._repo.publish_def(
            key=key, version=version, name=name, kind=kind, start_key=start_key,
            steps=repo_steps, transitions=repo_transitions,
        )

    def materialize_def(
        self, ctx: CallContext, *, key: str, version: str
    ) -> dict[str, Any]:
        """Materialize a def@version from `reference` into `ctx.ws`. §11.4.

        Two-phase (plan F4, non-atomic across the graph boundary but retry-safe):
        read the def subgraph from the global `reference` graph, then write the
        snapshot into the workspace. Raises `WorkflowDefNotFoundError` when the
        def version was never published — nothing is written. Raises
        `WorkflowDefSpecError` (K-049 — `_validate_key_lengths`, run right after
        the read) when the stored subgraph itself already carries an oversized
        `key`/`version`/step-key/transition-endpoint — a def can only reach
        `reference` in that state by some means other than
        `publish_workflow_def` (a hand-edited seed, a future non-REST publish
        path, direct repository write), since that path's own guard would have
        rejected it; this closes the gap for that case too.

        **Topology-immutable per `(key, version)` against the workspace snapshot
        (K-034).** A third read (`read_snapshot_structure`) checks whether `ctx.ws`
        already carries a snapshot for this `(key, version)`; if so,
        `_check_no_structural_conflict` rejects (`WorkflowDefConflictError`, 409,
        nothing written) a candidate whose topology differs from what's stored.
        Property-only differences stay a silent no-op (unchanged `MERGE … ON
        CREATE SET` behavior). This read-then-write is not atomic with the
        repository write below — see `WorkflowDefConflictError`'s docstring for
        the residual TOCTOU shape (it applies to this method exactly as it does to
        `publish_workflow_def`, not only the reference-graph side).
        """
        sub = self._repo.read_def_subgraph(key=key, version=version)
        if sub is None:
            raise WorkflowDefNotFoundError(
                f"workflow def {key!r} version {version!r} not found in `reference` "
                f"— publish it before materializing"
            )
        self._validate_key_lengths(key, version, sub["steps"], sub["transitions"])
        existing_raw = self._repo.read_snapshot_structure(ctx.ws, key=key, version=version)
        _check_no_structural_conflict(
            existing_raw=existing_raw,
            candidate_raw={
                "name": sub["name"], "kind": sub["kind"],
                "start_keys": [sub["start_key"]],
                "steps": sub["steps"], "transitions": sub["transitions"],
            },
            key=key, version=version, resource="workspace snapshot",
        )
        return self._repo.materialize_snapshot(
            ctx.ws, key=key, version=version,
            name=sub["name"], kind=sub["kind"], start_key=sub["start_key"],
            steps=sub["steps"], transitions=sub["transitions"],
        )

    def get_workflow_def(
        self, ctx: CallContext, *, key: str, version: str | None = None
    ) -> dict[str, Any] | None:
        """Get a def's metadata (latest if `version` None). Global read. §11.3."""
        return self._repo.get_def(key=key, version=version)

    def list_workflow_defs(
        self, ctx: CallContext, *, limit: int = 50
    ) -> list[dict[str, Any]]:
        """List published defs (global read). §11.3."""
        return self._repo.list_defs(limit=limit)

    def get_snapshot(
        self, ctx: CallContext, *, key: str, version: str
    ) -> dict[str, Any] | None:
        """Read a materialized snapshot subgraph from `ctx.ws`. §11.5."""
        return self._repo.get_snapshot(ctx.ws, key=key, version=version)

    def list_snapshots(
        self, ctx: CallContext, *, limit: int = 50
    ) -> list[dict[str, Any]]:
        """List the workspace's materialized snapshots. §11.6."""
        return self._repo.list_snapshots(ctx.ws, limit=limit)

    # ── §11 structure reads + def↔snapshot diff (K-031 observability) ────────
    # Black-box answers to three questions that otherwise need raw Cypher: is
    # what I think is published actually published; is the workspace running the
    # same thing; have `reference` and `ws:{id}` gone stale independently.
    # Read-only — this surface makes the current publish semantics *observable*,
    # it never changes or repairs them.

    def get_workflow_def_structure(
        self, ctx: CallContext, *, key: str, version: str
    ) -> dict[str, Any]:
        """Read a published def's full structure. Global read (no `ctx.ws`). §11.2.

        Raises `WorkflowDefNotFoundError` when the version was never published,
        consistent with `materialize_def`.
        """
        raw = self._repo.read_def_structure(key=key, version=version)
        if raw is None:
            raise WorkflowDefNotFoundError(
                f"workflow def {key!r} version {version!r} not found in `reference` "
                f"— publish it with POST /workflow-defs"
            )
        return _canonical_structure(
            raw, source="reference", key=key, version=version
        )

    def get_snapshot_structure(
        self, ctx: CallContext, *, key: str, version: str
    ) -> dict[str, Any] | None:
        """Read a materialized snapshot's full structure from `ctx.ws`. §11.5.

        `None` when absent (the route 404s), matching `get_workflow_def`'s
        passthrough style.
        """
        raw = self._repo.read_snapshot_structure(ctx.ws, key=key, version=version)
        if raw is None:
            return None
        return _canonical_structure(
            raw, source="workspace", key=key, version=version
        )

    def diff_def_snapshot(
        self, ctx: CallContext, *, key: str, version: str
    ) -> dict[str, Any]:
        """Compare `reference`'s def against `ctx.ws`'s snapshot at one version.

        `def` = `reference` (the *intended* truth), `snapshot` = `ws:{id}` (the
        **operational** truth — the snapshot is what the executor drives).

        One side missing is a first-class **200** carrying the presence flags: it
        is the documented trap after a `pytest`/`test_queries.sh` run wipes
        `reference` while `ws:{id}` survives, and a 404 there would push the
        operator straight back to raw Cypher. Both sides missing → 404.

        **Version-qualified**: this answers "same version, different content",
        never "wrong version". To detect a stale *version*, compare
        `GET /workflow-defs` against `GET /workspaces/{ws}/snapshots` first.
        """
        def_s = None
        raw_def = self._repo.read_def_structure(key=key, version=version)
        if raw_def is not None:
            def_s = _canonical_structure(
                raw_def, source="reference", key=key, version=version
            )
        snap_s = None
        raw_snap = self._repo.read_snapshot_structure(
            ctx.ws, key=key, version=version
        )
        if raw_snap is not None:
            snap_s = _canonical_structure(
                raw_snap, source="workspace", key=key, version=version
            )
        if def_s is None and snap_s is None:
            raise WorkflowDefNotFoundError(
                f"workflow def {key!r} version {version!r} is present neither in "
                f"`reference` nor in this workspace"
            )
        both = def_s is not None and snap_s is not None
        differences = _diff_structures(def_s, snap_s) if both else []
        return {
            "key": key,
            "version": version,
            "defPresent": def_s is not None,
            "snapshotPresent": snap_s is not None,
            "inSync": both and not differences,
            "differences": differences,
            "differenceCount": len(differences),
        }

    def check_demo_readiness(self, ctx: CallContext) -> dict[str, Any]:
        """Is `ctx.ws` ready to demo? The HTTP form of `verify_workflows.sh` (FR-10).

        For each `DEMO_EXPECTED_DEFS` pair: `diff_def_snapshot` gives presence +
        sync; `get_workflow_def_structure`/`get_snapshot_structure` add the
        Finding-3 multi-`START` tripwire (`"startKeys" in structure` — see
        K-034). Every read is wrapped in `_read_or_absent`, exactly like the
        script's `read()` helper, so a cold graph key reads as "absent", not as
        a 500. The defs are in order when every one is fully present, in sync,
        and problem-free, except that a def marked `optional` (`is_sample_def`)
        with no snapshot in this workspace is "sample not loaded": no problem,
        whatever `reference` holds, because `reference` is shared and another
        workspace may have loaded the sample. `problems` reuses the script's
        own wording verbatim — this endpoint and the script must never disagree
        about the defs.

        `state` names the case: `workflow-engine-off` when this server runs no
        workflow engine (a setting, not a fault), else `ready` or
        `not-ready` by the defs. `ready` is `state == "ready"`, so it is never
        `True` with the engine off: no workflow would answer a mention. The
        engine is this server's setting and says nothing about a def, so it
        changes neither `defs` nor `is_sample_def`, which the script shares
        from a shell where the engine setting is off by default.

        **`postSuccess` (K-039 item 3)** is a separate, purely informational
        field — a lagging, production-data signal ("of the last N triage runs,
        how many actually posted a reply") that is deliberately **not** folded
        into `ready` (plan `docs/plans/mention-reply-delivery.md` §3.3: `ready`
        stays a deterministic, configuration-only signal; a model-behavior
        metric would make it flip on LLM mood instead). `rate` is `None` when
        `sampleSize == 0` — a fresh workspace with no triage runs yet is
        "no data," not "0% healthy".
        """
        results: list[dict[str, Any]] = []
        defs_ok = True
        for key, version in DEMO_EXPECTED_DEFS:
            label = f"{key}@{version}"
            diff = _read_or_absent(
                lambda k=key, v=version: self.diff_def_snapshot(ctx, key=k, version=v),
                absent=_ABSENT_DIFF,
            )
            def_present = diff["defPresent"]
            snap_present = diff["snapshotPresent"]
            in_sync = diff["inSync"]
            optional = is_sample_def(key, version)
            entry = {
                "key": key,
                "version": version,
                "optional": optional,
                "defPresent": def_present,
                "snapshotPresent": snap_present,
                "inSync": in_sync,
                "problems": [],
            }
            results.append(entry)
            if optional and not snap_present:
                continue

            problems: list[str] = entry["problems"]
            if not def_present:
                problems.append(
                    f"{label}: not published in `reference` at this version"
                )
            if not snap_present:
                problems.append(
                    f"{label}: not materialized into ws:{ctx.ws} at this version"
                )
            if def_present and snap_present and not in_sync:
                problems.append(
                    f"{label}: reference def and ws:{ctx.ws} snapshot diverge "
                    f"({diff['differenceCount']} differences)"
                )

            sides = (
                ("reference def",
                 lambda k=key, v=version:
                     self.get_workflow_def_structure(ctx, key=k, version=v)),
                (f"ws:{ctx.ws} snapshot",
                 lambda k=key, v=version:
                     self.get_snapshot_structure(ctx, key=k, version=v)),
            )
            for side, reader in sides:
                structure = _read_or_absent(reader)
                if structure and "startKeys" in structure:
                    starts = structure["startKeys"]
                    problems.append(
                        f"{label}: {side} has {len(starts)} START edges "
                        f"({', '.join(starts)}) — see K-034"
                    )

            defs_ok = (
                defs_ok and def_present and snap_present and in_sync and not problems
            )

        # The wired executor, not `config.WORKFLOW_ENABLED`: that flag alone wires none.
        if self._executor is None:
            state = "workflow-engine-off"
        else:
            state = "ready" if defs_ok else "not-ready"

        post_success = self._repo.read_recent_post_success(
            ctx.ws, def_key=config.TRIGGER_DEF_KEY,
            def_version=config.TRIGGER_DEF_VERSION, limit=POST_SUCCESS_SAMPLE_SIZE,
        )
        sample_size = post_success["sampleSize"]
        posted_count = post_success["postedCount"]
        return {
            "state": state,
            "ready": state == "ready",
            "defs": results,
            "postSuccess": {
                "defKey": config.TRIGGER_DEF_KEY,
                "defVersion": config.TRIGGER_DEF_VERSION,
                "sampleSize": sample_size,
                "postedCount": posted_count,
                "rate": (posted_count / sample_size) if sample_size else None,
                "status": (
                    "no-data" if sample_size == 0
                    else "ok" if posted_count == sample_size
                    else "degraded"
                ),
            },
        }

    # ── §12 Workflow execution — runs, step-runs & traces (M3 executor) ──────────
    #
    # The service mints the run id + start timestamp (server clock — never
    # client-supplied), resolves the trigger message's thread into the run `ctx`
    # (so a suspend can denorm it for the resume lookup, §2.4), starts the run
    # (repository, §12.1), then hands off to the injected executor which drives the
    # §2.1 loop. Reads are thin, `ctx.ws`-scoped pass-throughs. All Cypher lives in
    # `repository.py`; the engine logic lives in `executor.py`.

    def _require_executor(self):
        if self._executor is None:
            raise WorkflowEngineDisabledError(
                "workflow executor is not wired — enable the workflow engine "
                "(app._build_default_app) before starting/resuming runs"
            )
        return self._executor

    def start_workflow_run(
        self, ctx: CallContext, *, def_key: str, version: str,
        trigger_msg_id: str | None = None, run_ctx: dict[str, Any] | None = None,
        trace: bool = False, max_steps: int | None = None,
    ) -> dict[str, Any]:
        """Start a run for a materialized def snapshot and drive it (FR-7/AC-1).

        Two self-contained start paths — the §4 first/subsequent doctrine, never a
        conditional write (K-024 D-B / plan F-2):

          * **`trigger_msg_id` given** — the chat path: `repo.start_run` (§12.1)
            with the `TRIGGERED_BY` edge, and the trigger message's thread seeded
            into the run `ctx` (`{"threadId": …}`, the §2.4 resume denorm anchor).
            A caller `run_ctx` is **merged alongside** that anchor (salesperson-ui
            S2 — the storefront starts a chat run carrying `{"language": …}`);
            omitted, the ctx is exactly `{"threadId": …}` as before.
          * **`trigger_msg_id is None`** — the process path (§12.12): no `Message`,
            no `Thread`, no `TRIGGERED_BY`. The initial ctx is the caller's
            `run_ctx` (default `{}`).

        `run_ctx` is screened by the SAME reserved-key rule on both paths, hoisted
        ahead of the branch so it runs before *anything* is read or written.

        `max_steps` lets a `process` def declare its own budget (D-H part c —
        `access-request@v1` passes 24); omitted ⇒ the executor's global default.
        Raises `WorkflowInputRejectedError` on a reserved ctx key (M-2, below),
        `WorkflowRunNotFoundError` when the snapshot (or trigger message) anchor
        misses — nothing is started in either case. A fault *during the drive* is
        caught per D-G: the run is already correctly terminal in the graph, so the
        caller gets `{"status": "failed", "error": …}`, not a traceback. Budget
        exhaustion raises nothing but reports the same way: `error` is the graph's
        own `ctx.error` note (`"step budget exceeded"`, K-096).
        """
        executor = self._require_executor()

        # M-2/F-6: reject engine-owned keys BEFORE anything is read or written, on
        # BOTH paths. A caller-set `threadId` would park a process run against a
        # real chat thread — and on the chat path would overwrite the very anchor
        # `trigger.py` step 2 resumes by. One rule, one call site (salesperson-ui
        # S2 folded the chat path into the process path's pre-existing check).
        caller_ctx = run_ctx or {}
        self._reject_reserved_keys(caller_ctx, where="run ctx")
        # …and bound its size in the SERVICE too (F-2), for the same reason
        # `submit_workflow_input` and the timer sweep already do and `schemas.py`
        # states outright: MCP and direct service callers never see a schema, and
        # `trigger.maybe_trigger`'s S2 pass-through is exactly such a caller. An
        # oversized ctx is not merely a fat graph property — the executor re-emits
        # the WHOLE ctx as a `CONTEXT:` turn on every LLM call, so it costs context
        # window every turn for the life of the run.
        # Bounds the CALLER's ctx, not the merged result: the chat path then adds
        # its own `CHAT_START_ANCHOR_KEYS` anchor, so what that path writes may
        # exceed this by the anchor's own ~20 characters. Deliberate — one call
        # site ahead of BOTH paths (and ahead of any read) beats an exact bound
        # duplicated into two branches that are self-contained by doctrine.
        caller_ctx_json = self._dump_ctx(caller_ctx)
        if len(caller_ctx_json) > MAX_CONFIG_LEN:
            raise WorkflowInputRejectedError(
                f"run ctx would be {len(caller_ctx_json)} characters, over the "
                f"{MAX_CONFIG_LEN}-character bound"
            )

        run_id = self._id()
        started_at = self._clock()
        budget = executor.step_budget if max_steps is None else max_steps

        if trigger_msg_id is not None:
            msg = self._repo.get_message(ctx.ws, msg_id=trigger_msg_id)
            thread_id = msg["threadId"] if msg else ""
            initial_ctx = self._dump_ctx(
                self._chat_start_ctx(caller_ctx, thread_id=thread_id)
            )
            started = self._repo.start_run(
                ctx.ws, run_id=run_id, def_key=def_key, def_version=version,
                started_at=started_at, trigger_msg_id=trigger_msg_id,
                ctx=initial_ctx, trace=trace, max_steps=budget,
            )
        else:
            initial_ctx = self._dump_ctx(caller_ctx)
            started = self._repo.start_run_untriggered(
                ctx.ws, run_id=run_id, def_key=def_key, def_version=version,
                started_at=started_at, ctx=initial_ctx, trace=trace,
                max_steps=budget,
            )

        if started is None:
            raise WorkflowRunNotFoundError(
                f"cannot start run: snapshot {def_key!r}@{version!r} has no START "
                f"or trigger message {trigger_msg_id!r} is missing in this workspace"
            )
        status, error, _read_ctx = self._drive_and_report(
            ctx, run_id=run_id, drive=lambda: executor.run(ctx, run_id=run_id)
        )
        out = {
            "runId": run_id, "status": status, "defKey": def_key,
            "defVersion": version, "trace": trace,
        }
        if error is not None:
            out["error"] = error
        return out

    def submit_workflow_input(
        self, ctx: CallContext, *, run_id: str, input: dict[str, Any],
    ) -> dict[str, Any]:
        """Advance a parked (`waiting`) run with human / external-signal input.

        The non-chat half of D-B: a `human` or `wait` step parks because its
        outgoing guards read data that is not in `ctx` yet; this supplies that data
        and lets the same step re-execute against it.

        Order is load-bearing:
          1. `get_run` → absent ⇒ `WorkflowRunNotFoundError` (404).
          2. not `waiting` ⇒ `WorkflowRunNotWaitingError` (409) — nothing to unblock.
          3. **Validate before touching anything (D-H):** an **empty** `input` (the
             mistake a UI is most likely to emit — a submit with nothing filled in),
             then reserved keys, then the
             parked step's own declarations (`config.fields` / `config.signal` /
             `config.expects`), resolved from `run["atStepKey"]` + `get_snapshot`
             — two existing RO reads, **no new query**. A rejected value is a free
             400: nothing written, no step budget consumed, so ordinary human
             mistakes are unbounded and cost nothing.
          4. Merge **flat** into the run ctx (so guards read `ctx.decision`, not
             `ctx.input.decision`) and bound the **merged** size here — pydantic
             only ever sees the submitted input, never the ctx it merges into (m-5).
          5. **One query (D-F):** the merged ctx rides inside the resume CAS
             (§12.13), with the `ctxVersion` from the **same** `get_run` whose
             `ctx` step 4 merged onto (K-097). Zero rows ⇒ the run is no longer
             the wait instance that was read (a concurrent resume won, even one
             whose drive re-parked it) ⇒ 409 with **nothing written** — the input
             is visibly rejected, never silently lost, and never a wrong branch.

        A drive fault after that point is D-G's failed envelope, not a 500.
        """
        executor = self._require_executor()
        run = self._repo.get_run(ctx.ws, run_id=run_id)
        if run is None:
            raise WorkflowRunNotFoundError(
                f"workflow run {run_id!r} not found in this workspace"
            )
        if run.get("status") != "waiting":
            raise WorkflowRunNotWaitingError(
                f"workflow run {run_id!r} is {run.get('status')!r}, not 'waiting' — "
                f"there is nothing to unblock"
            )

        if not input:
            # m-A: `{}` passes every other rule (no reserved key, no undeclared key),
            # merges to a no-op, wins the resume CAS and re-executes the parked step
            # against unchanged ctx — no guard fires, the step re-parks, and one of
            # the run's steps is gone. D-H's "mistakes are free" has to cover this
            # one too, and at the service layer so MCP (OQ-2) inherits it.
            raise WorkflowInputRejectedError(
                "no input submitted — an empty input cannot advance a parked run "
                "and would consume a step of the run's budget"
            )

        self._reject_reserved_keys(input, where="input")
        self._validate_against_parked_step(ctx, run, input)

        merged = _load_json_dict(run.get("ctx"))
        merged.update(input)
        merged_json = self._dump_ctx(merged)
        if len(merged_json) > MAX_CONFIG_LEN:
            raise WorkflowInputRejectedError(
                f"merged run ctx would be {len(merged_json)} characters, over the "
                f"{MAX_CONFIG_LEN}-character bound"
            )

        status, error, read_ctx = self._drive_and_report(
            ctx, run_id=run_id,
            drive=lambda: executor.resume(
                ctx, run_id=run_id, run_ctx_json=merged_json,
                ctx_version=run["ctxVersion"],
            ),
        )
        if status is None:
            # The CAS found the run no longer the wait instance that was read —
            # neither the flip, the ctx nor the version was written (§12.13).
            raise WorkflowRunNotWaitingError(
                f"workflow run {run_id!r} was resumed concurrently — the input was "
                f"not applied; re-read the run and retry"
            )
        # On a `done`/`waiting` drive the merged ctx IS the graph's ctx (the CAS
        # wrote exactly it). On any `failed` drive — a caught fault or budget
        # exhaustion (K-096) — the engine has since rewritten `ctx` with its
        # diagnostic note, so the envelope reports **that**, read back from the
        # graph, never the caller's hoped-for merge.
        out = {
            "runId": run_id, "status": status,
            "ctx": merged if read_ctx is None else read_ctx,
        }
        if error is not None:
            out["error"] = error
        return out

    # ── §12 input helpers (K-024 D-G / D-H / M-2) ────────────────────────────

    @staticmethod
    def _reject_reserved_keys(payload: dict[str, Any], *, where: str) -> None:
        """M-2/F-6: engine-owned ctx keys are never caller-supplied."""
        offending = sorted(RESERVED_CTX_KEYS & set(payload))
        if offending:
            raise WorkflowInputRejectedError(
                f"reserved key(s) {offending} may not be set in the {where} — "
                f"they are owned by the engine (see RESERVED_CTX_KEYS)"
            )

    @staticmethod
    def _dump_ctx(value: dict[str, Any]) -> str:
        return json.dumps(value, separators=(",", ":"), sort_keys=True)

    @staticmethod
    def _chat_start_ctx(
        caller_ctx: dict[str, Any], *, thread_id: str
    ) -> dict[str, Any]:
        """The chat path's initial run ctx: caller keys, engine anchor merged LAST.

        Two contracts, both asserted directly at this seam because neither is
        reachable through `start_workflow_run` once `_reject_reserved_keys` has run
        (salesperson-ui F-3 — a guard that makes the behaviour below it unreachable
        also makes it untestable from outside, so the seam is tested from inside):

          1. the anchor **always wins** a key collision — the §2.4 resume denorm
             anchor is the engine's, never a caller's;
          2. the anchor's key set is exactly `CHAT_START_ANCHOR_KEYS`, which is what
             lets that module constant stand in for this function in the
             `CHAT_START_ANCHOR_KEYS <= RESERVED_CTX_KEYS` invariant test.
        """
        return {**caller_ctx, "threadId": thread_id}

    def _validate_against_parked_step(
        self, ctx: CallContext, run: dict[str, Any], input: dict[str, Any]
    ) -> None:
        """D-H: check submitted input against the parked step's own declarations.

        `suspend_run` does not clear `AT_STEP`, so a parked run always knows which
        step it sits on — `run["atStepKey"]` plus `get_snapshot` (§11.5) resolves the
        step's `config` with no new query.

        **Permissive fallback, deliberately:** a step that declares neither `fields`
        (`human`) nor `signal` (`wait`) accepts any non-reserved key. That is what
        makes the invariant non-retroactive — no existing def or fixture can start
        failing because it never declared a field list. An unresolvable parked step
        (snapshot or step gone, opaque config) degrades the same way: a workspace
        with a deleted snapshot must not turn every input into an engine error.
        """
        step_key = run.get("atStepKey")
        if not step_key:
            return
        snapshot = self._repo.get_snapshot(
            ctx.ws, key=run.get("defKey"), version=run.get("defVersion")
        )
        if snapshot is None:
            return
        step = next(
            (s for s in snapshot.get("steps", []) if s.get("key") == step_key), None
        )
        if step is None:
            return
        config = _normalize_opaque(step.get("config"))
        if not isinstance(config, dict):
            return

        # An explicitly-declared EMPTY `fields` list is still a declaration (accepts
        # nothing); only an ABSENT declaration triggers the permissive fallback.
        accepted: set[str] | None = None
        if step.get("type") == "human" and config.get("fields") is not None:
            accepted = set(_str_values(config.get("fields")))
        elif step.get("type") == "wait" and config.get("signal"):
            accepted = {str(config["signal"])}

        if accepted is not None:
            undeclared = sorted(set(input) - accepted)
            if undeclared:
                raise WorkflowInputRejectedError(
                    f"key(s) {undeclared} are not declared by the parked step "
                    f"{step_key!r} (accepts {sorted(accepted)})"
                )

        expects = config.get("expects")
        if isinstance(expects, dict):
            for field, allowed in expects.items():
                # A non-list `allowed` is not an allowed-value declaration — skip it
                # rather than invent a rule §3.4 does not state.
                if field not in input or not isinstance(allowed, list):
                    continue
                if input[field] not in allowed:
                    raise WorkflowInputRejectedError(
                        f"value {input[field]!r} for {field!r} is not one of "
                        f"{allowed} declared by step {step_key!r}"
                    )

    def _drive_and_report(
        self, ctx: CallContext, *, run_id: str, drive: Callable[[], str | None],
    ) -> tuple[str | None, str | None, dict[str, Any] | None]:
        """`_drive_or_fault`, plus K-096's read-back of a clean `failed` drive.

        Returns `(status, error, read_ctx)` for the two REST routes
        (`start_workflow_run`, `submit_workflow_input`). Budget exhaustion is not a
        fault (plan m-11): `executor._fail_budget` stamps the run `failed` with a
        `ctx.error` note and *returns* `"failed"`, so `_drive_or_fault` hands back
        no `error` and no ctx. It is still reported: whenever the drive returns
        `failed` without a caught fault, the run is read back once and `error` and
        `read_ctx` both come from that one observation — the engine's own note and
        the graph's ctx — the same rule the fault path follows.

        **Only `failed` is read back, and that is a concurrency rule, not a saving.**
        `failed` is terminal: the only writers of an existing run's ctx are
        `resume_run_with_ctx` (needs `waiting`) and `fail_run` (inside a drive), so
        nothing can change it between the drive's return and this read. A `waiting`
        run is open to the next resume the moment the drive returns, so a read-back
        there could report another actor's ctx as this caller's result; `done`/
        `waiting` (and a CAS miss, `None`) therefore pass through unchanged, their
        ctx being the merge this caller's own CAS wrote.

        The timer sweep deliberately calls `_drive_or_fault` directly: its
        partition is by drive outcome, a budget-failed release stays `resumed`
        with status `failed`, and its result carries no ctx to correct.
        """
        status, error, read_ctx = self._drive_or_fault(
            ctx, run_id=run_id, drive=drive
        )
        if status == "failed" and error is None:
            run = self._repo.get_run(ctx.ws, run_id=run_id)
            if run is not None:
                read_ctx = _load_json_dict(run.get("ctx"))
                error = read_ctx.get("error")
        return status, error, read_ctx

    def _drive_or_fault(
        self, ctx: CallContext, *, run_id: str, drive: Callable[[], str | None],
    ) -> tuple[str | None, str | None, dict[str, Any] | None]:
        """Run `drive`, converting a drive-time engine fault into D-G's envelope.

        Returns `(status, error, fault_ctx)`. On the clean path `error` and
        `fault_ctx` are `None`; on the fault path **both** `status` and `fault_ctx`
        come from the *same* post-fault `get_run` re-read, so every field of the
        envelope reports graph truth from one observation. Reporting a re-read
        status beside the caller's submitted ctx would only half-apply m-12's rule,
        and the two could then disagree in exactly the situation where a reader most
        needs them consistent — the failed envelope must carry the engine's own
        diagnostic `ctx` note, not what the caller hoped happened.

        The executor's M-1 fault net has already `fail_run`-stamped the run before
        re-raising, so the run **is** terminal and correct in the graph: a 500
        traceback would misreport a correctly-recorded terminal run as a server bug
        and break exactly the audit property DESIGN §6.3 exists to prove.

        Two deliberate limits:
          * Only faults the executor's M-1 net has **already `fail_run`-stamped
            before re-raising** are caught here, and only out of the drive call
            itself. Four types qualify today: `NotImplementedError` (the
            typed-handler seam), `WorkflowConfigError` (a malformed guard reaching
            evaluation), `ModelResolutionError` (a step/guard/agent/embedding ref or
            role that does not resolve at drive time — e.g. a role removed from the
            overlay after the def that names it was published, FR-15's no-reload-path
            scenario, D-2) and `ProviderCallError` (a resolved model — or an
            exhausted `FallbackClient` fallback chain — that fails at call time,
            AC-8's "fails at call time" half, distinct from `ModelResolutionError`'s
            "never resolves" half; D-2). Faults raised *before* anything is written
            keep their own status codes. **Budget exhaustion is not here and must
            never be** — `_fail_budget` *returns* `"failed"` through the normal path
            and raises nothing (plan m-11); the two REST routes report it through
            `_drive_and_report`'s read-back instead (K-096). `ModelConfigError` (a malformed config
            file — bad overlay JSON, a bad `baseURL`) is deliberately **not** here:
            config is parsed once at `ModelGateway.from_env()` construction, before
            any run starts, so it has no drive-time occurrence to catch.
          * The reported status comes from that re-read, never a guess. If the graph
            says the run is still `running` (or the run has vanished), the fault
            escaped before `fail_run` landed — re-raise, because a 500 is a better
            answer than a success envelope describing a zombie run (plan m-12).

        **The fault is logged with its stack before the envelope is built** (U4b M-A).
        Swallowing the exception here also swallows it for the *chat* start path:
        `start_workflow_run` is what `trigger.py` step 3 (@mention-to-start) calls, and
        `background._safe_run_workflow`'s `logging.exception` only ever sees what propagates
        out of it. Without this line a live `triage@v1` run that dies on an unwired
        judge leaves no log entry anywhere — only a `failed` run someone has to go
        looking for. The envelope itself is D-G verbatim; only the trace is restored.
        """
        try:
            return drive(), None, None
        except (
            NotImplementedError, WorkflowConfigError,
            ModelResolutionError, ProviderCallError,
        ) as exc:
            logging.getLogger(__name__).exception(
                "workflow drive fault for run %s", run_id
            )
            run = self._repo.get_run(ctx.ws, run_id=run_id)
            status = run.get("status") if run else None
            if status not in TERMINAL_OR_PARKED_STATUSES:
                raise
            return (
                status,
                f"{type(exc).__name__}: {exc}",
                _load_json_dict(run.get("ctx")),
            )

    def resume_workflow_run(
        self, ctx: CallContext, *, run_id: str
    ) -> dict[str, Any]:
        """Resume a parked run on a human reply (§2.4/§6).

        Delegates to the executor's single-flight `waiting→running` CAS + drive;
        `status` is `None` when the CAS did not apply (the run was not waiting, or a
        concurrent reply already resumed it) — the caller treats that as a no-op.
        """
        executor = self._require_executor()
        status = executor.resume(ctx, run_id=run_id)
        return {"runId": run_id, "status": status}

    def sweep_due_workflow_runs(
        self, ctx: CallContext, *, limit: int = DEFAULT_SWEEP_LIMIT,
    ) -> dict[str, Any]:
        """Resume every `wait`/`human` run whose declared due-time has passed
        (K-028 v3, `docs/plans/workflow-timers.md` §3.5). `resume_workflow_run`'s
        batch-mode sibling: `POST /workflow-runs/due`'s manual/cron entry point
        and the periodic in-process task's tick (both out of this unit's scope)
        are thin callers of this one method.

        Dueness is derived **fresh on every call**, app-side, from data the
        engine already writes unconditionally on every park (`StepRun.startedAt`
        + `Step.config`, via the untouched `AT_STEP`/`LAST_STEP_RUN` edges — plan
        §3.2) — no new `WorkflowRun` property, no new write path, `now` never
        client-supplied (the injected `self._clock()`, matching every other
        server-minted stamp).

        **v3: a due run is resumed via `executor.resume(..., run_ctx_json=...)`
        → `resume_run_with_ctx` (§12.13)** — the *same* primitive
        `submit_workflow_input`'s human path already uses (D-F), not the plain
        no-ctx `resume_run` (§12.4) v2 used. The merged ctx carries the
        step-scoped, engine-reserved `ctx.timerFired = "<the parked step's own
        key>"` marker, written atomically as part of the same CAS the resume
        itself performs — this is what the new publish-time invariant's
        escalation guard (`_validate_def_spec`, above) is keyed to, and it is
        what guarantees a genuine sweep-triggered resume actually advances the
        run (closing the churn risk without a bare, always-fires unconditional
        arm). Zero new resume semantics either way: a concurrent human reply
        and a sweep tick race for the identical single-flight CAS and only one
        of them ever drives the run and has its ctx merge persisted (plan
        §3.5's "why this design satisfies the single-winner requirement for
        free").

        Returns `{"checked": N, "due": M, "resumed": [...], "raced": [...],
        "faulted": [...]}`: `checked` is every `waiting` candidate the read
        query returned (due or not — the query itself is due-agnostic, §3.4);
        `due` is how many actually passed their due-time; the three lists
        partition the due candidates by outcome —

          * **raced** — either the fresh read at step 5.1 already shows the run
            gone, no longer `waiting`, or moved to a *different* step than the
            one scanned (v3, plan §3.5 step 5.1 / `docs/reviews/workflow-timers.md`
            Pass 3 minor — closes a stale-scan window without a second class of
            harm: a mismatched `atStepKey` can only ever misfire the escalation
            guard on a def that later cycles back to the exact same step, which
            is already the plan's own accepted residual, §8); or the CAS itself
            found the run no longer the wait instance step 5.1 read (K-097: a
            concurrent human `POST .../input`, a chat resume, or a second sweep
            tick/process resumed it — even if that drive re-parked it at the same
            step). Harmless, not an error, either way.
          * **faulted** — `_drive_or_fault` caught one of its four named
            drive-time faults, an unnamed exception escaped the drive call
            entirely (batch isolation, below), or the merged ctx (current
            ctx + the `timerFired` marker) would exceed `MAX_CONFIG_LEN` —
            the same bound `submit_workflow_input` enforces on its own ctx
            merge, applied here so an oversized merge is never silently
            written; the run is already correctly terminal in the graph for
            the first two cases, and untouched (never resumed) for the third.
          * **resumed** — drove to a new terminal/parked status
            (`done`/`waiting`/`failed`).

        A candidate whose step declares no timer key, or isn't yet due, is
        silently excluded from all three — this is what keeps the feature
        additive-only (today's forever-park def is never swept).

        **Batch isolation beyond `_drive_or_fault`'s own four named exceptions**
        (plan §3.5 step 7): an unnamed exception driving candidate N must not
        stop candidates N+1..last from ever being evaluated — a deliberately
        different posture from `start_workflow_run`/`submit_workflow_input`,
        which let an unnamed exception propagate to a 500 for their single
        caller. Safe precisely because the executor's own M-1 fault net
        (`executor._drive`) already `fail_run`-stamps the run terminal before
        re-raising, regardless of exception type — this outer catch only needs
        to stop the *Python* exception from propagating to the next candidate,
        never re-derive terminal correctness.
        """
        executor = self._require_executor()
        now = self._clock()
        candidates = self._repo.find_due_wait_candidates(ctx.ws, limit=limit)

        resumed: list[dict[str, Any]] = []
        raced: list[dict[str, Any]] = []
        faulted: list[dict[str, Any]] = []
        due_count = 0
        for candidate in candidates:
            step_type = candidate.get("stepType")
            # Defensive, mirroring `executor._run_agent_node`'s `& granted_set`
            # posture (executor.py:697): the read query is due-agnostic by
            # design (§3.4) — a hand-crafted graph write bypassing publish-time
            # validation must not be swept just because it happens to carry a
            # `waitForSeconds`/`waitUntil` key on a non-parking step type.
            if step_type not in WAITING_STEP_TYPES:
                continue
            due_at = _wait_due_at(
                step_type, candidate.get("stepConfig"), candidate.get("parkedAt")
            )
            if due_at is None or due_at > now:
                continue
            due_count += 1
            run_id = candidate["runId"]
            step_key = candidate.get("stepKey")

            # (v3, plan §3.5 step 5.1) A fresh, immediate read — the same
            # "read right before acting" doctrine `submit_workflow_input`
            # already follows (D-H). If the run is gone, no longer `waiting`,
            # or has moved to a DIFFERENT step than the one this candidate was
            # scanned at (a concurrent resume drove it elsewhere between the
            # scan and this read), bucket directly as **raced** without
            # attempting a resume at all — merging a stale `stepKey` marker
            # onto whatever step the run sits at now would be meaningless
            # (Pass 3 minor: `atStepKey`, not just `status`).
            run = self._repo.get_run(ctx.ws, run_id=run_id)
            if (
                run is None
                or run.get("status") != "waiting"
                or run.get("atStepKey") != step_key
            ):
                raced.append({"runId": run_id})
                continue

            # (v3, plan §3.5 step 5.2) Merge the step-scoped escalation marker
            # onto the CURRENT ctx (never a stale one). The CAS below carries this
            # read's `ctxVersion` (K-097), so a resume landing between this read and
            # the CAS, even one that re-parks at the same step, refuses it. The
            # merge is the exact same shape `submit_workflow_input` already uses for human input
            # (`services.py` above: `_load_json_dict` → `.update(...)` →
            # `_dump_ctx`), with one engine-owned key instead of caller-supplied
            # ones.
            merged = _load_json_dict(run.get("ctx"))
            merged[TIMER_FIRED_CTX_KEY] = step_key
            merged_json = self._dump_ctx(merged)

            # `submit_workflow_input`'s own merged-ctx bound (D-H, above),
            # applied here too (`analyst`'s diff-gate finding): the sweep's
            # marker write must not silently write an oversized ctx. The SAME
            # exception type `submit_workflow_input` raises for this — but
            # bucketed as **faulted**, mirroring the four named drive-time
            # faults `_drive_or_fault` catches, rather than an uncaught
            # `WorkflowInputRejectedError` that would break batch isolation
            # for every remaining candidate. This run never reaches
            # `executor.resume` at all, so nothing is written for it.
            if len(merged_json) > MAX_CONFIG_LEN:
                exc = WorkflowInputRejectedError(
                    f"merged run ctx would be {len(merged_json)} characters, "
                    f"over the {MAX_CONFIG_LEN}-character bound"
                )
                faulted.append(
                    {"runId": run_id, "error": f"{type(exc).__name__}: {exc}"}
                )
                continue

            try:
                status, error, _fault_ctx = self._drive_or_fault(
                    ctx, run_id=run_id,
                    drive=lambda rid=run_id, mj=merged_json,
                    v=run["ctxVersion"]: executor.resume(
                        ctx, run_id=rid, run_ctx_json=mj, ctx_version=v,
                    ),
                )
            except Exception as exc:  # noqa: BLE001 — deliberate batch isolation
                _log.exception(
                    "workflow sweep: unexpected fault driving run %s", run_id
                )
                faulted.append(
                    {"runId": run_id, "error": f"{type(exc).__name__}: {exc}"}
                )
                continue

            if status is None and error is None:
                raced.append({"runId": run_id})
            elif error is not None:
                faulted.append({"runId": run_id, "error": error})
            else:
                resumed.append({"runId": run_id, "status": status})

        return {
            "checked": len(candidates), "due": due_count,
            "resumed": resumed, "raced": raced, "faulted": faulted,
        }

    def link_step_emission(
        self, ctx: CallContext, *, step_run_id: str, msg_id: str,
        tools_used: list[str] = (),
    ) -> dict[str, Any] | None:
        """Link `StepRun -[:PRODUCED]-> Message` (D2). QUERIES.md §12.6.

        The second query of the deliberately two-step emission (§3/§9): the message is
        posted via the guarded §4 write (`post_agent_answer`), then the emission is linked
        here. `PRODUCED` is distinct from K-013's `EMITTED` (§10). `None` when an endpoint
        is missing — a diagnosable, retry-able gap, not a torn thread. The `post_message`
        node tool (`tools.py`) drives this after posting.

        `tools_used` (K-056) is a pure pass-through to `repository.link_step_emission`'s
        breadcrumb-source stamp — see that docstring.
        """
        return self._repo.link_step_emission(
            ctx.ws, step_run_id=step_run_id, msg_id=msg_id, tools_used=tools_used,
        )

    def get_workflow_run(
        self, ctx: CallContext, *, run_id: str
    ) -> dict[str, Any] | None:
        """Read a run's state (RO pass-through). QUERIES.md §12.7."""
        return self._repo.get_run(ctx.ws, run_id=run_id)

    def read_workflow_step_runs(
        self, ctx: CallContext, *, run_id: str
    ) -> list[dict[str, Any]]:
        """The NEXT-ordered audit trail (RO pass-through). QUERIES.md §12.8."""
        return self._repo.read_step_runs(ctx.ws, run_id=run_id)

    def read_workflow_trace(
        self, ctx: CallContext, *, run_id: str
    ) -> list[dict[str, Any]]:
        """A debug run's reconstruction (RO pass-through). QUERIES.md §12.11."""
        return self._repo.read_trace(ctx.ws, run_id=run_id)

    def find_waiting_run_for_thread(
        self, ctx: CallContext, *, thread_id: str
    ) -> dict[str, Any] | None:
        """The resume lookup: the thread's parked (`waiting`) run, if any (RO). §12.9.

        Index-anchored on `WorkflowRun.status` + the denormed `waitingThreadId` (no new
        index). The trigger (§6) uses this to route a human reply to a waiting run before
        it considers @mention-to-start. `None` when nothing is parked in this thread.

        **An empty `thread_id` short-circuits to `None` without touching the graph**
        (plan F-5): a `kind:'process'` run parks with `waitingThreadId = ''` because
        it has no thread, so an empty-string lookup would match every parked process
        run and hand one of them a chat reply. No caller passes `''` today — this
        keeps it that way defensively, in the service rather than in the Cypher.
        """
        if not thread_id:
            return None
        return self._repo.find_waiting_run_for_thread(ctx.ws, thread_id=thread_id)

    def list_workflow_runs_for_thread(
        self, ctx: CallContext, *, thread_id: str, limit: int = 10
    ) -> list[dict[str, Any]]:
        """Every run this thread has ever had, newest-first (RO). QUERIES.md
        §12.14 (K-036 — web-api-coverage FR-2).

        Validates the thread exists first, raising `ThreadNotFoundError`
        exactly like `_validate_and_derive_role` does before a §4 write —
        reused here rather than inventing a second idiom. Drives the browser's
        inline run cue (polled alongside the existing message catch-up loop,
        plan §3.2) — unlike `find_waiting_run_for_thread` (the resume lookup,
        one *parked* run at most), this returns the thread's full run history.
        """
        if not self._repo.thread_exists(ctx.ws, thread_id=thread_id):
            raise ThreadNotFoundError(thread_id)
        return self._repo.find_runs_for_thread(
            ctx.ws, thread_id=thread_id, limit=limit
        )

    # ── §15 Product catalog (K-052 M6) ────────────────────────────────────────────
    #
    # Thin, `repository`-delegating passthroughs (plan §3.5) — no Cypher of their
    # own. `ctx` is accepted on both for signature symmetry with every other
    # tool-backing service method (and future auditing), not because the catalog
    # is workspace-scoped: neither takes `ctx.ws` into the query, since `Product`
    # lives in the global `reference` graph, not `ws:{id}`.

    def lookup_product(self, ctx: CallContext, *, name: str) -> dict[str, Any] | None:
        """Exact-name catalog fact lookup (FR-1/AC-1/AC-4). QUERIES.md §15.1.

        Normalizes `name` via `extraction.normalize_name` — the same shared
        normalization helper `Entity.nameNormalized` uses (§14.5) — before the
        repository's exact `=` lookup, so AC-4's wording tolerance ("how much is
        the X" vs "what's the price of the X") resolves to the same lookup once
        the calling LLM extracts the product name argument. `None` when nothing
        matches (AC-3 abstention).
        """
        return self._repo.lookup_product(
            name_normalized=extraction.normalize_name(name)
        )

    def catalog(self, ctx: CallContext, *, language: str) -> list[dict[str, Any]]:
        """The shop's catalogue in one language, cheapest first: every product with its
        text, `specs` as a list of `{label, value}` (`docs/plans/cyber-storefront.md` §3.1).

        The caller checks `language`; one the catalogue has no texts for gives rows with
        `None` texts, as does a graph seeded before the texts existed.
        """
        rows = self._repo.read_catalog(language=language)
        return [
            {
                **row, "relatedIds": row["relatedIds"] or [],
                "specs": json.loads(row["specs"] or "[]"),
            }
            for row in rows
        ]

    def product_details(
        self, ctx: CallContext, *, name: str, language: str
    ) -> dict[str, Any] | None:
        """Everything the shop knows about one product, in one language, or `None` when no
        product has that name (matched like `lookup_product`).
        """
        row = self._repo.read_product_details(
            name_normalized=extraction.normalize_name(name), language=language,
        )
        return row and {**row, "specs": json.loads(row["specs"] or "[]")}

    def filter_products(
        self, ctx: CallContext, *, category: str | None, min_price: float | None,
        max_price: float | None, badge: str | None = None, limit: int = 20,
    ) -> list[dict[str, Any]]:
        """Category/price-range/badge catalog filter (FR-2/FR-3). QUERIES.md §15.2.

        Each filter is optional, and a blank `category` or `badge` counts as omitted; an
        all-omitted call lists the whole catalog, bounded by `limit`. Empty list means
        nothing matched (AC-3 abstention).
        """
        return self._repo.filter_products(
            category=category, min_price=min_price, max_price=max_price,
            badge=badge, limit=limit,
        )

    def has_category(self, ctx: CallContext, *, category: str) -> bool:
        """Whether any catalog product is in `category` (K-078 id2 D8.1) — how
        `filter_products`' tool tells an unknown category from a known one
        emptied by its price range.

        One `repository.filter_products` read with the raw `category`, **no**
        price bounds and `limit=1` (no new Cypher). The repository owns the
        match (`normalize_name` against `Product.categoryNormalized`); this
        method never normalizes, so there is no second normalizer (K-058). A
        blank category is treated as omitted there, so `""` answers `True` on
        a non-empty catalog.
        """
        return bool(self._repo.filter_products(
            category=category, min_price=None, max_price=None, limit=1,
        ))

    def lookup_product_by_id(
        self, ctx: CallContext, *, product_id: Any,
    ) -> dict[str, Any] | None:
        """Resolve one catalog `productId` to `{productId, name, price}` (K-078
        D5), via `repository.lookup_products_by_id` — no Cypher of its own.

        `product_id` goes through `extraction.normalize_product_id` first (the
        same shared normalizer the executor's K-058 guard and K-061 dedup key
        use), so `" Wireless-Mouse-Pro "` resolves like `wireless-mouse-pro`. A
        non-string or blank value normalizes to `""` and returns `None` without
        a query; an ID not in the catalog also returns `None` (AC-3
        abstention) — never a fabricated row.
        """
        pid = extraction.normalize_product_id(product_id)
        if not pid:
            return None
        rows = self._repo.lookup_products_by_id(product_ids=[pid])
        return rows[0] if rows else None

    def catalog_index(self, ctx: CallContext) -> list[dict[str, Any]]:
        """Every catalog product as `{productId, name}` only, sorted by `name`
        (K-078 D2) — what `lookup_product_fact` lists on a miss so the model
        can pick a real `productId` instead of re-typing a (possibly
        translated) name.

        Deliberately **no** `price`/`category`: a not-found answer must never
        become a second price list the model can misjoin against
        `filter_products`' price-sorted rows (K-079). Built from the existing
        whole-catalog `repository.filter_products` call (no new Cypher),
        projected and re-sorted here; truncated silently at
        `CATALOG_INDEX_LIMIT`, the same posture `filter_products` has.
        """
        rows = self._repo.filter_products(
            category=None, min_price=None, max_price=None,
            limit=CATALOG_INDEX_LIMIT,
        )
        index = [{"productId": r["productId"], "name": r["name"]} for r in rows]
        return sorted(index, key=lambda r: r["name"])

    def category_labels(self, ctx: CallContext) -> dict[str, dict[str, str]]:
        """Every category, sorted, with the name the shop's pages show for it in each
        language: `{"Cameras": {"en": "Cameras", "pt-BR": "Câmeras", …}, …}`.

        Read from the graph with the query of the pages' catalogue, once per language of the
        shop, so the names cannot differ from what the visitor sees. In a graph seeded
        before the texts existed, every category has `{}`.
        """
        found: dict[str, dict[str, str]] = {}
        for language in config.STOREFRONT_LOCALES:
            for row in self._repo.read_catalog(language=language):
                labels = found.setdefault(row["category"], {})
                if row["categoryLabel"]:
                    labels[language] = row["categoryLabel"]
        return dict(sorted(found.items()))

    def catalog_categories(self, ctx: CallContext) -> list[str]:
        """The catalog's distinct `category` values, raw as stored and sorted
        (K-086 D6, `docs/plans/salesperson-query-graph-data.md` §4.1).

        `query_graph_data` lists them in its internal querygen prompt, so a
        category named in another language maps onto a stored value, and its
        empty-catalog-result recovery tests a `category = …` filter for exact
        membership here, the same raw `=` match `querygen.compile` ran (§4.2).
        Values are **not** normalised, for that reason. Built from the same
        whole-catalog `repository.filter_products` read as `catalog_index` (no
        new Cypher), with the same `CATALOG_INDEX_LIMIT` truncation posture.
        """
        rows = self._repo.filter_products(
            category=None, min_price=None, max_price=None,
            limit=CATALOG_INDEX_LIMIT,
        )
        return sorted({r["category"] for r in rows})

    # ── §16 Cart / Order (K-053 M6) ────────────────────────────────────────────
    #
    # `docs/plans/workflow-cart-and-totals.md` §3.3, with the explicit
    # `ensure_customer`/`ensure_cart` ownership that closes `analyst`'s MAJOR
    # finding (`docs/reviews/workflow-cart-and-totals.md`): `add_cart_item`
    # calls `ensure_customer` and `ensure_cart` before the write that would
    # otherwise silently no-op against a brand-new customer's first cart
    # action. `get_cart`, `remove_cart_item`, `clear_cart` and `place_order`
    # deliberately do **not** — a read or
    # removal against a `Customer`/`Cart` that doesn't exist yet is
    # graph-dba's own documented, legitimate "empty cart" case (graph note
    # §2.4); calling `ensure_*` there would create nodes for a customer who
    # has never added anything, for no benefit. `ctx.actor` is `customerId`
    # throughout (§3.2 — the same workspace-local `Customer` anchor
    # `workflow-durable-profile.md` reuses).

    def _priced_cart_lines(
        self, ws: str, *, customer_id: str
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """The two-graph read (graph note §6): `ws:{id}` cart lines, priced from
        `reference` in one batch round trip via `lookup_products_by_id`.

        Returns `(cart_lines, priced_lines)` — `cart_lines` is the raw
        `read_cart` result (used by callers that need `addedAt` too);
        `priced_lines` drops any line whose `productId` no longer resolves in
        the catalog (a cart referencing a since-deleted product — graph note
        §8, not addressed by any AC, so silently excluded here rather than
        raised on) and adds `name`/`price`/`lineTotal` per line. `lineTotal`
        is computed by `pricing` (FR-8), never inline.

        A line whose product has lost its price (a damaged catalogue) is left out too, with
        an error in the log: it must not sell for $0.00, and raising would fail
        `/shop/api/state` and the answer to a click that is already saved. The line stays
        in the graph and comes back with its price.
        """
        cart_lines = self._repo.read_cart(ws, customer_id=customer_id)
        if not cart_lines:
            return cart_lines, []
        products = self._repo.lookup_products_by_id(
            product_ids=[line["productId"] for line in cart_lines]
        )
        products_by_id = {p["productId"]: p for p in products}
        priced: list[dict[str, Any]] = []
        for line in cart_lines:
            product = products_by_id.get(line["productId"])
            if product is None:
                continue
            quantity = line["quantity"]
            try:
                line_total = pricing.priced_line_total(product["price"], quantity)
            except ValueError as exc:
                _log.error("cart line %r left out: %s", line["productId"], exc)
                continue
            priced.append({
                "productId": line["productId"], "name": product["name"],
                "price": product["price"], "quantity": quantity,
                "lineTotal": line_total,
            })
        return cart_lines, priced

    def add_cart_item(
        self, ctx: CallContext, *, product_id: str, quantity: int,
    ) -> dict[str, Any] | None:
        """Resolve `product_id` via `lookup_product_by_id`, ensure the
        `Customer`/`Cart` anchors, add the line (FR-1). `None` when it doesn't
        resolve (AC-3 abstention) — never a fabricated cart line. Keyed by the
        catalog's `productId`, never a model-rendered name (K-078 D1/D5).

        `ensure_customer` → `ensure_cart` → `add_to_cart`, in that order
        (§3.3) — closes the MAJOR finding: without this, a brand-new
        customer's very first add would hit `add_to_cart`'s own `MATCH
        (cart:Cart …)` and silently write nothing (graph note §2.1). Run
        *after* the product lookup so an unknown `productId` costs no extra
        writes.
        """
        product = self.lookup_product_by_id(ctx, product_id=product_id)
        if product is None:
            return None
        pricing.priced_line_total(product["price"], 1)  # raises if it cannot be sold
        customer_id = ctx.actor
        now = self._clock()
        self._repo.ensure_customer(ctx.ws, customer_id=customer_id, now=now)
        self._repo.ensure_cart(ctx.ws, customer_id=customer_id, now=now)
        result = self._repo.add_to_cart(
            ctx.ws, customer_id=customer_id, product_id=product["productId"],
            qty=quantity, now=now,
        )
        return {
            "productId": product["productId"], "name": product["name"],
            "price": product["price"], "quantity": result["quantity"],
        }

    def get_cart(self, ctx: CallContext) -> dict[str, Any]:
        """Current cart lines with live-computed prices, and `subtotal`, `shipping` and
        `total` (FR-1/FR-3; `docs/plans/cyber-storefront.md` §3.2).

        No `ensure_customer`/`ensure_cart` call (§3.3's explicit exception) —
        an empty result for a never-touched customer is indistinguishable
        from, and exactly as correct as, one for an emptied cart (graph note
        §2.4). The amounts come from `pricing.cart_totals`, by today's shop rules.
        """
        _cart_lines, priced = self._priced_cart_lines(ctx.ws, customer_id=ctx.actor)
        return {"items": priced, **pricing.cart_totals(priced)}

    # `repository.click_cart`'s answer -> what the page is told.
    _CLICK_OUTCOMES: dict[str, str] = {
        "applied": "applied", "repeat": "repeat", "other_visit": "visit_reset",
    }

    def click_cart(
        self, ctx: CallContext, *, op_id: str, thread_id: str, product_id: str,
        op: str, quantity: int | None,
    ) -> dict[str, Any]:
        """One click of the visitor `ctx.actor` on their cart
        (`docs/plans/cyber-storefront.md` §3.2, graph note G2).

        A click is a change, `op` `"add"` or `"remove"` with a `quantity` from 1 to 20
        (`None` only with `"remove"`: the whole line), never a new quantity, so a change
        the agent makes meanwhile is not lost. `op_id` names it: the same one sent again
        changes nothing. `thread_id` is the conversation the click came from.

        Returns `{"outcome", "cart"}`: `"applied"` or `"repeat"` with the cart as it is
        now, or, with nothing changed and `None` for the cart, `"visit_reset"`,
        `"no_visitor"` or `"unknown_product"`. The product is looked up first because the
        catalogue is in another graph, where the query cannot check it.

        Raises `ValueError` for a malformed click, and when a product to add has lost its
        price: nothing is saved then. After a redis error the click may have
        been saved: send it again with the same `op_id`.
        """
        if not (isinstance(op_id, str) and 1 <= len(op_id) <= 64):
            raise ValueError(f"op_id must be a string of 1 to 64 characters: {op_id!r}")
        if any(unicodedata.category(char) == "Cc" for char in op_id):
            raise ValueError(f"op_id has a control character: {op_id!r}")
        if op not in ("add", "remove"):
            raise ValueError(f"op must be 'add' or 'remove': {op!r}")
        whole_line = quantity is None and op == "remove"
        if not whole_line and not (type(quantity) is int and 1 <= quantity <= 20):
            raise ValueError(f"quantity must be a whole number from 1 to 20: {quantity!r}")

        product = self.lookup_product_by_id(ctx, product_id=product_id)
        if product is None:
            return {"outcome": "unknown_product", "cart": None}
        if op == "add":
            pricing.priced_line_total(product["price"], 1)  # raises if it cannot be sold
        clicked = self._repo.click_cart(
            ctx.ws, participant_id=ctx.actor, thread_id=thread_id, op_id=op_id,
            product_id=product["productId"], op=op, quantity=quantity, now=self._clock(),
        )
        if clicked is None:
            return {"outcome": "no_visitor", "cart": None}
        outcome = self._CLICK_OUTCOMES[clicked["outcome"]]
        cart = self.get_cart(ctx) if outcome != "visit_reset" else None
        return {"outcome": outcome, "cart": cart}

    def remove_cart_item(
        self, ctx: CallContext, *, product_id: str, quantity: int | None = None,
    ) -> dict[str, Any] | None:
        """Remove `quantity` of `product_id` from the cart, or the whole line
        when `quantity` is omitted (FR-1). Resolves `product_id` via
        `lookup_product_by_id`; `None` when it doesn't resolve (AC-3
        abstention) — checked first, before any cart read.

        No `ensure_customer`/`ensure_cart` call (§3.3's explicit exception) —
        removing from a cart that doesn't exist is a no-op, not an error.
        A full-line removal (`quantity=None`) is one query,
        `repository.remove_cart_line`, so it takes whatever the line holds at
        that moment, a click made meanwhile included. A product with no
        matching cart line (never added, or already removed) is a no-op the
        caller reports as such (`"removed": False`), not an error.
        """
        product = self.lookup_product_by_id(ctx, product_id=product_id)
        if product is None:
            return None
        customer_id = ctx.actor
        product_id = product["productId"]
        if quantity is None:
            taken = self._repo.remove_cart_line(
                ctx.ws, customer_id=customer_id, product_id=product_id, now=self._clock(),
            )
            result = None if taken is None else {"removed": True, "quantity": 0}
        else:
            result = self._repo.adjust_cart_item(
                ctx.ws, customer_id=customer_id, product_id=product_id,
                qty=quantity, now=self._clock(),
            )
        if result is None:
            return {"removed": False, "productId": product_id, "name": product["name"]}
        return {
            "removed": result["removed"], "productId": product_id,
            "name": product["name"], "quantity": result["quantity"],
        }

    def clear_cart(self, ctx: CallContext) -> None:
        """Empty the cart entirely (FR-1). No `ensure_customer`/`ensure_cart`
        call (§3.3's explicit exception) — clearing an already-empty (or
        never-touched) cart is a plain no-op.
        """
        self._repo.clear_cart(ctx.ws, customer_id=ctx.actor)

    def place_order(
        self, ctx: CallContext, *, shown: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Order what the visitor was shown and agreed to
        (`docs/plans/cyber-storefront.md` §3.2, graph note G4).

        `shown` is the summary from `get_shown_summary`, passed on unchanged. Its lines are
        ordered at its prices; anything put in the cart since stays there. One summary
        allows one order: placing it clears the summary.

        **`shown=None` orders the live cart at today's prices without any confirmation.**
        That is for today's `place_order` tool only. A caller that asks the visitor to
        confirm (the turn policy, U5b) must never pass `None` because no summary is stored:
        then nothing was agreed to, and it has to show the cart and ask.

        Returns `{"outcome", "order"}`: `"placed"` with the order as `get_current_order`
        gives it, or, with nothing written and `None` for the order, `"cart_changed"` (a
        product gone, a price or the total no longer the one shown, a line no longer in the
        cart, another or no summary stored) or `"empty"`.

        A write whose answer is lost is sent once more with the same `orderId`, which cannot
        order twice. If that fails too, the redis error is raised, and the order **may
        exist**: do not tell the visitor that nothing was ordered.
        """
        if shown is None:
            _cart_lines, priced = self._priced_cart_lines(ctx.ws, customer_id=ctx.actor)
            lines = [{**line, "unitPrice": line["price"]} for line in priced]
        else:
            lines = shown["lines"]
        if not lines:
            return {"outcome": "empty", "order": None}
        lines = [
            {key: line[key]
             for key in ("productId", "name", "unitPrice", "quantity", "lineTotal")}
            for line in lines
        ]
        totals = pricing.cart_totals(lines)
        if shown is not None:
            products = self._repo.lookup_products_by_id(
                product_ids=[line["productId"] for line in lines]
            )
            prices = {product["productId"]: product["price"] for product in products}
            # the total differs when a release changed the shipping rule since
            if totals["total"] != shown["total"] or any(
                prices.get(line["productId"]) != line["unitPrice"] for line in lines
            ):
                return {"outcome": "cart_changed", "order": None}

        sent = {
            "customer_id": ctx.actor, "order_id": self._id(), "now": self._clock(),
            "lines": lines, "shipping": totals["shipping"], "shown": _summary_text(shown),
        }
        try:
            outcome = self._repo.place_order(ctx.ws, **sent)
        except (RedisTimeoutError, RedisConnectionError):
            outcome = self._repo.place_order(ctx.ws, **sent)
        if outcome == "cart_changed":
            return {"outcome": "cart_changed", "order": None}

        # The order exists now, so a read that fails must not look like a failed order.
        try:
            order = self._repo.get_order(ctx.ws, order_id=sent["order_id"])
        except RedisError:
            order = None
        return {"outcome": "placed", "order": order or {
            "orderId": sent["order_id"], "status": "placed",
            "placedAt": sent["now"], "updatedAt": sent["now"], "lines": lines, **totals,
        }}

    def save_shown_summary(
        self, ctx: CallContext, *, summary: dict[str, Any] | None
    ) -> bool:
        """Store what the visitor was just shown and asked to confirm, replacing any older
        summary; `None` clears it (graph note G7; fields: `docs/plans/cyber-storefront.md`
        §4). `False` when there is no cart: nothing is stored, and no cart is made.
        """
        return self._repo.save_shown_summary(
            ctx.ws, customer_id=ctx.actor, summary=_summary_text(summary),
        )

    def get_shown_summary(self, ctx: CallContext) -> dict[str, Any] | None:
        """The stored summary, or `None` when nothing was shown. Pass a summary to
        `place_order` as it is: rewriting a value (15 for 15.0) makes it another one. Do
        not pass `None` on: there it means "order without asking".
        """
        text = self._repo.read_shown_summary(ctx.ws, customer_id=ctx.actor)
        return None if text is None else json.loads(text)

    def language_state(
        self, ctx: CallContext, *, thread_id: str
    ) -> dict[str, Any] | None:
        """`{"language", "locked", "openerMsgId", "sameVisit"}` of the visitor `ctx.actor`, or
        `None` when there is no such visitor (`docs/plans/cyber-storefront.md` §3.4, graph
        note G5).

        `locked`: the visitor has written in this conversation. `openerMsgId` is set while
        it holds only the shop's opener: `set_language` then needs an `Opener` in the new
        language. When `sameVisit` is false, `thread_id` is an old conversation: read the
        visitor again.
        """
        return self._repo.read_language_state(
            ctx.ws, participant_id=ctx.actor, thread_id=thread_id,
        )

    def set_language(
        self, ctx: CallContext, *, thread_id: str, language: str, opener: Opener | None,
    ) -> dict[str, Any]:
        """Change the visitor's language while they have not written yet, and replace the
        opener with `opener` in the same write (graph note G5). The caller checks that the
        shop has `language`; a missing or blank one raises `ValueError`.

        Returns `{"outcome", "language", "openerMsgId"}`, the language being the one that
        holds now: `"changed"` (`openerMsgId` names the rewritten opener, if there is one),
        or, with nothing written and `None` for the id, `"locked"`, `"other_visit"`,
        `"opener_text_missing"` (there is an opener, but `opener` is `None`) and
        `"no_visitor"` (no language either).
        """
        if not isinstance(language, str) or not language.strip():
            raise ValueError(f"language is missing: {language!r}")
        row = self._repo.set_language(
            ctx.ws, participant_id=ctx.actor, thread_id=thread_id, language=language,
            opener_text=opener and opener.text, shop_facts=opener and opener.shop_facts,
            agent_text=opener and opener.agent_text,
            summary=_summary_text(opener and opener.summary), now=self._clock(),
        )
        if row is None:
            return {"outcome": "no_visitor", "language": None, "openerMsgId": None}
        # the query names the thread's first message, which is an opener only when changed
        return row if row["outcome"] == "changed" else {**row, "openerMsgId": None}

    def rewrite_opener(
        self, ctx: CallContext, *, thread_id: str, opener: Opener,
    ) -> dict[str, Any]:
        """Replace the shop's opener, for a second checkout before the visitor has written
        (graph note G6). Returns `{"outcome", "openerMsgId"}`: `"rewritten"`, or, with
        nothing written and `None` for the id, `"no_opener"` (the conversation is empty),
        `"locked"`, `"other_visit"` and `"no_visitor"`.
        """
        row = self._repo.rewrite_opener(
            ctx.ws, participant_id=ctx.actor, thread_id=thread_id, text=opener.text,
            shop_facts=opener.shop_facts, agent_text=opener.agent_text,
            summary=_summary_text(opener.summary), now=self._clock(),
        )
        if row is None:
            return {"outcome": "no_visitor", "openerMsgId": None}
        return row if row["outcome"] == "rewritten" else {**row, "openerMsgId": None}

    def get_order_status(self, ctx: CallContext, *, order_id: str) -> str | None:
        """The `Order.status` for an already-placed order, or `None` (no such
        order) (FR-6/FR-7). No `ensure_*` call applies — this operates on an
        `Order` by `orderId`, never on `Customer`.
        """
        order = self._repo.get_order(ctx.ws, order_id=order_id)
        return order["status"] if order is not None else None

    # `transition` name -> the `repository` guarded-CAS method it drives
    # (graph note §3.4), and the statuses before and after it. A plain dict, not
    # `STEP_TYPES`-style whitelisting machinery — there are exactly three lifecycle transitions and they are
    # never extended by a workflow author (unlike `config.tools`/`STEP_TYPES`,
    # which a def declares).
    _ORDER_TRANSITIONS: dict[str, tuple[str, str, str]] = {
        "fulfill": ("fulfill_order", "placed", "fulfilled"),
        "deliver": ("deliver_order", "fulfilled", "delivered"),
        "cancel": ("cancel_order", "placed", "cancelled"),
    }

    def _order_transition(self, transition: str) -> tuple[str, str, str]:
        if transition not in self._ORDER_TRANSITIONS:
            raise UnknownOrderTransitionError(transition)
        return self._ORDER_TRANSITIONS[transition]

    def advance_order(
        self, ctx: CallContext, *, order_id: str, transition: str,
    ) -> dict[str, Any] | None:
        """Drive one guarded-CAS lifecycle transition (FR-6/FR-7, graph note
        §3.4) — `fulfill`/`deliver`/`cancel`. `None` when the CAS's own guard
        doesn't match the order's current status (a stale/duplicate/out-of-
        order attempt) — the repository write itself no-ops, this just
        forwards that. Raises `UnknownOrderTransitionError` for any other
        `transition` string — a caller/def-authoring mistake, not a runtime
        race. No `ensure_*` call applies (operates on `Order` by `orderId`,
        never on `Customer`) — used by the order-fulfillment process def's
        `human`-step resume path (§3.4), not by any agent-step tool. It asks for no
        owner: on behalf of a customer, call `advance_current_order`.
        """
        method_name, _expected, _status = self._order_transition(transition)
        method = getattr(self._repo, method_name)
        return method(ctx.ws, order_id=order_id, now=self._clock())

    def advance_current_order(
        self, ctx: CallContext, *, order_id: str, transition: str,
    ) -> dict[str, Any] | None:
        """The same transition, only if `order_id` is `ctx.actor`'s current order
        (`get_current_order`); decided by the write itself. `{orderId, status, applied}` of
        their current order afterwards, `None` when they have none.
        """
        _method, expected, status = self._order_transition(transition)
        return self._repo.advance_current_order(
            ctx.ws, customer_id=ctx.actor, order_id=order_id, expected=expected,
            status=status, now=self._clock(),
        )

    # ── §17 Durable customer profile (K-054 M6) ───────────────────────────────
    #
    # `docs/plans/workflow-durable-profile.md` §3.2. `ctx.actor` is
    # `customerId` throughout — the same workspace-local `Customer` anchor §16
    # already resolves `ctx.actor` to (`workflow-durable-profile-graph.md` §1).
    # No `ensure_customer` call needed here (unlike `add_cart_item` above):
    # `repository.upsert_profile`'s own `MERGE` creates the `Customer` anchor
    # itself when missing.

    def get_profile(self, ctx: CallContext) -> dict[str, Any]:
        """Always returns a shape with both fields, defaulting absent fields to
        `None` (plan §3.2) — **not** a `{"found": false}` abstention shape like
        the catalog-lookup tools: "no profile yet" is the ordinary
        first-conversation state here, not an error/abstention case.
        """
        profile = self._repo.get_profile(ctx.ws, customer_id=ctx.actor)
        if profile is None:
            return {"name": None, "deliveryAddress": None}
        return {"name": profile["name"], "deliveryAddress": profile["deliveryAddress"]}

    def save_profile(
        self, ctx: CallContext, *, name: str | None = None,
        delivery_address: str | None = None,
    ) -> dict[str, Any]:
        """Thin wrapper over `repository.upsert_profile` (plan §3.2). Both
        `name`/`delivery_address` are optional — an omitted field (`None`)
        leaves the stored value unchanged (AC-2), never clears it; a caller
        must never pass `""` to mean "no value" (graph note §3's caller
        contract).
        """
        result = self._repo.upsert_profile(
            ctx.ws, customer_id=ctx.actor, name=name,
            delivery_address=delivery_address, now=self._clock(),
        )
        return {"name": result["name"], "deliveryAddress": result["deliveryAddress"]}

    # ── §18 Storefront order read (QUERIES.md §18.8, salesperson-ui S4) ───────
    #
    # `docs/plans/salesperson-ui-graph.md` §10.1. **Thin on purpose**: it exists
    # so `storefront.py` never holds Cypher (`falkor-chat/AGENTS.md` rule 1,
    # `DESIGN.md` §14.2), and `ctx.actor` is `customerId` — the same
    # workspace-local `Customer` anchor §16/§17 already resolve it to. No
    # `ensure_customer` call applies: it is a read.

    def get_current_order(self, ctx: CallContext) -> dict[str, Any] | None:
        """This customer's current order — the most recently *placed* one,
        whatever its status (AC-7) — or `None` when they have placed none (or
        have no `Customer` node at all; the two collapse, and the storefront
        renders "no order" for both).

        Not "the most recent non-terminal order": the demo walks
        `placed → fulfilled → delivered` and the point is to *watch* the status
        change, so a non-terminal filter would make the order card vanish mid-
        demonstration (graph note §10.1).
        """
        return self._repo.get_customer_current_order(ctx.ws, customer_id=ctx.actor)

    # ── Structured NL query generation (K-055 M6) — no QUERIES.md section ─────
    #    (compiler-produced Cypher, not a query 1:1-mapped to QUERIES.md)
    #
    # `docs/plans/workflow-nl-query-generation.md` §3.1 step 5 / §4 step 3.

    def run_structured_query(
        self, ctx: CallContext, graph_key: str, compiled: CompiledQuery, *,
        timeout: int | None = None,
    ) -> list[dict[str, Any]]:
        """A thin pass-through to `repository.run_readonly_query` — **no
        additional logic here, deliberately**: the whole safety argument
        lives in `querygen` (Layer 1, structural) + `repository` (Layer 2,
        engine-enforced `.ro_query`), never duplicated at this layer — a
        services-layer check here could be bypassed by a future caller that
        reaches `repository.run_readonly_query` directly, so it isn't added.

        `graph_key` is already resolved by the caller (`QueryGraphDataTool`,
        from `querygen.DatasetSchema.graph_key`) — a workspace-scoped dataset
        already folds `ctx.ws` into it before this call, so `ctx` is accepted
        for interface parity with every other service method here (and for
        any future caller that wants it) but not otherwise read.

        `timeout=None` (the default) means "use
        `repository.run_readonly_query`'s own default
        (`querygen.DEFAULT_QUERY_TIMEOUT_MS`)" — the kwarg is forwarded only
        when the caller actually supplied a value, so a bare
        `run_structured_query(ctx, graph_key, compiled)` call keeps that
        safety-margin default rather than silently forwarding a literal
        `None` and disabling the timeout entirely (the FalkorDB client's own
        `ro_query(..., timeout=None)` means "no bound").
        """
        if timeout is None:
            return self._repo.run_readonly_query(graph_key, compiled)
        return self._repo.run_readonly_query(graph_key, compiled, timeout=timeout)
