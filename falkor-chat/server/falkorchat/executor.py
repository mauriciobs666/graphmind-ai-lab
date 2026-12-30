"""The offline workflow-executor engine (M3, K-022 — Phase 1 / U4).

`WorkflowExecutor` walks a materialized `WorkflowDefSnapshot` (§11) as a
`WorkflowRun`, recording each executed step as a `StepRun` and driving the
run-lifecycle state machine defined in `docs/plans/m3-executor.md` §2.1. It
orchestrates via `repository.py` (the §12 queries) and injected collaborators —
it holds **no Cypher** of its own (layering, AGENTS.md).

**This landing is offline (D3).** Step execution and guard judging are injected
seams so the whole engine (advance, NEXT audit trail, `AT_STEP` relink,
suspend/resume, step budget, done/fail, tracing) is unit-testable with **stub**
handlers/guards — no LLM, no network. The LLM-native agent-node loop (`type:'agent'`
execution) and the fuzzy-guard judge prompt landed in U6–U8; the deterministic typed
handlers (`decision`/`human`/`wait`, K-024 U2) are pure and offline by construction,
and the guard judge remains an injected callable. `_execute_step` documents which step
types the engine executes today and which are an explicit raising seam.

The §2.1 loop, mapped to code (`_drive`):

  * **OUTCOME A (advance)** — a guard fires → `record_step_and_advance(to=firing.to)`
    records the just-run step's `StepRun` **and** relinks `AT_STEP` in one atomic
    query, then (budget permitting) continue.
  * **OUTCOME B (suspend)** — no guard fires *and* the step declares
    `waitsForHuman` → record the execution (advance-to-self) then `suspend_run`
    (CAS `running→waiting`); return `waiting`.
  * **OUTCOME C (re-loop / terminate)** — no guard fires and not `waitsForHuman`:
    if the step has outgoing transitions, record (advance-to-self) and re-execute
    (a legitimate self-loop, bounded by the step budget); if it is terminal (no
    outgoing) record then `complete_run` → `done`.

Because `record_step_and_advance` couples *record* + *advance* into one atomic
query (§12.2, the M4 tail-anchored write), every executed step is recorded via it,
with the advance target being the firing transition's `to` (A) or the current step
itself (B / C — "advance-to-self", which records the `StepRun` and bumps the budget
without moving `AT_STEP`). The step budget is enforced on the *continue* paths
(A, C-reloop) using the `stepCount` the advance returns.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass, field
from typing import Any, Protocol

from .config import CallContext
from .extraction import normalize_product_id
from .guards import CMP_KINDS, GuardVerdict, evaluate_guard, render_label
from .llm import ToolCall
from .modelconfig import StaticModelGateway
from .repository import Repository, WorkflowRunNotFoundError
from .services import InvalidSearchQueryError, ServiceError, UnknownMemberError
from .tools import HumanHandoffSignal
from .transport import ProviderCallError

_log = logging.getLogger(__name__)

# Run-level step budget default (DS note Q4 / §7 — per-def default 12).
DEFAULT_STEP_BUDGET = 12
# Per-node tool-loop cap default (DS note Q4 / §7 — tool-light proof nodes = 4).
DEFAULT_MAX_ITERATIONS = 4
# Cap a trace payload at the write boundary (rule 6 — RAM). Matches MAX_CONFIG_LEN.
TRACE_PAYLOAD_MAX = 8000
# Cap the recent-thread window folded into an agent-node prompt (rule 6 — RAM/latency).
# A long thread cannot blow the prompt; the last N messages carry the live intake context,
# or N + 1 when the cut would fall on an agent message (`_read_thread_context`).
THREAD_CONTEXT_WINDOW = 20
# The user turn put in front of a conversation that would open on an assistant turn (see
# `_assemble_messages`). The model reads it, so it holds no words: any phrase would favour one
# reply language, or state a request, greeting or fact that never happened. It carries no
# speaker label either, so nothing is attributed to the customer. Not empty, because a chat
# template or server may reject or drop an empty turn.
NEUTRAL_USER_TURN = "..."
# D16 (`m3-executor.md` §2.2) — the *model-correctable* subset of `ServiceError`: failures
# caused by the arguments the model chose, which it can plausibly fix on a re-prompt. This is
# an **allowlist on purpose**: every other `ServiceError` — today `UnknownActorError`,
# `ThreadNotFoundError`, `ChannelNotFoundError`, and any subclass added later — propagates to
# the M-1 fault net rather than being silently re-prompted away.
MODEL_CORRECTABLE_TOOL_ERRORS: tuple[type[ServiceError], ...] = (
    UnknownMemberError,
    InvalidSearchQueryError,
)
# What stands in front of the facts an earlier reply showed, when they go back to the model on
# the visitor's side (`docs/plans/cyber-storefront-ml.md` §7.2). Not a speaker label of the
# transcript: neither the visitor nor the agent said it.
SHOP_LABEL = "Shop (already shown to the customer): "
# A line that begins like `SHOP_LABEL`, in any case, also behind a list mark, a bold mark or a
# speaker label. A visitor's line of this kind gets the visitor's own label, and the agent's
# words lose it (`shop_turn`). `\r\n` counts as one line break, as in `str.splitlines`.
LINE_START = r"(?:^|(?<=[\n\v\f\x1c-\x1e\x85\u2028\u2029])|(?<=\r)(?!\n))"
SHOP_LINE_START = (
    r"(?:[ \t\u00a0*_~`>#+•‣–—-]|\d{1,2}[.)]|(?:assistant|assistente|asistente)[ \t]*:)*"
    r"shop[ \t\u00a0]*\("
)
_VISITOR_SHOP_LINE = re.compile(f"{LINE_START}(?={SHOP_LINE_START})", re.IGNORECASE)
# Guard kinds that contribute a `guard_judgment` trace line (M-6): the LLM judge's
# verdicts **and** the deterministic `cmp` family. The unconditional default guard
# judges nothing and is deliberately absent.
TRACED_GUARD_KINDS: frozenset[str] = frozenset({"llm"}) | CMP_KINDS

# K-042 L2-3: `ModelGateway.Resolution.source` is the generic, kind-agnostic rung
# vocabulary (`"workspace"` / `"requested"` / `"default"`); `StepRun.modelSource`
# is this module's own persisted terminology, unchanged since Landing 1
# (`'step'` for "the step named its own model", not `'requested'`). This is the one
# place that translates between them — the resolver itself must stay caller-agnostic.
_MODEL_SOURCE_LABEL: dict[str, str] = {
    "workspace": "workspace", "requested": "step", "default": "default",
}


# ── defaults ─────────────────────────────────────────────────────────────────

def _default_id() -> str:
    return uuid.uuid4().hex


def _default_clock() -> int:
    return int(time.time() * 1000)


# ── value objects ────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class StepResult:
    """The outcome of executing one step: its opaque `output`, emitted `on`, the
    debug trace events, and the msgIds the node posted (empty for the offline stub).

    `trace` is a list of `(kind, payload)` the node accumulates while it runs (llm
    prompts/responses, tool calls/results, an exhaustion note). It is emitted by
    `_trace_step` **after** the StepRun exists (the record→trace order), so the events
    key to a real `stepRunId`. A `NullTracer` drops them all (AC-5).

    `emissions` are the msgIds this node posted (`post_message`), buffered during
    execution and drained by `_link_emissions` **after** the StepRun exists — the exact
    same deferred, stepRun-keyed lifecycle as `trace` (Option B, K-023). The tool no
    longer links inline (no `stepRunId` is resolvable at dispatch time); the executor
    owns the `StepRun -[:PRODUCED]-> Message` audit link once `_record` has run.

    `thread` is the recent thread window the node already read (`_read_thread_context`) —
    carried out so the transition guard can judge against the live conversation (DS §Q1
    RECENT-TURNS fallback) **without a second read** (m-C neutral). Empty for the offline
    stub path and for non-agent steps; `evaluate_guard` then degrades to the
    `understanding`-only path.

    `resolvedModel`/`modelSource`/`modelFallback` (K-042 Landing 2, FR-8/P2-B) carry the
    concrete model that answered this step's LLM call(s), which precedence rung named it
    (`'workspace'` — a workspace override hard-capped the resolution, L2-3; `'step'` —
    no override, the node's own `config.model`/role won; `'default'` — no override and
    no explicit choice, the kind default was used), and whether that answer came from
    an FR-18 fallback. `modelSource` is read off `ModelGateway.resolve_llm()`'s
    `Resolution.source` (`_MODEL_SOURCE_LABEL`), never derived from a local
    `config.get('model')` truthiness mirror — only the resolver knows which rung won,
    including when a workspace override targets a role that itself falls back. All
    three default to `None` —
    a non-LLM step (`decision`/`human`/`wait`, the offline `agent`-without-LLM stub)
    never sets them. For a multi-iteration `agent` node (`_run_agent_node`), the
    **last** successful `chat()` call's values win — overwritten together each
    iteration, read once after the loop exits (`-graph.md` §1.6's "last answering
    model wins" rule, extended to guard-free step nodes).

    `toolsUsed` (K-056, `docs/reviews/salesperson-tool-reliability-ml.md` §4.3) is the
    set of every non-`post_message` tool this node execution successfully dispatched
    (read off `_handle_tool_call`'s `satisfied` bookkeeping, minus `post_message` —
    delivery, not evidence). `_link_emissions` persists it onto the `Message`(s) this
    step posted (`repository.link_step_emission`'s `toolsUsed` property) as a pure
    audit/observability trail. It is **not** replayed back into any prompt the model
    reads — an earlier pass fed it into a replayed-history breadcrumb in
    `_assemble_messages`, but that was reverted (imitation risk, live-confirmed;
    `docs/reviews/salesperson-tool-reliability-impl.md`, MAJOR 1). Empty by default:
    a non-LLM step and a node that dispatched nothing carry an empty set, same posture
    as the three model fields above."""

    output: str = ""
    on: str = "done"
    trace: list[tuple[str, str]] = field(default_factory=list)
    emissions: list[str] = field(default_factory=list)
    thread: list[dict[str, Any]] = field(default_factory=list)
    resolvedModel: str | None = None
    modelSource: str | None = None
    modelFallback: bool | None = None
    toolsUsed: frozenset[str] = frozenset()


@dataclass
class _TransitionDecision:
    """Which transition fired (or `None`) plus the guard judgments made en route
    (for tracing). Judgments are `(transition, guard_text, verdict)` tuples."""

    firing: dict[str, Any] | None
    judgments: list[tuple[dict[str, Any], str, GuardVerdict]] = field(
        default_factory=list
    )


# ── the turn policy (`docs/plans/cyber-storefront.md` §3.6, §4) ───────────────

@dataclass(frozen=True)
class Post:
    """A message ready to be posted: the whole visible `text` and, for a reply with facts, the
    two parts in which it goes back to the model later. Both parts, or neither. `agent_cart` is
    stored with it for the policy's next turn; the model never gets it."""

    text: str
    shop_facts: str | None
    agent_text: str | None
    agent_cart: str | None = None


@dataclass(frozen=True)
class Retry:
    """The model is to write its message again; `message` tells it why."""

    message: str


@dataclass(frozen=True)
class Hold:
    """A tool call that is not run. The model is told `reason`; a recorded run keeps `code`
    instead, if there is one."""

    reason: str
    code: str | None = None


class TurnPolicy(Protocol):
    """What a deployment decides about an agent's turn: which calls run, and what is posted.

    One object serves all turns, some at the same time, and keeps nothing between them:
    everything of a turn is in the state that `start` returns. Its one user is the
    storefront (`shop_turn.ShopTurnPolicy`)."""

    def start(self, ctx: CallContext, run_ctx: dict[str, Any],
              thread_msgs: list[dict[str, Any]], *, window_cut: bool) -> Any: ...

    def context(self, state: Any) -> dict[str, Any]:
        """Added to the CONTEXT block of this turn; never stored in the run."""

    def notes(self, state: Any) -> dict[str, str]:
        """Lines for the model alone, by the id of the thread message each stands before."""

    def schemas(self, state: Any, offered: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """The tool schemas the model gets this turn, from the tools' own. What the policy adds
        is for its `compose` to read; nothing it adds is refused when it is missing."""

    def before_call(self, state: Any, call: ToolCall) -> Hold | dict[str, Any] | None:
        """Hold the call, or hand the tool arguments the model has no part in, or neither."""

    def after_call(self, state: Any, call: ToolCall, result: str) -> None: ...

    def compose(self, state: Any, arguments: dict[str, Any], *,
                can_retry: bool) -> Post | Retry | None:
        """What to post for the agent's `post_message` with these `arguments`; `None`: nothing,
        and what the visitor is owed comes from `finish`. Never a `Retry` when `can_retry` is
        false. Plain text that ends the turn after a `None` comes here too, for the record:
        it is not posted."""

    def posted(self, state: Any, post: Post, msg_id: str) -> None: ...

    def finish(self, state: Any, *, failed: bool) -> Post | None:
        """What the turn still owes the visitor. Runs at the end of every turn, and when it
        `failed` before the error is passed on. Then it is tried again if it raises, or its
        post does (`_FINISH_TRIES`), so it must be able to start over, and must not give again
        what was posted."""

    def snapshot(self, state: Any) -> dict[str, Any]:
        """`{"cart", "orders", "address"}` as they are now, for a recorded run."""


class TurnRecord(Protocol):
    """Where a measured run keeps every step of a turn (plan §3.10)."""

    def turn(self, *, turn_id: str, thread_id: str | None,
             message_id: str | None) -> AbstractContextManager[Any]: ...

    def write(self, line: str, **values: Any) -> None: ...


class _NoRecord:
    """No run is being recorded."""

    def turn(self, **_ids: Any) -> AbstractContextManager[Any]:
        return nullcontext()

    def write(self, line: str, **values: Any) -> None:
        return None


_NO_RECORD = _NoRecord()


#: How often a failed turn tries to tell the visitor what it did (`TurnPolicy.finish`): one
#: failed read must not cost them that.
_FINISH_TRIES = 3


@dataclass
class _Turn:
    """One agent turn as the loop needs it. `policy` is `None` in a workflow without one."""

    policy: TurnPolicy | None = None
    window_cut: bool = False
    state: Any = None
    #: Whether an answer of the model is left for a rewrite.
    can_retry: bool = False
    #: Whether the step has `post_message`; without it the policy only watches its tools.
    may_post: bool = False
    #: Whether the policy kept a message back, because it answers itself at the end.
    kept_back: bool = False
    #: The rewrite just asked for, until the loop has passed it on.
    rewrite: str | None = None
    finished: bool = False


# ── tracing (FR-4 / AC-5) ────────────────────────────────────────────────────

class Tracer(Protocol):
    """The per-run trace seam. `GraphTracer` writes `TraceEvent`s for a debug
    instance; `NullTracer` no-ops for a lean run (AC-5 by construction)."""

    def record(
        self, ws: str, *, step_run_id: str, seq: int, kind: str, payload: str
    ) -> None: ...


class NullTracer:
    """Records nothing — the non-debug tracer (a lean run writes zero TraceEvents)."""

    def record(self, ws: str, *, step_run_id: str, seq: int, kind: str,
               payload: str) -> None:
        return None


class GraphTracer:
    """Writes one `TraceEvent` per recorded aspect via `repository.append_trace_event`
    (§12.10). Mints `traceId`s and stamps `at` from injected id/clock; caps the
    payload length at the write boundary (rule 6)."""

    def __init__(self, repo: Repository, *, id_gen: Callable[[], str] = _default_id,
                 clock: Callable[[], int] = _default_clock) -> None:
        self._repo = repo
        self._id = id_gen
        self._clock = clock

    def record(self, ws: str, *, step_run_id: str, seq: int, kind: str,
               payload: str) -> None:
        self._repo.append_trace_event(
            ws, step_run_id=step_run_id, trace_id=self._id(), seq=seq,
            kind=kind, at=self._clock(), payload=payload[:TRACE_PAYLOAD_MAX],
        )


_NULL_TRACER = NullTracer()


def _provider_failure(exc: ProviderCallError) -> ProviderCallError:
    """The same error with only its kind and status as its text, as in the turn record."""
    text = str(exc.kind or type(exc).__name__)
    if exc.status is not None:
        text += f" {exc.status}"
    causes = tuple(_provider_failure(cause) for cause in exc.causes)
    if causes:
        text += f" ({'; '.join(map(str, causes))})"
    return ProviderCallError(text, kind=exc.kind, status=exc.status, causes=causes)


@contextmanager
def _without_the_providers_text() -> Iterator[None]:
    """A provider's error names its address and quotes its answer, or the key when that cannot
    be sent. It ends in the log, the run's stored note and the turn record, so what a model
    call raises goes on without that text, and its traceback without the original."""
    try:
        yield
    except ProviderCallError as exc:
        raise _provider_failure(exc) from None


def _failure_text(exc: Exception) -> str:
    return str(exc) if isinstance(exc, ProviderCallError) else repr(exc)


def _short(value: Any, limit: int = 200) -> str:
    """A compact string form of a trace payload fragment (final cap is at the write boundary)."""
    text = value if isinstance(value, str) else json.dumps(value, sort_keys=True, default=str)
    return text if len(text) <= limit else text[:limit] + "…"


def _describe_result(result: Any) -> str:
    """A one-line trace description of an LLM turn (tool calls named, or the text)."""
    if result.is_tool_call:
        return "tool_calls: " + ", ".join(c.name for c in result.tool_calls)
    return "text: " + _short(result.text or "")


def _append_turn(messages: list[dict[str, Any]], role: str, content: str) -> None:
    """Append a `user`/`assistant` turn, coalescing into the previous message instead of
    appending a new one when that would produce two consecutive same-role turns (K-048): a
    strict-alternation chat template (live-confirmed: LM Studio's Ministral-3B) hard-rejects
    that shape with an HTTP 400 ("conversation roles must alternate user and assistant
    roles"); a tolerant template (Qwen) accepts it today, which is exactly why this can't be
    "obviously" broken in production. Only ever merges when the previous message's role
    equals this turn's role — it never merges into a leading `system` message (a different
    role, and always singular), so it is a no-op whenever the sequence is already
    alternating. Covers both known trigger shapes with one primitive: two consecutive thread
    turns from the same side (no reply in between — plausible, not yet live-observed) and the
    always-`user` trailing CONTEXT block landing after a `user`-authored last turn
    (`intake`'s first call; every `research`→`answer` handoff, since `research` never posts a
    thread-visible turn)."""
    if messages and messages[-1]["role"] == role:
        messages[-1]["content"] = f"{messages[-1]['content']}\n\n{content}"
    else:
        messages.append({"role": role, "content": content})


def _assistant_turn(result: Any) -> dict[str, Any]:
    """Echo the model's tool-call turn back into the message list (OpenAI shape) so the
    tool results that follow are correlated by `tool_call_id`."""
    return {
        "role": "assistant",
        "content": result.text or "",
        "tool_calls": [
            {
                "id": c.id, "type": "function",
                "function": {
                    "name": c.name,
                    "arguments": json.dumps(c.arguments, separators=(",", ":")),
                },
            }
            for c in result.tool_calls
        ],
    }


def _str_list(value: Any) -> list[str]:
    """A defensive list-of-strings view of an authored config list (`config.fields`).

    Config is author-supplied data, so a non-list (or a list of non-strings) must not
    raise inside a pure handler — it degrades to what it can describe."""
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, str)]


def _dumps(obj: Any) -> str:
    """Serialize a step-output envelope compactly and deterministically (stable key order,
    so a `StepRun.output` is byte-comparable across runs)."""
    return json.dumps(obj, separators=(",", ":"), sort_keys=True)


_FACT_BEARING_RE = re.compile(r"\$\s?\d|\b\d+\.\d{2}\b")


def _looks_fact_bearing(text: str) -> bool:
    """K-056 (`docs/reviews/salesperson-tool-reliability-ml.md` §4.1/§5): a cheap,
    catalog-vocabulary-free heuristic for "this answer states a specific fact a lookup
    tool would ground" — a currency-prefixed number (`$29.99`, `$ 30`) or a two-decimal
    price-shaped number (`29.99`). Deliberately narrow (false negatives over false
    positives — a chatty non-fact reply must never trip the signal) and deliberately not
    keyed to any product/catalog vocabulary, so it stays meaningful for whatever
    fact-bearing tools K-053/K-054/K-055 add later.

    Intentionally coarse on the bare two-decimal branch: it also fires on any
    digits-dot-two-digits token with no currency context at all — e.g. "version 3.14
    release" or "that is 100.00 dollars" both match. This only feeds
    `_note_possible_fabrication`, an advisory `WARNING`-only log signal that never
    raises or blocks (`docs/reviews/salesperson-tool-reliability-impl.md`, MINOR 1);
    tighten (require the token adjacent to a currency cue) only if the log noise
    becomes disruptive."""
    return bool(_FACT_BEARING_RE.search(text))


# K-058 (`docs/reviews/salesperson-tool-reliability-ml.md` §9.2/§9.4) under
# provenance grounding (K-078, `docs/plans/salesperson-cart-product-id.md` D3):
# the write-mutating tools whose call carries a single catalog-target argument,
# and that argument's name. `add_to_cart`/`remove_from_cart` take the catalog's
# `productId`, copied by the model from a tool result — the class of call the
# confirmed repro (§9.2, a later turn's tool loop re-issuing an earlier turn's
# add) and the remove-retrigger condition (§9) both target. Such a call is held
# unless a grounding tool (`_GROUNDING_SOURCES`) dispatched in THIS node
# execution returned that same `productId`.
#
# Why provenance, not text (K-078): the guard used to hold a call whose
# `productName` was not a substring of the turn's own text. That failed every
# es/pt-BR customer — the model translated the name, and an ID is never in the
# user's text at all — so it now asks a language-independent question instead:
# did a tool this node execution ran return this ID? An earlier turn's tool
# results never reach the model (`_assemble_messages` rebuilds each turn from
# the prompt, the posted thread and `CONTEXT` only), so a re-fire's ID is never
# grounded unless the model looks it up again this turn.
#
# `place_order`/`clear_cart` carry no such argument and `save_profile`'s
# `name`/`deliveryAddress` are free-form customer text, not a catalog target —
# deliberately out of scope; extend this mapping if a future incident needs it.
#
# Adding a write tool here?
#   * add its `_GROUNDING_SOURCES` row (which tools' results may ground it) and
#     its `_HELD_REASON` text — a missing row fails loudly (`KeyError` on the
#     node's first successful dispatch, or on its first hold), never silently;
#   * check whether its own `run()` wrapper applies a post-guard argument
#     default (like `add_to_cart`'s `quantity` — K-061's original bug,
#     `docs/reviews/salesperson-tool-reliability-ml.md` §15.2) and give it a
#     `_DEDUP_ARG_RESOLVERS` entry below — otherwise it falls through to the
#     raw-argument dedup key and can reintroduce the exact same loophole.
_WRITE_TARGET_ARG: dict[str, str] = {
    "add_to_cart": "productId",
    "remove_from_cart": "productId",
}

# K-078 D3: per write tool, the tools whose successful result may ground its
# target ID this node execution. `view_cart` deliberately does NOT ground an
# add: the cart's contents are exactly the previous turn's writes, so "it was
# in the cart I just viewed" is the re-fire shape itself. A remove, by
# contrast, naturally targets what is in the cart. `query_graph_data` is here,
# but surfaces no `productId` today: K-079 F2 chose `name` as a catalog row's
# identity column, not `productId` (`docs/plans/salesperson-query-graph-data.md`
# §3.2). The dotted-key match in `_collect_target_values` (`p.productId`) is
# kept for that section's reversal trigger, which would ground such a row with
# no change here. A write tool is deliberately not a source for itself (plan D3 listed
# it; dropped on review n1): a write dispatches only when its normalized ID is
# already in its own set, and its result echoes that same ID, so the row could
# never add anything — it only suggested that a write grounds itself.
_GROUNDING_SOURCES: dict[str, frozenset[str]] = {
    "add_to_cart": frozenset({
        "lookup_product_fact", "filter_products", "query_graph_data",
    }),
    "remove_from_cart": frozenset({
        "lookup_product_fact", "filter_products", "query_graph_data", "view_cart",
    }),
}

# K-078 D3 (review F1): the held call's `reason`, per tool — **conditional** on
# purpose. An unconditional "look it up, then retry" would hand a re-fire its own
# recovery path; this restates "only what the customer asked for in their
# current message" first. `{value}` is the call's raw `productId`, repr'd.
# The add message names only `lookup_product_fact`/`filter_products` — narrower
# than `_GROUNDING_SOURCES["add_to_cart"]` on purpose (the model is pointed at
# the two lookups it should use); do not "fix" one to match the other.
_HELD_REASON: dict[str, str] = {
    "add_to_cart": (
        "productId {value} was not returned by lookup_product_fact or "
        "filter_products in this turn, so the call was not run. Only add a "
        "product the customer asked for in their current message. If they did "
        "ask for this one, look it up first with lookup_product_fact (by its "
        "catalog name) or filter_products, and pass the productId that result "
        "returns. If they did not, do not add it."
    ),
    "remove_from_cart": (
        "productId {value} was not returned by lookup_product_fact, "
        "filter_products or view_cart in this turn, so the call was not run. "
        "Only remove a product the customer asked for in their current message. "
        "If they did ask for this one, look it up first with lookup_product_fact "
        "(by its catalog name), filter_products or view_cart, and pass the "
        "productId that result returns. If they did not, do not remove it."
    ),
}


def _collect_target_values(content: str, arg: str) -> set[str]:
    """Every normalized ID a tool result surfaces for a write tool's target
    argument `arg` (K-078 D3): parse `content` as JSON (a non-JSON result, e.g.
    `place_order`'s empty-cart string, contributes nothing), walk dicts and
    lists recursively, and collect `normalize_product_id(v)` for every `str`
    value `v` whose key is `arg` or ends in `"." + arg` — the dotted form keeps
    a `query_graph_data` row like `{"p.productId": …}` counting. `""` is
    dropped, so a blank ID can never be grounded."""
    try:
        root = json.loads(content)
    except (ValueError, TypeError):
        return set()
    suffix = "." + arg
    found: set[str] = set()
    stack: list[Any] = [root]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            for key, value in node.items():
                if isinstance(value, str):
                    if key == arg or (isinstance(key, str) and key.endswith(suffix)):
                        found.add(normalize_product_id(value))
                else:
                    stack.append(value)
        elif isinstance(node, list):
            stack.extend(node)
    found.discard("")
    return found


def _resolve_add_to_cart_dedup_args(arguments: dict[str, Any]) -> dict[str, Any]:
    """Project an `add_to_cart` call onto exactly what `AddToCartTool.run`
    honours (K-078 D4): the normalized `productId` and the wrapper-level
    `quantity` default (`arguments.get("quantity") or 1`). For K-061 dedup-key
    purposes only — the dispatched call still receives the model's raw
    arguments. So an omitted `quantity` and an explicit `quantity: 1` (both
    "add 1"), an ID's letter case, and an ignored extra argument (a stray
    `productName`) all hash identically."""
    return {
        "productId": normalize_product_id(arguments.get("productId")),
        "quantity": arguments.get("quantity") or 1,
    }


def _resolve_remove_from_cart_dedup_args(arguments: dict[str, Any]) -> dict[str, Any]:
    """Project a `remove_from_cart` call onto exactly what
    `RemoveFromCartTool.run` honours (K-078 D4): the normalized `productId` and
    `quantity` **exactly as passed** — never `or None`/`or 1`, since an omitted
    `quantity` means "remove the whole line", a distinct request from any
    explicit value (including `0`, review F8)."""
    return {
        "productId": normalize_product_id(arguments.get("productId")),
        "quantity": arguments.get("quantity"),
    }


# K-061 keying-loophole fix (`docs/reviews/salesperson-tool-reliability-ml.md`
# §15.2, rep-20 ground truth): a live regression pass found the shipped guard's
# `dispatch_key = (call.name, _dumps(call.arguments))` hashes the model's raw,
# pre-default JSON — so two semantically identical calls ("add 1" with and
# without an explicit `quantity: 1`) produced two different keys and both
# dispatched, doubling the cart line. Each tool named in `_WRITE_TARGET_ARG`
# gets its OWN resolver here, projecting the call onto exactly the arguments
# that tool's `run()` honours (K-078 D4) — deliberately not a generic "look up
# the JSON-schema `default`" lookup (neither tool's schema declares one) and
# deliberately not a single shared resolver, because the two tools' semantics
# genuinely differ:
#
#   * `add_to_cart` collapses an omitted/falsy `quantity` to `1` INSIDE THE
#     WRAPPER (`tools.py` `AddToCartTool.run`), so its dedup key must too.
#   * `remove_from_cart` has NO such default — `quantity` is passed through
#     unchanged (`tools.py` `RemoveFromCartTool.run`), and an omitted
#     `quantity` there means "remove the whole line", a semantically DISTINCT
#     request from any explicit quantity value. Its resolver normalizes the
#     `productId` and keeps `quantity` raw, so "omit quantity" and
#     "quantity: N" stay different dedup keys.
#
# Both normalize the `productId` (`normalize_product_id`) and drop every
# argument the tool ignores, so neither letter case nor a stray `productName`
# gives one request two keys.
_DEDUP_ARG_RESOLVERS: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    "add_to_cart": _resolve_add_to_cart_dedup_args,
    "remove_from_cart": _resolve_remove_from_cart_dedup_args,
}


def _resolve_dedup_arguments(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """The K-061 same-turn guard's dedup key is computed from this, never from
    `call.arguments` directly — see `_DEDUP_ARG_RESOLVERS` above for why a
    per-tool resolver, not a generic default lookup."""
    resolver = _DEDUP_ARG_RESOLVERS.get(name)
    return resolver(arguments) if resolver else arguments


def _missing_required_tools(
    required: set[str], satisfied: set[str], emissions: list[str]
) -> set[str]:
    """Which of an `agent` node's `config.requiredTools` (already intersected with the
    node's granted set — see `_run_agent_node`) were never satisfied this execution
    (`docs/plans/must-post-engine-contract.md` §3.2).

    `post_message` is a special case: its satisfaction is read off `emissions` (buffered
    by `_buffer_emission` only when a dispatched call's result envelope actually carried a
    `"posted"` msgId), **not** the generic `satisfied` set — `PostMessageTool.run` can
    return a string error result *without raising* (e.g. "no thread is bound to this
    run"), which still reaches `_handle_tool_call`'s success path and would wrongly mark
    the generic rule satisfied. Every other required tool name uses `satisfied`
    membership, since no richer signal exists for a tool the engine doesn't otherwise
    understand."""
    missing: set[str] = set()
    for name in required:
        if name == "post_message":
            if not emissions:
                missing.add(name)
        elif name not in satisfied:
            missing.add(name)
    return missing


def _load_json_obj(raw: str | None) -> dict[str, Any]:
    """Deserialize an opaque `ctx`/`config` string to a dict (rule 8 is app-side).

    `None`/`""`/non-object → `{}` so callers can `.get(...)` safely.
    """
    if not raw:
        return {}
    try:
        obj = json.loads(raw)
    except (ValueError, TypeError):
        return {}
    return obj if isinstance(obj, dict) else {}


class WorkflowExecutor:
    """Drives a `WorkflowRun` through the §2.1 lifecycle (offline Phase-1 engine).

    Constructed with injected collaborators so the loop is testable with stubs:
      * `services` — the domain layer (post/retrieve seams for later phases; unused
        by the Phase-1 core).
      * `repo` — the §12 run/step-run/trace queries (1:1).
      * `llm` / `tool_registry` — LLM tool-calling + node capabilities (later units;
        accepted here, unused offline).
      * `guard_judge` — the fuzzy-guard decision seam handed to `guards.evaluate_guard`
        as `judge=`: a callable `(condition, *, understanding, recent_turns, ctx,
        step_output) -> {decision, rationale}` (Q1 extract-then-judge; `recent_turns` is
        the DS RECENT-TURNS fallback, non-empty only when no `understanding` was
        emitted — `guards` applies the omit rule). Only invoked for `{"kind":"llm"}`
        guards; the empty-string unconditional guard never calls it. `evaluate_guard`
        applies the bias-to-suspend policy on malformed/contradictory output.
      * `tracer` — the debug `GraphTracer` (or any `Tracer`); a `NullTracer` is used
        for a non-debug run regardless (AC-5).
      * `step_budget` — the default `maxSteps` a run starts with (the run carries its
        own `maxSteps`, which the executor enforces).
      * `human_speaker_label` — when set, the speaker every non-assistant thread turn is
        rendered under in the model's transcript, instead of its `displayName` (K-078 id2
        D9: the storefront passes `storefront.CUSTOMER_SPEAKER_LABEL`, so a participant's
        display name never reaches the model as a speaker prefix). `None`, the default,
        keeps display names, which a multi-human dev thread needs.
      * `turn_policy` — the storefront's rules for a turn (`TurnPolicy`). `None`: agent
        nodes run as they always did, and the model gets exactly the same messages.
      * `thread_window` — how many messages of the thread the model sees, about
        (`_read_window`). `None` is `THREAD_CONTEXT_WINDOW`.
      * `turn_record` — records every step of a turn for a measured run; `None` records
        nothing (`docs/plans/cyber-storefront.md` §3.10).

    `id_gen`/`clock` mint `stepRunId`s and monotonic `startedAt`/`endedAt` stamps;
    the clock is wrapped monotonic (like the message clock) so same-ms StepRun ties
    are impossible — the `NEXT` audit trail then coincides with `startedAt` order
    (§12.8).
    """

    def __init__(
        self,
        services: Any,
        repo: Repository,
        *,
        llm: Any = None,
        guard_judge: Callable[..., Any] | None = None,
        tool_registry: Any = None,
        tracer: Tracer | None = None,
        step_budget: int = DEFAULT_STEP_BUDGET,
        id_gen: Callable[[], str] = _default_id,
        clock: Callable[[], int] = _default_clock,
        models: Any = None,
        human_speaker_label: str | None = None,
        turn_policy: TurnPolicy | None = None,
        thread_window: int | None = None,
        turn_record: TurnRecord | None = None,
    ) -> None:
        self._services = services
        self._turn_policy = turn_policy
        self._thread_window = thread_window
        self._record_turns = turn_record is not None
        self._turn_record: TurnRecord = turn_record or _NO_RECORD
        self._human_speaker_label = human_speaker_label
        self._repo = repo
        # FR-4 sugar (§3): a directly-injected `llm=` wraps into a `StaticModelGateway`
        # — dependency injection for tests, never a configuration route. Keeps every
        # existing `WorkflowExecutor(..., llm=stub)` injection working unmodified.
        self._models = models or StaticModelGateway(llm=llm)
        self._guard_judge = guard_judge
        self._tools = tool_registry
        self._tracer = tracer or _NULL_TRACER
        self.step_budget = step_budget
        self._id = id_gen
        self._raw_clock = clock
        self._ts_lock = threading.Lock()
        self._last_ts = 0

    def _clock(self) -> int:
        """Monotonic per-executor ms clock — StepRun/trace `startedAt` ties are
        impossible at source, so `NEXT` order coincides with `startedAt` (§12.8)."""
        with self._ts_lock:
            ts = max(self._raw_clock(), self._last_ts + 1)
            self._last_ts = ts
            return ts

    # ── public entry points ──────────────────────────────────────────────────

    def run(self, ctx: CallContext, *, run_id: str) -> str:
        """Drive a freshly-started run from its current `AT_STEP` to a stopping
        point. Returns the terminal status (`waiting` / `done` / `failed`). Raises
        `WorkflowRunNotFoundError` when the run does not exist."""
        run = self._repo.get_run(ctx.ws, run_id=run_id)
        if run is None:
            raise WorkflowRunNotFoundError(run_id)
        return self._drive(ctx, run)

    def resume(
        self, ctx: CallContext, *, run_id: str, run_ctx_json: str | None = None,
        ctx_version: int | None = None,
    ) -> str | None:
        """Resume a parked (`waiting`) run on a human reply. The `waiting→running`
        CAS is single-flight (§12.4): if it does not apply (the run is not waiting,
        or a concurrent reply already resumed it), returns `None` without driving.
        Otherwise drives the loop and returns the terminal status.

        `run_ctx_json` (K-024 **D-F**) carries a FULL merged run ctx to be written
        **inside** the CAS (§12.13) instead of the plain flip (§12.4) — so only the
        CAS winner's ctx is ever persisted and a loser writes neither the flip nor
        the ctx. Omitted ⇒ the chat/trigger path, unchanged apart from §12.4's
        `ctxVersion` bump (K-097). The post-CAS `get_run` below is what makes the just-written ctx the
        one `_drive_loop` loads.

        `ctx_version` (K-097) is required with `run_ctx_json`: the `ctxVersion` read
        together with the ctx the caller merged onto. A version miss is a refused
        CAS like a status miss (`None`, nothing written). Checked with `is None`,
        never falsiness — 0 is the normal first value."""
        if run_ctx_json is not None and ctx_version is None:
            raise ValueError(
                "resume with run_ctx_json requires the ctx_version read with that ctx"
            )
        cas = (
            self._repo.resume_run(ctx.ws, run_id=run_id)
            if run_ctx_json is None
            else self._repo.resume_run_with_ctx(
                ctx.ws, run_id=run_id, ctx=run_ctx_json, ctx_version=ctx_version,
            )
        )
        if cas is None:
            return None
        run = self._repo.get_run(ctx.ws, run_id=run_id)
        if run is None:  # pragma: no cover — resumed then vanished (TOCTOU tripwire)
            raise WorkflowRunNotFoundError(run_id)
        return self._drive(ctx, run)

    # ── the §2.1 loop ──────────────────────────────────────────────────────────

    def _drive(self, ctx: CallContext, run: dict[str, Any]) -> str:
        """Drive `run` to a stopping point, converting any fault into a defined terminal
        (M-1). The §2.1 loop lives in `_drive_loop`; this wrapper is the top-level fault
        net so a mid-drive exception can never leave a `running` zombie:

          * `HumanHandoffSignal` (a granted `human_handoff` tool, §2.4) → **suspend** the
            run pending a human (reusing the intake suspend/resume mechanics), return
            `waiting`. Caught **before** the generic net (it is an `Exception` subclass);
            defensive — the triage proof grants no `human_handoff`.
          * any other exception → **fail, don't zombie.** This net is for *engine* faults:
            a **tool-level** failure (a `ServiceError` — the model's arguments rejected by
            the domain) is absorbed at the node as a re-prompt (`_handle_tool_call`) and
            never reaches here, so one bad tool argument cannot end a run. Stamp `fail_run`
            with a diagnostic
            `ctx` note (the `_fail_budget` shape) then **re-raise**. Where that re-raise
            lands depends on the caller: `resume_workflow_run` and the K-014 chat loop let
            it propagate to `background._safe_run_workflow`'s isolation, which logs the stack;
            `start_workflow_run`/`submit_workflow_input` intercept it in
            `services._drive_or_fault` (K-024 D-G) and convert it into a `failed`
            envelope — that catch logs the stack itself, so a drive fault is never
            silent on either route. The run ends `failed` with `AT_STEP` cleared —
            resumable-never, but no longer a permanent `running` orphan (m-3's named
            `WorkflowConfigError` and the M7 `NotImplementedError` reach this net)."""
        run_id = run["runId"]
        run_ctx = _load_json_obj(run["ctx"])
        # K-042 §4.10 (B-1 fix): stamp the workspace onto the `run` dict, OUTSIDE the
        # SHA-locked `_drive_loop` boundary, so the `guard` kind's resolution point
        # (which has no `CallContext` of its own — `evaluate_guard`'s `ctx` is the run
        # ctx dict) can still reach `ws` without any signature change inside the lock.
        # `run` is a fresh per-drive dict (never shared — `run()`/`resume()` each build
        # it from `get_run` immediately before calling `_drive`), so mutating it here is
        # safe under the anyio threadpool / mcp.py daemon threads. Never stored on
        # `self` — the executor is a process-wide singleton.
        run["ws"] = ctx.ws
        # K-042 §2.6 (`-graph.md`, L2-3/FR-16/FR-17): one per-drive read of the
        # workspace's model overrides, also OUTSIDE the lock, alongside `run["ws"]`
        # above — never per resolution, never on `self` (same per-drive-dict carrier
        # §4.10 established for `ws`). `read_model_overrides` is a single cheap
        # `RO_QUERY` (`-graph.md` §2.5, ~0.008ms); reading it once here and passing it
        # as `overrides=` at every resolution point inside this drive (`step`, `guard`)
        # avoids a repeat graph round trip per LLM call and gives the override a
        # stable value for the whole drive.
        run["modelOverrides"] = self._repo.read_model_overrides(ctx.ws)
        try:
            with _without_the_providers_text():     # a guard asks a model too
                return self._drive_loop(ctx, run)
        except HumanHandoffSignal:
            self._repo.suspend_run(
                ctx.ws, run_id=run_id, thread_id=run_ctx.get("threadId", "")
            )
            return "waiting"
        except Exception as exc:
            self._fail_with_note(ctx, run_id, run_ctx, f"unexpected: {exc!r}")
            raise

    def _drive_loop(self, ctx: CallContext, run: dict[str, Any]) -> str:
        snap = self._repo.get_snapshot(
            ctx.ws, key=run["defKey"], version=run["defVersion"]
        )
        if snap is None:  # pragma: no cover — run without its snapshot (tripwire)
            raise WorkflowRunNotFoundError(f"snapshot for run {run['runId']!r} missing")

        steps_by_key = {s["key"]: s for s in snap["steps"]}
        outgoing: dict[str, list[dict[str, Any]]] = {}
        for tr in snap["transitions"]:
            outgoing.setdefault(tr["from"], []).append(tr)

        run_id = run["runId"]
        max_steps = run["maxSteps"]
        run_ctx = _load_json_obj(run["ctx"])
        tracer = self._tracer if run["trace"] else _NULL_TRACER
        current_key = run["atStepKey"]
        if current_key is None:  # already terminal — nothing to drive
            return run["status"]

        while True:
            step = steps_by_key[current_key]
            config = _load_json_obj(step["config"])
            result = self._execute_step(ctx, run, step, config, run_ctx)
            decision = self._select_transition(
                outgoing.get(current_key, []), run, run_ctx, result
            )
            firing = decision.firing
            to_key = firing["to"] if firing is not None else current_key

            rec = self._record(ctx, run, current_key, to_key, result)
            self._trace_step(ctx, tracer, rec["stepRunId"], result, decision)
            self._link_emissions(
                ctx, rec["stepRunId"], result.emissions,
                tools_used=sorted(result.toolsUsed),
            )

            if firing is not None:
                # OUTCOME A — a guard fired: advance, then enforce the budget
                if rec["stepCount"] > max_steps:
                    return self._fail_budget(ctx, run_id, run_ctx)
                current_key = to_key
                continue

            if config.get("waitsForHuman"):
                # OUTCOME B — suspend (guaranteed human-unblockable, §2.4). No budget
                # check here by design: the intake loop is human-paced, bounded by the
                # DS clarifying-round ceiling (a ctx-write follow-up), NOT `maxSteps` —
                # a parked run cannot self-drive (plan §7, closing review m-1).
                self._repo.suspend_run(
                    ctx.ws, run_id=run_id, thread_id=run_ctx.get("threadId", "")
                )
                return "waiting"

            if outgoing.get(current_key):
                # OUTCOME C — re-loop (a legitimate self-loop), bounded by the budget
                if rec["stepCount"] > max_steps:
                    return self._fail_budget(ctx, run_id, run_ctx)
                continue

            # OUTCOME C — terminal (no outgoing transitions): done
            self._repo.complete_run(ctx.ws, run_id=run_id, ended_at=self._clock())
            return "done"

    # ── seams ──────────────────────────────────────────────────────────────────

    def _execute_step(
        self, ctx: CallContext, run: dict[str, Any], step: dict[str, Any],
        config: dict[str, Any], run_ctx: dict[str, Any],
    ) -> StepResult:
        """Execute one step and return its `(output, on)`.

        Dispatches on `Step.type` (§2.3, `m3-process-flow.md` §3.3 / D-E). Four types are
        executed today; the rest are an explicit, named seam:

          * `agent` **with a wired LLM** → the bounded, tool-scoped agent loop
            (`_run_agent_node`, U8).
          * `agent` **without an LLM** → the deterministic empty stub. This is
            **deliberate, not a fall-through accident** (plan F-3): it is the affordance
            the offline loop-engine tests are built on — guard-based branching
            (`_select_transition`) drives the whole §2.1 loop with no network, so an
            empty result still exercises advance / suspend / re-loop / terminate. Never
            "tidy" it into a raise.
          * `decision` / `human` / `wait` → the pure typed handlers below (K-024 U2).
            They have **no side effect**: their whole job is to produce an auditable
            `StepResult` describing what the step is (or is waiting for). All branching
            stays in the outgoing guards.
          * `prompt` / `tool` / `message` and any unknown type → `NotImplementedError`,
            the documented typed-handler seam (D-E). It reaches the M-1 fault net in
            `_drive`, which stamps `fail_run` with the message and re-raises — a named
            terminal, never a silent no-op that "succeeds" doing nothing.
        """
        step_type = step.get("type")
        if step_type == "agent":
            if not self._models.has_chat():
                return StepResult(output="", on="done")
            return self._run_agent_node(ctx, run, step, config, run_ctx)
        if step_type == "decision":
            return self._run_decision_node(step, config)
        if step_type == "human":
            return self._run_human_node(step, config)
        if step_type == "wait":
            return self._run_wait_node(step, config)
        raise NotImplementedError(
            f"step type {step_type!r} is not implemented in this cut "
            f"(typed-handler seam); see docs/plans/m3-process-flow.md §D-E"
        )

    # ── typed step handlers (K-024 U2 — pure, side-effect-free) ────────────────

    @staticmethod
    def _run_decision_node(
        step: dict[str, Any], config: dict[str, Any]
    ) -> StepResult:
        """A `decision` node: a pure branch point. It computes nothing — its semantics
        live entirely in its outgoing guards, and with **zero** outgoing transitions it is
        a terminal outcome node (the run completes `done` there, OUTCOME C).

        The envelope key is `node`, **not** `decision` (plan n-1): `decision` is already
        the name of an approval *value* in `ctx` (`ctx.decision`), and a guard path reading
        `output.decision` would then mean something quite different from `ctx.decision`.
        """
        return StepResult(
            output=_dumps({"node": {"step": step["key"]}}),
            on="done",
            trace=[("node_note", "decision node — branching in guards")],
        )

    @staticmethod
    def _run_human_node(step: dict[str, Any], config: dict[str, Any]) -> StepResult:
        """A `human` node: park until a person supplies the declared fields.

        The park itself is the existing OUTCOME B (`config.waitsForHuman` + no firing
        guard) — this handler only *describes* the wait. Because the envelope lands on the
        `StepRun.output`, `GET /workflow-runs/{id}/step-runs` tells a client exactly what
        the run is waiting for with no new query. `on` stays `"done"`: `on` is vestigial
        (plan F-1) and inventing an `"await"` value for a dead field would be inconsistent.
        """
        return StepResult(
            output=_dumps({"awaiting": {
                "kind": "human",
                "prompt": config.get("prompt", ""),
                "assignee": config.get("assignee", ""),
                "fields": _str_list(config.get("fields")),
            }}),
            on="done",
        )

    @staticmethod
    def _run_wait_node(step: dict[str, Any], config: dict[str, Any]) -> StepResult:
        """A `wait` node: park until an external actor signals back (D-C).

        **Signal-driven by default** — mechanically identical to `human` (plan m-7):
        same park, same publish invariant, same input path, same guard mechanism. The
        only difference is the `awaiting.kind` string, which exists so a client
        renders the right prompt. This node itself stays pure and unaware of time —
        a step may **additionally** declare `config.waitForSeconds`/`waitUntil`
        (K-028, shipped) to also become releasable by an elapsed-time sweep
        (`Services.sweep_due_workflow_runs`); that mechanism lives entirely outside
        this handler and outside `_drive_loop`, resuming via the same guarded CAS an
        external signal already uses (`docs/plans/workflow-timers.md`).
        """
        return StepResult(
            output=_dumps({"awaiting": {
                "kind": "signal",
                "signal": config.get("signal", ""),
            }}),
            on="done",
        )

    def _run_agent_node(
        self, ctx: CallContext, run: dict[str, Any], step: dict[str, Any],
        config: dict[str, Any], run_ctx: dict[str, Any],
    ) -> StepResult:
        """One turn of an `agent` node: the loop (`_agent_loop`) inside its policy and its
        recording, if the executor has them.

        The policy's `finish` runs however the turn ends. After an error it runs first and the
        error is passed on then, so that what was already changed is told, also when the error
        came from posting what `finish` gave; a second error meanwhile is logged and never
        replaces the first."""
        thread_msgs, window_cut = self._read_window(ctx, run_ctx)
        turn = _Turn(policy=self._turn_policy, window_cut=window_cut)
        visitors = [m for m in thread_msgs if m.get("role") != "assistant"]
        asked = visitors[-1] if visitors else {}
        with self._turn_record.turn(
            turn_id=uuid.uuid4().hex, thread_id=run_ctx.get("threadId"),
            message_id=asked.get("msgId"),
        ):
            failure: str | None = None
            started = False
            try:
                if turn.policy is not None:
                    turn.state = turn.policy.start(
                        ctx, run_ctx, thread_msgs, window_cut=window_cut,
                    )
                started = True
                self._record_state(turn, "turn_start", visitorMessage=asked.get("text"))
                return self._agent_loop(ctx, run, step, config, run_ctx, thread_msgs, turn)
            except Exception as exc:
                failure = _failure_text(exc)
                if not started:
                    self._record_state(None, "turn_start", visitorMessage=asked.get("text"))
                elif turn.policy is not None:
                    for _ in range(_FINISH_TRIES):
                        if turn.finished:
                            break
                        try:
                            self._finish_turn(ctx, run, turn, [], failed=True)
                        except Exception:  # noqa: BLE001 — the first error is the one to pass on
                            _log.exception("the end of a failed turn failed too")
                raise
            finally:
                self._record_state(turn if started else None, "turn_end", failure=failure)

    def _record_state(self, turn: _Turn | None, line: str, **values: Any) -> None:
        """Record `line` with cart, orders and address as they are now; `None` for each when
        there is no policy to ask, or when they cannot be read."""
        if not self._record_turns:
            return
        state: dict[str, Any] = {"cart": None, "orders": None, "address": None}
        if turn is not None and turn.policy is not None:
            try:
                state = turn.policy.snapshot(turn.state)
            except Exception:  # noqa: BLE001 — recording never fails a turn
                _log.exception("the state for %s could not be read", line)
        self._turn_record.write(line, **values, **state)

    def _finish_turn(
        self, ctx: CallContext, run: dict[str, Any], turn: _Turn, emissions: list[str], *,
        failed: bool = False,
    ) -> None:
        """Post what the policy says the turn still owes the visitor, if the step may post."""
        if turn.policy is None or not turn.may_post:
            return
        post = turn.policy.finish(turn.state, failed=failed)
        if post is not None:
            self._send_post(ctx, run, turn, post, {}, emissions)
        turn.finished = True        # not before: what raised above is made up for

    def _send_post(
        self, ctx: CallContext, run: dict[str, Any], turn: _Turn, post: Post,
        arguments: dict[str, Any], emissions: list[str],
    ) -> str:
        """Post `post` with the `post_message` tool. What is stored beside the text goes
        through `run`, which the model cannot write to."""
        stored = {} if post.shop_facts is None else {
            "shop_facts": post.shop_facts, "agent_text": post.agent_text}
        if post.agent_cart is not None:
            stored["agent_cart"] = post.agent_cart
        parts = {"postParts": stored} if stored else {}
        content = self._tools.dispatch(
            "post_message", {**arguments, "text": post.text}, ctx=ctx, run={**run, **parts},
        )
        before = len(emissions)
        self._buffer_emission(content, emissions)
        for msg_id in emissions[before:]:
            turn.policy.posted(turn.state, post, msg_id)
        return content

    def _agent_loop(
        self, ctx: CallContext, run: dict[str, Any], step: dict[str, Any],
        config: dict[str, Any], run_ctx: dict[str, Any], thread_msgs: list[dict[str, Any]],
        turn: _Turn,
    ) -> StepResult:
        """Run a `type:'agent'` node as a bounded, tool-scoped agent loop (§2.2 / Q3).

        Builds the message list (node `systemPrompt` + assembled context), offers the LLM
        **only** the node's scoped tool schemas (`config.tools`, the AC-6 author fence — an
        ungranted tool is never offered), and lets the model drive: on a tool call it
        validates the name against the granted set and the args against the tool schema, then
        dispatches via the injected `tool_registry`, feeds the result back, and loops —
        **bounded by `config.maxIterations`**. A final text ends the node with its `output`.

        **AC-6 (defensive):** a call naming an *ungranted* tool is rejected by the dispatcher
        (not merely un-offered) and a *malformed* call (missing required args) is refused —
        both surface an error back to the model as a bounded re-prompt, **never a dispatch**.
        A dispatched tool that **fails** on the model's arguments (a `ServiceError` — e.g. a
        hallucinated `@mention`) is the third case of the same rule: the error goes back to
        the model, it does not kill the run. Every one of those re-prompts costs an ordinary
        iteration, so the cycle is bounded by `maxIterations` like any other turn.
        On `maxIterations` exhaustion the node terminates gracefully with its best current
        text + a trace note; it does **not** hard-fail the run (only `maxSteps` does, §7).

        Every LLM prompt/response and tool call/result is collected into the returned
        `StepResult.trace` (emitted to the tracer once the StepRun exists — debug only).

        K-042 FR-4/FR-5: resolves the `step`-kind LLM client **once per node
        execution** (not per iteration) through the gateway — `config.get("model")`
        is the step's own model choice if it named one, else the kind default, else
        (L2-3) the workspace's hard-cap override beats either.

        K-042 Landing 2 (FR-8, `-graph.md` §1.5/§1.6): `resolvedModel`/`modelSource`/
        `modelFallback` are captured off each successful `chat()` call's `ChatResult`
        and **overwritten together every iteration** — the "last answering model wins"
        rule — so a mid-loop fallback re-engagement on a later iteration is what
        `StepResult` reports, not the first iteration's values. `modelSource` is
        derived from the **resolver's own** `Resolution.source` (`_MODEL_SOURCE_LABEL`),
        never from a local `config.get("model")` truthiness mirror — the U8 gate's
        finding: only `resolve()` knows whether a workspace override capped an
        explicit step choice (L2-3), and a local check has no way to observe that,
        especially when the override targets a *role* that itself falls back. Which
        rung won is fixed for the whole node execution (the client is resolved once,
        above), so it does not itself vary per iteration; it is still assigned inside
        the loop, alongside `resolvedModel`/`modelFallback`, so all three are read from
        one place after the loop exits rather than split across two code paths.
        `resolvedModel`/`modelFallback` stay `None` when the answering client never sets
        `ChatResult.model` (e.g. an offline test double) — a non-answer, not an unset
        default rung.

        **Engine-level must-post contract** (`docs/plans/must-post-engine-contract.md`):
        a node may declare `config.requiredTools`, a subset of `config.tools` that must
        be successfully dispatched at least once before the node ends its turn. This is
        checked at both of this method's own return points — the non-tool-call-text
        branch (after the K-039 implicit-`post_message`-dispatch fallback, unchanged, has
        had its chance) and the `maxIterations`-exhaustion fall-through — via
        `_missing_required_tools`. A violation never fails or parks the node (`on`/
        `output` are unaffected): it is always logged (`_log.warning`, unconditional, not
        tracer-gated) and, on a debug run, appended to `trace` as a `must_post_violation`
        entry. `satisfied` (a per-node-execution `set[str]`, threaded through both
        `_handle_tool_call` call sites below) tracks which granted tool names have
        actually reached a successful dispatch; `post_message`'s own satisfaction is read
        off the richer `emissions` list instead (see `_missing_required_tools`'s
        docstring for why).

        **With a turn policy** (`docs/plans/cyber-storefront.md` §3.6) its `schemas` are
        offered, its `context` joins the CONTEXT block, each message goes through its
        `compose`, and a rewrite it asks for continues the loop, also after an answer in plain
        text. Its `finish` runs at both return points, before the must-post check.
        """
        requested_model = config.get("model")
        llm, resolution = self._models.resolve_llm(
            "step", requested=requested_model, ws=ctx.ws,
            overrides=run.get("modelOverrides"),
        )
        model_source_rung = _MODEL_SOURCE_LABEL[resolution.source]
        # K-066: a per-node shallow copy of the drive's `run` for every tool dispatch
        # below, carrying this node's own `config.model` as `stepModel` (possibly
        # `None`), so a tool that makes its own `step`-kind call (`query_graph_data`)
        # resolves exactly as this node did (`docs/plans/salesperson-single-model.md`).
        # Never write into `run` itself: it is per-drive, and a value stamped there
        # would leak to every later node of the same drive.
        tool_run = {**run, "stepModel": requested_model}
        granted = list(config.get("tools", []))
        granted_set = set(granted)
        turn.may_post = "post_message" in granted_set
        offered = [self._tools.schema(name) for name in granted]
        required_by = {
            name: self._required_params(schema)
            for name, schema in zip(granted, offered)
        }
        if turn.policy is not None:
            offered = turn.policy.schemas(turn.state, offered)
        max_iter = int(config.get("maxIterations", DEFAULT_MAX_ITERATIONS))
        # `& granted_set` is defense-in-depth against a hand-crafted graph write that
        # bypasses `services._validate_def_spec`'s publish-time check — a required tool
        # name absent from the node's own granted set is silently dropped here, never
        # raised or falsely flagged as a violation (plan §3.2).
        required = set(_str_list(config.get("requiredTools", []))) & granted_set

        shown_ctx, own_shop_lines, notes = run_ctx, False, {}
        if turn.policy is not None:
            shown_ctx, own_shop_lines = {**run_ctx, **turn.policy.context(turn.state)}, True
            notes = turn.policy.notes(turn.state)
        messages = self._assemble_messages(
            config, shown_ctx, thread_msgs, human_speaker_label=self._human_speaker_label,
            own_shop_lines=own_shop_lines, notes=notes,
        )
        opening = next(m for m in messages if m["role"] != "system")
        request = {
            "messagesSent": len(thread_msgs),
            "firstMessageId": thread_msgs[0].get("msgId") if thread_msgs else None,
            "windowCut": turn.window_cut, "firstRole": opening["role"],
            "standIn": opening["content"] == NEUTRAL_USER_TURN,
        }
        trace: list[tuple[str, str]] = []
        emissions: list[str] = []
        satisfied: set[str] = set()
        # K-061 (`docs/reviews/salesperson-tool-reliability-ml.md` §12): which
        # write-mutating calls (tool name + full argument set) have already
        # succeeded earlier in THIS node execution's own tool loop — threaded
        # through `_handle_tool_call` so it can hold an exact same-turn repeat
        # rather than re-dispatching it.
        dispatched_writes: set[tuple[str, str]] = set()
        # K-058 under provenance grounding (K-078 D3): per write tool, the
        # normalized target IDs a grounding tool's successful result returned in
        # THIS node execution. A local, never state on `self`: the executor is a
        # process-wide singleton running turns concurrently, so anything on
        # `self` would carry grounding across turns and across customers.
        surfaced: dict[str, set[str]] = {tool: set() for tool in _WRITE_TARGET_ARG}
        last_text = ""
        resolved_model: str | None = None
        model_source: str | None = None
        model_fallback: bool | None = None

        for iteration in range(1, max_iter + 1):
            trace.append(
                ("llm_prompt", f"iter {iteration}/{max_iter}: {len(messages)} msgs, "
                               f"{len(offered)} tool(s)")
            )
            turn.can_retry = iteration < max_iter
            self._turn_record.write("request", **request)
            with _without_the_providers_text():
                result = llm.chat(messages, offered)
            trace.append(("llm_response", _describe_result(result)))
            if result.text:
                last_text = result.text
            if result.model is not None:
                resolved_model = result.model
                model_source = model_source_rung
                model_fallback = result.fallback

            if not result.is_tool_call:
                if ("post_message" in granted_set and result.text and not emissions
                        and not turn.kept_back):
                    # K-039 / mention-reply-delivery RCA #1 (immediate mitigation): the
                    # node was granted post_message but the turn ended without calling
                    # it — either plain prose, or a "recovery" after an earlier call's
                    # args were rejected (both funnel through this same branch). Treat
                    # "granted but not called" as an implicit call rather than a silent
                    # discard: dispatch it via the same validated path a real call would
                    # take (AC-6 checks are moot here since the tool is already granted,
                    # but reusing `_handle_tool_call` also traces + buffers the emission
                    # for the normal post-record PRODUCED link). A dispatch failure is
                    # absorbed the same way a real one would be (re-prompting is moot —
                    # this is the node's last turn — so the node still ends gracefully
                    # with its original text, just without a posted message).
                    #
                    # `not emissions` guards against a double-post: if the node already
                    # posted successfully on an earlier turn in this same loop (emissions
                    # is non-empty), a later plain-text turn is the model narrating that
                    # it's done, not a second answer to deliver. The same after a message
                    # that the turn policy kept back: the policy answers in `finish`.
                    implicit_call = ToolCall(
                        id="implicit_post_message", name="post_message",
                        arguments={"text": result.text},
                    )
                    trace.append((
                        "node_note",
                        "model ended without calling granted post_message; dispatching "
                        "it implicitly as a fallback (K-039)",
                    ))
                    self._handle_tool_call(
                        implicit_call, granted_set, required_by, ctx, tool_run, step,
                        trace, emissions, satisfied, dispatched_writes, surfaced, turn,
                    )
                    if turn.rewrite is not None:
                        messages += [
                            {"role": "assistant", "content": result.text},
                            {"role": "user", "content": turn.rewrite},
                        ]
                        turn.rewrite = None
                        continue
                if result.text and turn.kept_back:
                    # These words are not shown either, and the policy records them.
                    turn.policy.compose(turn.state, {"text": result.text}, can_retry=False)
                self._finish_turn(ctx, tool_run, turn, emissions)
                missing = _missing_required_tools(required, satisfied, emissions)
                if missing:
                    self._note_must_post_violation(missing, run, step, trace)
                tools_used = frozenset(satisfied) - {"post_message"}
                domain_tools = granted_set - {"post_message"}
                if (domain_tools and not (satisfied & domain_tools)
                        and _looks_fact_bearing(result.text or "")):
                    self._note_possible_fabrication(result.text or "", run, step, trace)
                return StepResult(output=result.text or "", on="done",
                                  trace=trace, emissions=emissions,
                                  thread=thread_msgs, resolvedModel=resolved_model,
                                  modelSource=model_source,
                                  modelFallback=model_fallback,
                                  toolsUsed=tools_used)

            messages.append(_assistant_turn(result))
            for call in result.tool_calls:
                content = self._handle_tool_call(
                    call, granted_set, required_by, ctx, tool_run, step, trace,
                    emissions, satisfied, dispatched_writes, surfaced, turn,
                )
                turn.rewrite = None     # the tool result has told the model
                messages.append(
                    {"role": "tool", "tool_call_id": call.id, "content": content}
                )

        # maxIterations exhausted — graceful termination (§7, DS Q4): best text + note.
        trace.append(
            ("node_note", f"max iterations ({max_iter}) reached; terminating node "
                          f"with best current text")
        )
        self._finish_turn(ctx, tool_run, turn, emissions)
        missing = _missing_required_tools(required, satisfied, emissions)
        if missing:
            self._note_must_post_violation(missing, run, step, trace)
        tools_used = frozenset(satisfied) - {"post_message"}
        domain_tools = granted_set - {"post_message"}
        if (domain_tools and not (satisfied & domain_tools)
                and _looks_fact_bearing(last_text)):
            self._note_possible_fabrication(last_text, run, step, trace)
        return StepResult(output=last_text, on="done", trace=trace,
                          emissions=emissions, thread=thread_msgs,
                          resolvedModel=resolved_model, modelSource=model_source,
                          modelFallback=model_fallback, toolsUsed=tools_used)

    def _handle_tool_call(
        self, call: Any, granted_set: set[str],
        required_by: dict[str, list[str]], ctx: CallContext, run: dict[str, Any],
        step: dict[str, Any], trace: list[tuple[str, str]], emissions: list[str],
        satisfied: set[str], dispatched_writes: set[tuple[str, str]],
        surfaced: dict[str, set[str]], turn: _Turn,
    ) -> str:
        """Validate + dispatch one tool call; return the message content fed back to the
        model. Enforces AC-6 (ungranted → reject) and arg-schema validity (malformed →
        refuse) — both a bounded re-prompt, never a dispatch. A *dispatched* tool that fails
        with a **model-correctable** `ServiceError` (`MODEL_CORRECTABLE_TOOL_ERRORS` — the
        domain rejecting the model's own arguments) takes that same re-prompt path; every
        other `ServiceError` (a misconfigured actor, a missing thread/channel), an engine
        fault, and `HumanHandoffSignal` propagate — D16, see the `except` below. Every failed
        dispatch is logged unconditionally, tracer or not. A dispatch that posts a
        message (a `"posted"` key in the returned JSON envelope) has its msgId buffered
        onto `emissions` for post-record PRODUCED linking (Option B, K-023).

        K-058 (`docs/reviews/salesperson-tool-reliability-ml.md` §9.4), grounded on
        provenance since K-078 (`docs/plans/salesperson-cart-product-id.md` D3):
        immediately before dispatch, a write-mutating call named in `_WRITE_TARGET_ARG` is
        held (never dispatched) unless `normalize_product_id` of its target argument is in
        `surfaced[call.name]` — the IDs a tool in that write tool's `_GROUNDING_SOURCES`
        row returned on a **successful** dispatch earlier in this same node execution
        (`_collect_target_values`, run on the success path below). A missing-from-the-set,
        empty, non-string, hallucinated, translated-slug or previous-turn ID is held alike;
        there is **no fail-open** (the old text check failed open on an empty turn text —
        provenance has no missing-data case). The held result carries the conditional
        per-tool `_HELD_REASON`. This runs *after* the AC-6/malformed-arg checks (both
        structural) but *before* `self._tools.dispatch`, so a held call never reaches the
        tool at all. The guard is one decision deep, not a wall: a held re-fire passes if
        the model ignores the reason, looks the product up and retries (plan §8 R3,
        accepted).

        K-061 (`docs/reviews/salesperson-tool-reliability-ml.md` §12): immediately after
        the K-058 check (so it only ever sees a call whose target was surfaced this turn —
        K-058 already held everything else), a call named in
        `_WRITE_TARGET_ARG` is held when it is an **exact repeat** — same tool name, same
        RESOLVED argument set (`_resolve_dedup_arguments`, not the raw `call.arguments` —
        see its own docstring for why: §15.2's rep-20 loophole showed the raw JSON alone
        under-counts a repeat when a tool applies its own default INSIDE the wrapper,
        after the raw key would have been computed) — of a call that already
        **successfully dispatched** earlier in this same node execution's own
        multi-iteration loop (`dispatched_writes`, seeded only on the success path below,
        never on a held/rejected/failed one). This is a *same-turn* re-fire of the model's
        *own current-turn* successful write — structurally distinct from K-058's *off-turn*
        re-fire of a *previous* turn's completed write — so it is a second, independent
        guard, not a repurposing of K-058's. Keying on the full (resolved) argument set
        (not just the target) is deliberate: a customer who says "add 1 wireless mouse,
        then actually make that 2" in one message produces two `add_to_cart` calls for the
        same product with genuinely different `quantity` values, and both must still
        dispatch — resolving each tool's own default-collapse before hashing narrows the
        loophole without touching that carve-out.

        `satisfied` (`docs/plans/must-post-engine-contract.md` §3.2) is bookkeeping for the
        engine-level must-post contract: on the single success path that survives AC-6
        rejection, malformed-arg rejection, and an absorbed model-correctable
        `ServiceError` — i.e. a call that genuinely reached `self._tools.dispatch(...)` and
        returned without raising — `call.name` is added to it. `_run_agent_node` reads it
        (alongside `emissions`, for `post_message`'s richer signal) via
        `_missing_required_tools` to know which declared `config.requiredTools` were
        actually dispatched this node execution. A held call (K-058) never reaches this
        success path either, by design — it is exactly as "not dispatched" as a rejected
        or malformed one, and so it neither satisfies a required tool nor surfaces an ID
        into `surfaced`.

        **With a turn policy** (`TurnPolicy`), after all of the above: a `post_message` posts
        what the policy composes from its arguments, or returns the rewrite it asks for; any other
        call can be held by the policy, or get arguments from it in `run["serverArguments"]`,
        apart from the model's own. Each outcome is recorded (`_record_call`), except a
        composed message, whose texts the policy records itself."""
        if call.name not in granted_set:  # AC-6 defensive rejection
            trace.append(("tool_call", f"REJECTED ungranted tool {call.name!r} (AC-6)"))
            return self._record_call(call, "refused", (
                f"error: tool {call.name!r} is not granted to this node "
                f"and was not run; use only your available tools"))
        missing = [p for p in required_by.get(call.name, []) if p not in call.arguments]
        if missing:
            trace.append(("tool_call", f"INVALID {call.name}: missing {missing}"))
            return self._record_call(call, "refused", (
                f"error: call to {call.name} is missing required argument(s) "
                f"{missing}; fix the arguments and retry"))
        target_arg = _WRITE_TARGET_ARG.get(call.name)
        dispatch_key: tuple[str, str] | None = None
        if target_arg:
            target_value = call.arguments.get(target_arg)
            if normalize_product_id(target_value) not in surfaced[call.name]:
                trace.append((
                    "tool_call",
                    f"HELD {call.name}({_short(call.arguments)}) — {target_arg} not "
                    f"returned by a grounding tool this turn (K-058)",
                ))
                self._note_off_turn_write_held(call.name, target_value, run, step, trace)
                return self._hold_call(
                    call, _HELD_REASON[call.name].format(value=repr(target_value)))
            dispatch_key = (
                call.name,
                _dumps(_resolve_dedup_arguments(call.name, call.arguments)),
            )
            if dispatch_key in dispatched_writes:
                trace.append((
                    "tool_call",
                    f"HELD {call.name}({_short(call.arguments)}) — already successfully "
                    f"dispatched this turn (K-061)",
                ))
                self._note_same_turn_write_held(call.name, call.arguments, run, step, trace)
                return self._hold_call(
                    call,
                    f"a call to {call.name} with these exact arguments "
                    f"({_short(call.arguments)}) already succeeded earlier in this "
                    f"same turn; it was not run again — this exact request was "
                    f"already completed, no need to repeat it",
                )
        post: Post | None = None
        if turn.policy is not None and call.name == "post_message":
            composed = turn.policy.compose(
                turn.state, call.arguments, can_retry=turn.can_retry)
            if isinstance(composed, Retry):
                trace.append(("tool_call", f"REWRITE asked: {_short(composed.message)}"))
                turn.rewrite = composed.message
                return composed.message
            if composed is None:
                turn.kept_back = True
                trace.append(("tool_call", "NOT POSTED: the turn policy answers at the end"))
                return ("not posted: the shop answers the customer itself when you end your "
                        "turn; end your turn now")
            post = composed
        elif turn.policy is not None:
            decision = turn.policy.before_call(turn.state, call)
            if isinstance(decision, Hold):
                trace.append((
                    "tool_call", f"HELD {call.name}({_short(call.arguments)}) — turn policy"))
                return self._hold_call(call, decision.reason, code=decision.code)
            if decision is not None:
                run = {**run, "serverArguments": decision}
        trace.append(("tool_call", f"{call.name}({_short(call.arguments)})"))
        try:
            if post is not None:
                out = self._send_post(ctx, run, turn, post, call.arguments, emissions)
                trace.append(("tool_result", _short(out)))
                satisfied.add(call.name)
                return out
            with _without_the_providers_text():
                out = self._tools.dispatch(call.name, call.arguments, ctx=ctx, run=run)
        except ServiceError as exc:
            # D16 (`m3-executor.md` §2.2) — **log always, absorb only what the model can
            # fix.** Every failed dispatch is logged unconditionally here: the trace is not a
            # substitute, because `_trace_step` uses `_NULL_TRACER` unless `run["trace"]` is
            # set, so on a normal run the trace record never leaves the process.
            #
            # Then the split. A `ServiceError` in `MODEL_CORRECTABLE_TOOL_ERRORS` is a bad
            # *argument* the model chose (an unresolvable mention, a malformed search query),
            # exactly like the ungranted/malformed cases above, so it takes the same bounded
            # re-prompt: hand the error back and let the model correct itself. Everything
            # else is **not** the model's to fix — `UnknownActorError` comes from the
            # deployment's agent id, `ThreadNotFoundError`/`ChannelNotFoundError` from the
            # run's own `ctx` — and re-prompting on those would burn `maxIterations` and let
            # the run reach `done` having posted nothing (the AC-4 failure signature). Those
            # propagate to the M-1 fault net in `_drive` → `fail_run`, loudly. The allowlist
            # is deliberate: a `ServiceError` subclass added later fails loud by default.
            #
            # This is still deliberately NOT a blanket `except Exception`:
            #   * an engine fault (a driver/`Repository`/programming error) is never caught
            #     here at all — telling a model to "retry" a broken database would burn the
            #     budget and hide a real bug; and
            #   * `HumanHandoffSignal` is **control flow** raised *through* `dispatch`
            #     (§2.4) and must reach `_drive`'s suspend path — swallowing it here would
            #     silently break the handoff contract.
            # The re-prompt is bounded by `maxIterations` like any other turn (§7): a model
            # that keeps failing exhausts the node gracefully, it never spins.
            _log.warning("tool %s failed: %r", call.name, exc)
            if not isinstance(exc, MODEL_CORRECTABLE_TOOL_ERRORS):
                self._record_call(call, "refused", None, reason=repr(exc))
                raise
            trace.append(("tool_result", f"ERROR: {type(exc).__name__}: {exc}"))
            return self._record_call(call, "refused", (
                f"error: {call.name} failed: {type(exc).__name__}: {exc}; "
                f"fix the arguments and retry, or continue without this tool"))
        except Exception as exc:
            self._record_call(call, "refused", None, reason=_failure_text(exc))
            raise
        trace.append(("tool_result", _short(out)))
        satisfied.add(call.name)
        if dispatch_key is not None:
            dispatched_writes.add(dispatch_key)
        content = out if isinstance(out, str) else str(out)
        # K-058 provenance (K-078 D3): only a successful dispatch surfaces IDs.
        for write_tool, target in _WRITE_TARGET_ARG.items():
            if call.name in _GROUNDING_SOURCES[write_tool]:
                surfaced[write_tool] |= _collect_target_values(content, target)
        self._buffer_emission(content, emissions)
        self._record_call(call, "done", content, reason=None)
        if turn.policy is not None:
            turn.policy.after_call(turn.state, call, content)
        return content

    def _hold_call(self, call: Any, reason: str, *, code: str | None = None) -> str:
        """Record a held call and return what the model is told: that it was held, and why."""
        return self._record_call(
            call, "held", json.dumps({"held": True, "reason": reason}), reason=code or reason)

    def _record_call(
        self, call: Any, status: str, result: str | None, *, reason: str | None = "",
    ) -> str | None:
        """Record a call that ended with `status`, and return its `result`, which is also the
        reason unless one is given."""
        self._turn_record.write(
            "tool", name=call.name, arguments=call.arguments, result=result, status=status,
            reason=result if reason == "" else reason,
        )
        return result

    @staticmethod
    def _buffer_emission(content: str, emissions: list[str]) -> None:
        """If a tool result is a `post_message` envelope (`{"posted": msgId, …}`), buffer
        the msgId for post-record PRODUCED linking. Non-post tools / non-JSON results are
        ignored — the executor owns audit linking, keeping the tool decoupled (Option B)."""
        obj = _load_json_obj(content)
        msg_id = obj.get("posted")
        if isinstance(msg_id, str) and msg_id:
            emissions.append(msg_id)

    @staticmethod
    def _note_must_post_violation(
        missing: set[str], run: dict[str, Any], step: dict[str, Any],
        trace: list[tuple[str, str]],
    ) -> None:
        """Make a must-post violation visible (`docs/plans/must-post-engine-contract.md`
        §3.3): **always** (regardless of debug-run status) log it via `_log.warning`,
        mirroring `_link_emissions`'s PRODUCED-gap warning — a diagnosable gap, logged,
        never raised, never blocking. On a debug run, also append a `must_post_violation`
        entry to `trace`, which `_trace_step` forwards to the tracer verbatim."""
        names = ", ".join(sorted(missing))
        _log.warning(
            "must-post violation: run %s step %s never dispatched required tool(s): %s",
            run.get("runId"), step.get("key"), names,
        )
        trace.append((
            "must_post_violation",
            f"required tool(s) never dispatched: {names}",
        ))

    @staticmethod
    def _note_possible_fabrication(
        text: str, run: dict[str, Any], step: dict[str, Any],
        trace: list[tuple[str, str]],
    ) -> None:
        """K-056 observability signal (`docs/reviews/salesperson-tool-reliability-ml.md`
        §4.1/§5): make a *possible* fabrication visible — a fact-bearing answer this node
        gave without dispatching any of its own granted domain tools this execution. Same
        posture as `_note_must_post_violation`: **always** logged (never gated on debug/
        trace-run status — the point is to catch this on a normal run, not just a debug
        one), plus a `possible_fabrication` trace entry `_trace_step` forwards verbatim on
        a debug run. Advisory only — never raised, never blocks the run; the model may
        genuinely have answered from a prior turn's still-valid tool result."""
        _log.warning(
            "possible fabrication: run %s step %s answered with what looks like a "
            "fact-bearing claim but dispatched none of its granted tools this turn: %s",
            run.get("runId"), step.get("key"), _short(text),
        )
        trace.append((
            "possible_fabrication",
            f"fact-bearing answer with no granted tool dispatched: {_short(text)}",
        ))

    @staticmethod
    def _note_off_turn_write_held(
        tool_name: str, target_value: Any, run: dict[str, Any], step: dict[str, Any],
        trace: list[tuple[str, str]],
    ) -> None:
        """K-058 observability signal (`docs/reviews/salesperson-tool-reliability-ml.md`
        §9.2/§9.4): make a *held* off-turn write visible — a write-mutating call whose own
        target ID no grounding tool returned in this node execution (K-078 provenance,
        `_GROUNDING_SOURCES`), so it was never dispatched. The name, the
        `off_turn_write_held` trace kind and the `off-turn write held` WARNING prefix are
        kept for continuity with the U3/K-058 log analyses; only the suffix changed.
        Deliberately a **distinct** signal from `_note_possible_fabrication`, not a reuse
        of it: that one means "a fact-bearing reply with no grounding tool dispatched at
        all" (a K-056-class concern), and this one means "a real, otherwise-well-formed
        write was about to run on an ID this turn never surfaced" (the K-058-class concern,
        ml note §9.3; overloading the K-056 signal would blur
        two failure classes with different causes and different fixes). Same posture as
        both siblings: **always** logged (never gated on debug/trace-run status), plus an
        `off_turn_write_held` trace entry `_trace_step` forwards verbatim on a debug run.
        Never raised, never blocks the run — the call is simply not dispatched, exactly
        like a rejected or malformed one."""
        _log.warning(
            "off-turn write held: run %s step %s did not dispatch %s(%s=%r) — target "
            "not returned by a grounding tool this turn",
            run.get("runId"), step.get("key"), tool_name,
            _WRITE_TARGET_ARG.get(tool_name, "target"), target_value,
        )
        trace.append((
            "off_turn_write_held",
            f"{tool_name}({_WRITE_TARGET_ARG.get(tool_name, 'target')}={target_value!r}) "
            f"held — not returned by a grounding tool this turn",
        ))

    @staticmethod
    def _note_same_turn_write_held(
        tool_name: str, arguments: dict[str, Any], run: dict[str, Any],
        step: dict[str, Any], trace: list[tuple[str, str]],
    ) -> None:
        """K-061 observability signal (`docs/reviews/salesperson-tool-reliability-ml.md`
        §12): make a *same-turn* held write visible — an exact repeat (same tool name,
        same full argument set) of a call that already succeeded earlier in this same
        node execution's own multi-iteration loop. Deliberately a **distinct** signal from
        `_note_off_turn_write_held`, not a reuse of it: that one means "no grounding tool
        returned the target this turn" (an off-turn re-fire of a *previous* turn's
        already-completed write, K-058); this one means "the target genuinely WAS surfaced
        this turn — the model re-issued its own already-completed *current*-turn write"
        (K-061), a different mechanism with a different fix —
        overloading K-058's signal would blur two failure classes together the same way
        `_note_possible_fabrication` and `_note_off_turn_write_held` are deliberately kept
        apart. Same posture as both siblings: **always** logged (never gated on debug/
        trace-run status), plus a `same_turn_write_held` trace entry `_trace_step`
        forwards verbatim on a debug run. Never raised, never blocks the run — the call is
        simply not re-dispatched, exactly like a rejected, malformed, or off-turn-held
        one."""
        _log.warning(
            "same-turn write held: run %s step %s did not re-dispatch %s(%s) — an "
            "identical call already succeeded earlier in this same turn",
            run.get("runId"), step.get("key"), tool_name, _short(arguments),
        )
        trace.append((
            "same_turn_write_held",
            f"{tool_name}({_short(arguments)}) held — already successfully dispatched "
            f"this turn",
        ))

    def _read_thread_context(
        self, ctx: CallContext, run_ctx: dict[str, Any]
    ) -> list[dict[str, Any]]:
        """The messages of `_read_window`."""
        return self._read_window(ctx, run_ctx)[0]

    def _read_window(
        self, ctx: CallContext, run_ctx: dict[str, Any]
    ) -> tuple[list[dict[str, Any]], bool]:
        """Fetch the recent thread transcript for the agent node (U11.3, AC-2 prereq).

        The intake node must see the human's replies to judge "enough info" — so the
        node reads the thread via the **service layer** (layering: the executor holds
        `self._services`, holds no Cypher). `read_thread` (QUERIES §4) is **thread-scoped**
        via `HEAD`/`NEXT*0..` — the workspace-wide channel caveat (K-015) does NOT apply.
        Absent `threadId` (offline unit tests) or no wired services → no read, so the
        network-free stub path is preserved. The window is capped app-side so a long
        thread cannot blow the prompt (RAM/latency hygiene, rule 6).

        When the cut would fall on an agent message, the window starts one message earlier,
        so a reply keeps the message it answers and the conversation opens on that user turn.
        It is therefore at most one message longer than the window (the constructor's
        `thread_window`, else `THREAD_CONTEXT_WINDOW`). If the earlier message
        is the agent's too, or the thread itself opens on one, the window still opens on an
        agent message, which `_assemble_messages` covers. The second value says whether
        older messages were left out."""
        thread_id = run_ctx.get("threadId")
        if not thread_id or self._services is None:
            return [], False
        msgs = self._services.read_thread(ctx, thread_id=thread_id)
        window = THREAD_CONTEXT_WINDOW if self._thread_window is None else self._thread_window
        start = max(0, len(msgs) - window)
        if start and msgs[start].get("role") == "assistant":
            start -= 1
        return msgs[start:], start > 0

    @staticmethod
    def _assemble_messages(
        config: dict[str, Any], run_ctx: dict[str, Any],
        thread_msgs: list[dict[str, Any]], *, human_speaker_label: str | None = None,
        own_shop_lines: bool = False, notes: dict[str, str] | None = None,
    ) -> list[dict[str, Any]]:
        """Build the node's opening message list (§2.2): the node `systemPrompt`, then the
        recent thread turns as conversation messages (role-mapped, each `"{speaker}:
        {text}"` so the model sees who spoke), then a compact `CONTEXT` block carrying the
        run's serialized state (the prior nodes' output). The speaker is the row's
        `displayName` (else `authorId`, else `"member"`); with `human_speaker_label` set
        (K-078 id2 D9, the storefront's `"Customer"`), every non-assistant row uses that
        label instead, and assistant rows keep their own name. Unset, the output is
        exactly what it was before the label existed. Thread turns come pre-capped by
        `_read_thread_context`; an empty list (offline stub path) leaves only system+CONTEXT.
        Every `user`/`assistant` append routes through `_append_turn` (K-048), which merges
        into the previous message instead of adding a new one whenever that would produce two
        consecutive same-role turns — a strict-alternation chat template hard-rejects that
        shape. This makes the function a no-op on an already-alternating thread (e.g. one
        ending in `assistant`) and collapses same-role runs (including the always-`user`
        CONTEXT block landing after a `user`-authored last turn) into one coalesced turn.

        The same template also requires the conversation to open on a `user` turn. When it would
        open on an `assistant` one (the thread's first message is the agent's, or the window
        starts inside a run of agent messages), `NEUTRAL_USER_TURN` goes in front, without a
        speaker label, and the agent's text is kept. A conversation that already opens on a
        `user` turn gets nothing added. The turn exists only in this list: never in the
        thread, nor in the window handed to the guards.

        **A reply stored in two parts** (`shopFacts`, `agentText`; only the storefront writes
        them, `docs/plans/cyber-storefront-ml.md` §7.2) is sent as two turns: the facts on
        the visitor's side behind `SHOP_LABEL`, then the agent's own words as its turn. An
        empty part sends nothing. A model continues what its own turns look like, so it must
        not find the shop's facts in them. With `own_shop_lines` a visitor's line that
        begins like the shop's gets the visitor's label, so nobody can write in its name.
        `notes` (`TurnPolicy.notes`) are such lines too, each before the message of its id.

        K-056 (`docs/reviews/salesperson-tool-reliability-ml.md` §4.1/§4.3) originally folded
        a `[verified via <tool>]` breadcrumb into a replayed `assistant` turn here, sourced
        from `Message.toolsUsed`. Reverted (`docs/reviews/salesperson-tool-reliability-impl.md`,
        MAJOR 1): live verification showed it didn't reduce fabrication and the model started
        imitating the breadcrumb's own surface text in fabricated replies with no tool ever
        called, which then replayed into the *next* turn's history as a self-authored false
        claim — a severity increase on the defect it was meant to mitigate. `Message.toolsUsed`
        remains a pure audit/logging property (see `StepResult.toolsUsed`); this function never
        reads it."""
        messages: list[dict[str, Any]] = []
        system = config.get("systemPrompt", "")
        if system:
            messages.append({"role": "system", "content": system})
        for m in thread_msgs:
            role = "assistant" if m.get("role") == "assistant" else "user"
            if human_speaker_label is not None and role != "assistant":
                speaker = human_speaker_label
            else:
                speaker = m.get("displayName") or m.get("authorId") or "member"
            text = m.get("text", "")
            if notes and m.get("msgId") in notes:
                _append_turn(messages, "user", notes[m["msgId"]])
            if role == "assistant" and m.get("shopFacts") is not None:
                if m["shopFacts"]:
                    _append_turn(messages, "user", f"{SHOP_LABEL}{m['shopFacts']}")
                if m.get("agentText"):
                    _append_turn(messages, role, f"{speaker}: {m['agentText']}")
                continue
            if own_shop_lines and role != "assistant":
                # The message's first line has its label already.
                own = f"{speaker}: "
                text = _VISITOR_SHOP_LINE.sub(lambda m: own if m.start() else "", text)
            _append_turn(messages, role, f"{speaker}: {text}")
        context = json.dumps(run_ctx, separators=(",", ":"), sort_keys=True)
        _append_turn(messages, "user", f"CONTEXT:\n{context}")
        opening = 1 if system else 0
        if messages[opening]["role"] == "assistant":
            messages.insert(opening, {"role": "user", "content": NEUTRAL_USER_TURN})
        return messages

    @staticmethod
    def _required_params(schema: Any) -> list[str]:
        """The `parameters.required` list from a tool's function schema (or `[]`)."""
        if not isinstance(schema, dict):
            return []
        fn = schema.get("function", schema)
        params = fn.get("parameters", {}) if isinstance(fn, dict) else {}
        req = params.get("required", []) if isinstance(params, dict) else []
        return list(req) if isinstance(req, list) else []

    def _select_transition(
        self, transitions: list[dict[str, Any]], run: dict[str, Any],
        run_ctx: dict[str, Any], result: StepResult,
    ) -> _TransitionDecision:
        """Evaluate a step's outgoing transition guards; the first firing wins.

        Conditional guards are evaluated before the unconditional (empty-string)
        default — the empty guard is **lowest priority** (§2.5), firing only when no
        conditional guard matches. Within each class, `TRANSITION.order` breaks ties.
        Each guard is resolved by `guards.evaluate_guard` (empty → unconditional;
        `{"kind":"llm"}` → the injected judge with the bias-to-suspend policy;
        `{"kind":"cmp"|"all"|"any"|"not"}` → the deterministic comparator; any other
        `kind` → `NotImplementedError`, the M7 seam). Every *judged* guard contributes a
        `guard_judgment` to the trace (§5, M-6) — LLM and `cmp`-family alike; the
        unconditional default judges nothing and so traces nothing.

        The traced label is the guard's own `text` when it has one (LLM guards) and
        `guards.render_label` otherwise: a `cmp` guard carries no `text`, and
        `_trace_step`'s `f"{label} -> …"` payload would otherwise open with a bare
        `" -> "` and name nothing.

        **`to` is a final, additive-only tie-break (K-034 defense-in-depth).** The
        K-034 gate makes duplicate outgoing transitions unreachable going forward
        through the sanctioned write path, but does not retroactively repair
        pre-existing corruption or a caller that bypasses `services.py` (both
        `Repository` primitives are non-validating by design). Without a tie-break,
        two transitions with equal `(guard == "", order)` sort equal and Python's
        stable sort just preserves FalkorDB's unpinned edge-retrieval order —
        `to` only breaks a tie that was previously undefined, so it changes
        nothing for the non-duplicate case.
        """
        ordered = sorted(
            transitions, key=lambda t: (t["guard"] == "", t["order"], t["to"])
        )
        judgments: list[tuple[dict[str, Any], str, GuardVerdict]] = []
        for tr in ordered:
            guard = tr["guard"]
            verdict = evaluate_guard(
                guard, ctx=run_ctx, run=run, step_output=result.output,
                thread=result.thread, judge=self._guard_judge,
            )
            parsed = _load_json_obj(guard)
            if parsed.get("kind") in TRACED_GUARD_KINDS:
                judgments.append(
                    (tr, parsed.get("text") or render_label(parsed), verdict)
                )
            if verdict.decision:
                return _TransitionDecision(firing=tr, judgments=judgments)
        return _TransitionDecision(firing=None, judgments=judgments)

    # ── write helpers ──────────────────────────────────────────────────────────

    def _record(
        self, ctx: CallContext, run: dict[str, Any], cur_key: str, to_key: str,
        result: StepResult,
    ) -> dict[str, Any]:
        """Atomically record the just-run step's `StepRun` and relink `AT_STEP` to
        `to_key` (§12.2). `to_key == cur_key` is the advance-to-self record used by
        the suspend / re-loop / terminal paths (records + bumps the budget without
        moving position). Zero rows = the run vanished mid-drive → not-found.

        K-042 Landing 2 (FR-8): forwards `result.resolvedModel`/`.modelSource`/
        `.modelFallback` straight through to the repository — `None` for every
        non-LLM step type (the dataclass defaults), which the query (`-graph.md`
        §1.4) turns into an omitted property, not a written `null`."""
        started = self._clock()
        rec = self._repo.record_step_and_advance(
            ctx.ws, run_id=run["runId"], step_run_id=self._id(),
            step_status="done", started_at=started, ended_at=self._clock(),
            input=run["ctx"], output=result.output,
            to_step_uid=self._uid(run, to_key),
            resolved_model=result.resolvedModel,
            model_source=result.modelSource,
            model_fallback=result.modelFallback,
        )
        if rec is None:
            raise WorkflowRunNotFoundError(run["runId"])
        return rec

    def _fail_budget(
        self, ctx: CallContext, run_id: str, run_ctx: dict[str, Any]
    ) -> str:
        """Transition the run to `failed` with a step-budget note stamped in `ctx`
        (§7 runaway guard)."""
        self._fail_with_note(ctx, run_id, run_ctx, "step budget exceeded")
        return "failed"

    def _fail_with_note(
        self, ctx: CallContext, run_id: str, run_ctx: dict[str, Any], error: str
    ) -> None:
        """Stamp the run `failed` with a diagnostic `error` note in `ctx` (§7/§12.5). Shared
        by the step-budget guard and the M-1 top-level fault net so both terminate a faulted
        run identically (AT_STEP cleared, a readable cause) — never a `running` zombie."""
        note = dict(run_ctx)
        note["error"] = error
        self._repo.fail_run(
            ctx.ws, run_id=run_id, ended_at=self._clock(),
            ctx=json.dumps(note, separators=(",", ":"), sort_keys=True),
        )

    def _trace_step(
        self, ctx: CallContext, tracer: Tracer, step_run_id: str,
        result: StepResult, decision: _TransitionDecision,
    ) -> None:
        """Emit the debug trace records for one executed step: a `node_rationale` for the
        execution, then the node's own collected events (llm prompts/responses, tool
        calls/results, any exhaustion note — U8), then one `guard_judgment` per judged
        guard (LLM **and** `cmp`-family, M-6). `seq` orders events within the StepRun
        (§12.10). A `NullTracer` no-ops (AC-5).

        The judgment payload is `"{label} -> {decision}[ [{tier}]]: {rationale}"` — the
        `[{tier}]` segment (m-3, K-027 carried finding) appears only when the guard
        actually consulted a judge and so carries a `GuardVerdict.tier`
        (`"understanding"` or `"recent_turns"`); a `cmp`-family or unconditional guard
        has no tier and keeps the pre-existing `"{label} -> {decision}: {rationale}"`
        shape byte-for-byte. `_select_transition` guarantees a non-empty label for
        every judged guard; the empty-label branch here is the belt that keeps a trace
        line from ever opening with a bare `" -> "`."""
        seq = 0
        tracer.record(
            ctx.ws, step_run_id=step_run_id, seq=seq, kind="node_rationale",
            payload=result.output or "(no output)",
        )
        for kind, payload in result.trace:
            seq += 1
            tracer.record(
                ctx.ws, step_run_id=step_run_id, seq=seq, kind=kind, payload=payload,
            )
        for _tr, label, verdict in decision.judgments:
            seq += 1
            prefix = f"{label} -> " if label else ""
            tier_note = f" [{verdict.tier}]" if verdict.tier else ""
            tracer.record(
                ctx.ws, step_run_id=step_run_id, seq=seq, kind="guard_judgment",
                payload=f"{prefix}{verdict.decision}{tier_note}: {verdict.rationale}",
            )

    def _link_emissions(
        self, ctx: CallContext, step_run_id: str, msg_ids: list[str],
        *, tools_used: list[str] = (),
    ) -> None:
        """Link `StepRun -[:PRODUCED]-> Message` for each msgId the node posted (Option B,
        K-023). Mirrors `_trace_step`: emissions are buffered during execution and drained
        **after** `_record` created the StepRun, keyed to its real `stepRunId`. The link is
        the deliberately two-step, non-atomic second query (§3/§9) — a `None` return (a
        missing endpoint) is a diagnosable, retry-able gap that is logged, **never raised**:
        a missing audit link must not fail a run whose message already stands (the durable
        artifact).

        `tools_used` (K-056, `StepResult.toolsUsed`) rides along to every message this
        step posted — stamped via `repository.link_step_emission`'s `toolsUsed` property
        as a pure audit/observability trail, never replayed back into a prompt the model
        reads (see `StepResult.toolsUsed`'s docstring)."""
        for msg_id in msg_ids:
            linked = self._services.link_step_emission(
                ctx, step_run_id=step_run_id, msg_id=msg_id, tools_used=tools_used,
            )
            if linked is None:
                _log.warning(
                    "PRODUCED link gap: stepRun %s -> msg %s (endpoint missing)",
                    step_run_id, msg_id,
                )

    @staticmethod
    def _uid(run: dict[str, Any], step_key: str) -> str:
        """A `Step.stepUid` = `"{defKey}:{version}:{stepKey}"` (the §11 convention)."""
        return f"{run['defKey']}:{run['defVersion']}:{step_key}"
