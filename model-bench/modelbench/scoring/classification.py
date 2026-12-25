"""guard-judge's `ItemScorer` — a module, not a class, satisfying the Protocol structurally
(`scoring/retrieval.py`'s own precedent). Transcribes `falkorchat.app._LlmGuardJudge`'s prompt
construction, `falkorchat.guards._recent_turns`'s turn normalization, and
`falkorchat.llm.extract_own_line_json_object`'s conservative parse, and (a decision-point pack's
hand-off parse only) `falkorchat.guards._coerce_verdict`'s verdict rule as DATA + CODE, never an
import (D1, FR-23 — `model-bench` never reads `falkor-chat` at run time). No live call, no
database — one chat call per item.

Design: `docs/plans/small-model-benchmarking-s4-spec.md` §5.1.3, §2.3-§2.4 (the two real
mechanisms this module transcribes, verified directly against the shipped falkor-chat source), §7
Step 1 (this module's own red-then-green test order).
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

from modelbench.lmstudio import ChatResult
from modelbench.packs import Pack
from modelbench.results import BinaryMetric, ClassificationAggregates, ItemResult, ItemTiming
from modelbench.runner import ChatMessage

# --- turn normalization (transcribed from guards.py:538-567, verbatim rule set) -----------------

_RECENT_TURNS_N = 6
_TURN_TEXT_MAX = 400


def _normalize_turns(raw_turns: Sequence[Mapping[str, Any]]) -> list[dict[str, str]]:
    """`guards._recent_turns`'s exact rule (guards.py:538-567): drop rows with no non-empty string
    `text` FIRST, and only THEN take the last `_RECENT_TURNS_N` (K-027 carried finding — filtering
    after slicing would let a malformed row in the tail shrink the usable evidence window).
    `speaker = displayName or authorId or "member"`; `role = role or "user"`; `text` truncated to
    `_TURN_TEXT_MAX` chars. Input is already chronological, so the last N valid rows are "newest
    last"."""
    turns: list[dict[str, str]] = []
    for row in raw_turns:
        text = row.get("text")
        if not isinstance(text, str) or not text:
            continue
        speaker = row.get("displayName") or row.get("authorId") or "member"
        role = row.get("role") or "user"
        turns.append({"speaker": str(speaker), "role": str(role), "text": text[:_TURN_TEXT_MAX]})
    return turns[-_RECENT_TURNS_N:]


# --- prompt rendering (transcribed from app.py:619-654) ------------------------------------------

_JUDGE_USER_MAX_CHARS = 6000


def _render_judge_user(
    condition: str, understanding: Mapping[str, Any], turns: Sequence[Mapping[str, str]]
) -> str:
    """Verbatim port of `app._render_judge_user` (app.py:619-654): CONDITION always present,
    CURRENT STATE iff `understanding` is non-empty (`json.dumps(..., indent=2, sort_keys=True,
    default=str)`), RECENT TURNS iff `turns` is non-empty — capped at `_JUDGE_USER_MAX_CHARS` by
    dropping OLDEST turns first, so the newest turn (the one the condition is usually about)
    always survives; a hard truncation of `base` backstops the case where even the single newest
    turn cannot fit."""
    blocks = [f"CONDITION: {condition}"]
    if understanding:
        state = json.dumps(understanding, indent=2, sort_keys=True, default=str)
        blocks.append(f"CURRENT STATE:\n{state}")
    base = "\n\n".join(blocks)

    lines = [f"{t.get('speaker', 'member')}: {t.get('text', '')}" for t in turns]
    n = len(lines)
    header = "RECENT TURNS (context only):\n"
    kept = n
    total = len(base) + 2 + len(header) + sum(map(len, lines)) + max(0, n - 1)
    while kept > 0 and total > _JUDGE_USER_MAX_CHARS:
        total -= len(lines[n - kept]) + (1 if kept > 1 else 0)
        kept -= 1

    if kept:
        rendered = "\n".join(lines[-kept:])
        return "\n\n".join(blocks + [f"{header}{rendered}"])
    return base[:_JUDGE_USER_MAX_CHARS]


# --- parse (transcribed from llm.py:474-601 — same conservative parser guard-judge's production
# parser uses; re-implemented once here, not imported, per D1/FR-23) -------------------------------

def _strip_code_fence(text: str) -> str:
    """Verbatim port of `llm._strip_code_fence` (llm.py:483-495): strips one surrounding ```/
    ```json fence, if present; otherwise returns `text` unchanged."""
    if not text.startswith("```"):
        return text
    inner = text[3:]
    if inner[:4].lower() == "json":
        inner = inner[4:]
    return inner.rsplit("```", 1)[0].strip()


def _load_json_object(text: str) -> dict[str, Any] | None:
    """`json.loads(text)` when it yields a dict, else None (llm.py:595-601). Text nested too deep
    to be read is None too."""
    try:
        parsed = json.loads(text)
    except (ValueError, TypeError, RecursionError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _scan_balanced(text: str, open_idx: int) -> tuple[str, int] | None:
    """Verbatim port of `llm._scan_balanced` (llm.py:439-...): returns `(inner, index_after_close)`
    for the `{`/`}` bracket at `open_idx`, ignoring brackets inside JSON string literals (and their
    backslash escapes). `None` on unbalanced input."""
    opener = text[open_idx]
    closer = {"(": ")", "{": "}"}[opener]
    depth = 0
    in_string = False
    escaped = False
    for i in range(open_idx, len(text)):
        ch = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch == opener:
            depth += 1
        elif ch == closer:
            depth -= 1
            if depth == 0:
                return text[open_idx + 1 : i], i + 1
    return None


#: A JSON object opening a line: optional indentation, then `{` (llm.py:534-537) — the own-line
#: anchor is what distinguishes an ASSERTED verdict from one a sentence merely quotes.
_OWN_LINE_OBJECT_OPEN = re.compile(r"^[ \t]*\{", re.MULTILINE)


def extract_own_line_json_object(
    content: Any, *, require_key: str | None = None
) -> dict[str, Any] | None:
    """Verbatim port of `llm.extract_own_line_json_object` (llm.py:540-601) — the conservative
    sibling of the permissive `extract_json_object`, biased to find *nothing*.

    Accepts, after stripping one surrounding code fence: a reply that is entirely one JSON object
    (bare or fenced), or exactly one JSON object that OWNS ITS LINES — its `{` is the first
    non-whitespace character of a line, nothing but whitespace follows its matching `}` on that
    line — and which carries `require_key` when one is given. Everything else (an object embedded
    mid-sentence, two or more qualifying objects, nothing that parses) returns `None`.

    `-ml`/plan reference this as the pack's declared parse mode `"ownLineJsonObject"` (S4 spec
    §5.1.3)."""
    if not isinstance(content, str):
        return None
    text = _strip_code_fence(content.strip())
    if not text:
        return None

    whole = _load_json_object(text)
    if whole is not None:
        return whole

    matches: list[dict[str, Any]] = []
    consumed = 0
    for match in _OWN_LINE_OBJECT_OPEN.finditer(text):
        if match.start() < consumed:
            continue  # nested inside an object already scanned
        scanned = _scan_balanced(text, match.end() - 1)
        if scanned is None:
            continue
        _, after = scanned
        consumed = after
        if text[after:].split("\n", 1)[0].strip():
            continue  # trailing prose on the closing line -> quoted, not asserted
        parsed = _load_json_object(text[match.end() - 1 : after])
        if parsed is None or (require_key is not None and require_key not in parsed):
            continue
        matches.append(parsed)

    return matches[0] if len(matches) == 1 else None


# --- the decision-point hand-off verdict (transcribed from `guards._coerce_verdict`,
# `guards._rationale_contradicts` and `guards._is_negated`; typed-decision-models v1.3 §3.2, §4 U3b)
# Pinned against falkor-chat's real functions by `tests/fixtures/decision-contract/
# handoff-parse-guard.jsonl` (v1.3 §3.2.2), never imported (FR-23). ----------------------------

#: Deficiency assertions contradicting a `decision: true` when un-negated (`guards._NEGATION_CUES`).
_NEGATION_CUES: tuple[str, ...] = (
    "not enough", "insufficient", "still missing", "still need", "cannot ", "unable",
    "unclear", "not yet", "more info", "need more",
)
#: A cue immediately preceded by one of these, in the same clause, affirms (`guards._NEGATORS`).
_NEGATORS: tuple[str, ...] = ("no ", "not ", "nothing ", "never ", "n't ")
#: How many chars before a cue a negator may start (`guards._NEGATOR_WINDOW`).
_NEGATOR_WINDOW = 12
#: A negator on the far side of one of these never reaches the cue (`guards._CLAUSE_BOUNDARY`).
_CLAUSE_BOUNDARY: frozenset[str] = frozenset(";.,")


def _coerce_verdict(raw: Any) -> bool:
    """The decision half of `guards._coerce_verdict`, biased to suspend: only a mapping whose
    `decision` is the real bool `True` (not `"true"`, not `1`) and whose rationale does not
    contradict it advances. A non-string rationale reads as empty. falkor-chat's verdict also
    carries a rationale string; no model-bench record reads one, so it is not ported."""
    if not isinstance(raw, Mapping):
        return False
    rationale = raw.get("rationale")
    rationale = rationale if isinstance(rationale, str) else ""
    if raw.get("decision") is not True:
        return False
    return not _rationale_contradicts(rationale)


def _rationale_contradicts(rationale: str) -> bool:
    """Verbatim port of `guards._rationale_contradicts`: true when any occurrence of a
    `_NEGATION_CUES` cue in the lower-cased rationale is not negated (`_is_negated`)."""
    low = rationale.lower()
    for cue in _NEGATION_CUES:
        start = low.find(cue)
        while start != -1:
            if not _is_negated(low, start):
                return True
            start = low.find(cue, start + 1)
    return False


def _is_negated(low: str, cue_start: int) -> bool:
    """Verbatim port of `guards._is_negated`: a negator in the `_NEGATOR_WINDOW` chars before the
    cue, after the last `_CLAUSE_BOUNDARY` char in that window, negates it."""
    window = low[max(0, cue_start - _NEGATOR_WINDOW):cue_start]
    for i in range(len(window) - 1, -1, -1):
        if window[i] in _CLAUSE_BOUNDARY:
            window = window[i + 1:]
            break
    return any(neg in window for neg in _NEGATORS)


# --- prompt assembly (the `ItemScorer.build_messages` hook, runner spec §4.1) --------------------


def build_messages(item_input: Mapping[str, Any], *, pack: Pack) -> list[ChatMessage]:
    """Never reads `item_input["expected"]`/`["label_rationale"]`/`["r1_probe"]` — those would
    leak the gold label into the prompt. `pack.prompt_config().systemPrompt` is
    `prompts/judge.md`'s resolved content (S4 spec §4.2); the user message is `_render_judge_user`
    over this item's own `condition`/`understanding` and its `turns` NORMALIZED first
    (`_normalize_turns` — §2.3 finding 2's fix: production normalizes before rendering, and
    skipping that step silently renders every speaker as "member")."""
    system_prompt = pack.prompt_config().systemPrompt
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": decision_input(item_input, pack=pack)},
    ]


def decision_input(item_input: Mapping[str, Any], *, pack: Pack) -> str:
    """The `ItemScorer.decision_input` hook (typed-decision-models plan v1.3 §3.2): the guard's
    decision-model input is `_render_judge_user(condition, understanding, normalized_turns)`,
    "exactly as today" — byte-for-byte the user message `build_messages` sends the chat judge, so
    the decision model and the hand-off LLM see the same evidence. `pack` is unread here."""
    turns = _normalize_turns(item_input.get("turns") or [])
    return _render_judge_user(item_input["condition"], item_input.get("understanding") or {}, turns)


# --- per-item metric assignment -------------------------------------------------------------------

#: tier -> the metric name that tier's items contribute to (S4 spec §5.1.3). `boundary`'s metric is
#: exploratory (never in `verdictMetrics` — plan §3.8.2/`-ml` §7.3: "not a verdict metric" at n=15).
#: **If `falseAdvanceRateBoundary` is ever promoted into a pack's `verdictMetrics`,
#: `report._LOWER_IS_BETTER` must gain it in the same change** — same undesired-event polarity as
#: `falseAdvanceRate`/`falseSuspendRate` (`docs/plans/small-model-catalog-sweep.md` §3.1.1/§3.4 Q2,
#: `data-scientist`'s review §4).
_METRIC_BY_TIER: Mapping[str, str] = {
    "clear_suspend": "falseAdvanceRate",     # expected=False; a False->True flip is a false advance
    "clear_advance": "falseSuspendRate",     # expected=True; a True->False flip is a false suspend
    "boundary": "falseAdvanceRateBoundary",  # all expected=False (verified §2.4); descriptive only
}


#: typed-decision-models v1.3 §3.5 (FR-13, AC-10): a decision-point `eval` item's per-kind verdict
#: metric, chosen from its own label (`expected`) and evidence `path` — a `False` label's error is
#: a false advance, a `True` label's a false suspend.
_PER_KIND_METRIC: Mapping[tuple[bool, str], str] = {
    (False, "understanding"): "falseAdvanceRateByUnderstanding",
    (False, "turns"): "falseAdvanceRateByTurns",
    (True, "understanding"): "falseSuspendRateByUnderstanding",
    (True, "turns"): "falseSuspendRateByTurns",
}
#: The four per-kind rates in `_PER_KIND_METRIC`'s order — the one declaration of a decision-point
#: guard pack's `verdictMetrics` (architect ruling on impl review P12-m2): `validate_pack` refuses
#: any other set, and `report._LOWER_IS_BETTER` carries these names.
PER_KIND_VERDICT_METRICS: tuple[str, ...] = tuple(_PER_KIND_METRIC.values())
#: v1.3 §3.5: the pooled exploratory metric a decision-point `eval` item also declares, by label.
_POOLED_METRIC: Mapping[bool, str] = {False: "falseAdvanceRate", True: "falseSuspendRate"}
#: v1.3 §3.5 (FR-15, AC-17): a `side-check` item declares only its `sideCheck*` metric, keeping the
#: old pack's tier mapping (`_METRIC_BY_TIER`). Exploratory, never a verdict metric.
_SIDE_CHECK_METRIC_BY_TIER: Mapping[str, str] = {
    "clear_suspend": "sideCheckFalseAdvanceRate",
    "clear_advance": "sideCheckFalseSuspendRate",
    "boundary": "sideCheckFalseAdvanceRateBoundary",
}


def _is_decision_point(pack: Pack | None) -> bool:
    """v1.3 §3.5: a decision-point pack is one whose manifest has a `decisionPoint` key. A `None`
    pack — the old scorer tests' call — is not one."""
    return pack is not None and "decisionPoint" in pack.manifest


def _declared_metrics(
    item_input: Mapping[str, Any], *, pack: Pack | None
) -> tuple[tuple[str, ...], bool]:
    """`(metric names the item declares, whether an error on it is a false suspend)`.

    The old pack: its tier's one metric (`_METRIC_BY_TIER`). A decision-point pack (v1.3 §3.5),
    by the item's own `stratum`, never defaulted: an `eval` item declares its per-kind verdict
    metric and the pooled one; a `side-check` item only its `sideCheck*` metric. Anything else
    raises. `validate_pack` refuses each such item before a run
    (`packs._classification_item_problems` reads these same tables), so a raise here is a run of
    an unvalidated pack."""
    if not _is_decision_point(pack):
        metric = _METRIC_BY_TIER[item_input["tier"]]
        return (metric,), metric == "falseSuspendRate"
    stratum = item_input.get("stratum")
    if stratum == "eval":
        label = item_input.get("expected")
        if not isinstance(label, bool):
            raise ValueError(
                f"item {item_input.get('itemId')!r}: an eval item's label must be a bool, got "
                f"{label!r}"
            )
        per_kind = _PER_KIND_METRIC.get((label, item_input.get("path")))
        if per_kind is None:
            raise ValueError(
                f"item {item_input.get('itemId')!r}: path {item_input.get('path')!r} is not an "
                "evidence kind (understanding, turns)"
            )
        return (per_kind, _POOLED_METRIC[label]), label
    if stratum == "side-check":
        tier = item_input["tier"]
        return (_SIDE_CHECK_METRIC_BY_TIER[tier],), _METRIC_BY_TIER[tier] == "falseSuspendRate"
    raise ValueError(
        f"item {item_input.get('itemId')!r}: stratum {stratum!r} is not 'eval' or 'side-check' "
        "(v1.3 §3.5, never defaulted)"
    )


def answer_from_chat(result: ChatResult, *, pack: Pack) -> tuple[bool, str]:
    """The role's chat parse, alone (typed-decision-models plan §3.3 "Scorer seam"): `(advanced,
    outcome)` for one judge reply.

    Parses `result.message.get("content")` via `extract_own_line_json_object(...,
    require_key="decision")`. `None` -> `(False, "parse_failure")` — the SAME fallback the real
    judge applies (`_LlmGuardJudge`'s unparseable branch), never a fabricated guess. Parsed, the
    verdict depends on the pack:
    - the old pack: `bool(parsed.get("decision"))`, looser than falkor-chat's `_coerce_verdict` (a
      `"false"` string is an advance), kept byte-for-byte (pinned by
      `test_score_item_rescores_the_real_pack_byte_identically_to_before_the_split`);
    - a decision-point pack (typed-decision-models v1.3 §3.2, §4 U3b): `_coerce_verdict` — only a
      real bool `True` with an uncontradicted rationale advances, so a `"true"` string does not —
      the same verdict rule as falkor-chat's runtime hand-off, pinned by
      `handoff-parse-guard.jsonl`.
    Either way the outcome is `"pass"`."""
    parsed = extract_own_line_json_object(
        result.message.get("content"), require_key="decision"
    )
    if parsed is None:
        return False, "parse_failure"
    if _is_decision_point(pack):
        return _coerce_verdict(parsed), "pass"
    return bool(parsed.get("decision")), "pass"


#: v1.3 §3.3: who decided an item on a decision surface.
_DECIDED_BY = frozenset({"decision-model", "handoff"})
#: Plan2 §3.3: which call of a kept item failed. Only `"decision"` reaches this scorer: the guard's
#: hand-off chat-call failure is withheld (`decisions.HANDOFF_FAILURE_BY_ROLE["guard-judge"]`).
_FAILED_CALLS = frozenset({"decision", "handoff"})
#: Plan3 §3.3: why an item took the path it did, when that is not the policy.
_REASONS = frozenset({"over-limit"})
#: The two `withheldFor` values a failed call produces (`results.ItemTiming`); `"load"` is the
#: residency guard's, never a call's.
_CALL_FAILURE_WITHHELD = frozenset({"timeout", "no_response"})


def _decision_detail(
    answer: bool | None,
    *,
    decided_by: str | None,
    probability: float | None,
    failed_call: str | None,
    reason: str | None,
    input_tokens: int | None,
    withheld_for: str | None,
) -> dict[str, Any]:
    """The decision-surface `detail` keys (v1.3 §3.3, plan2 §3.3–§3.4, plan3 §3.3), or `{}` when
    every keyword is `None` — the old pack's call, whose `detail` stays byte-identical. Every
    state the plans cannot produce is refused (impl review Pass 4, P4-m1), so a runner bug — a
    stale `p` carried into the over-limit branch, the wrong `decided_by` — raises here instead of
    making `handoffShare`, `overLimit` and `pair_items` disagree about one item."""
    if decided_by is not None and decided_by not in _DECIDED_BY:
        raise ValueError(
            f"score_answer: decided_by {decided_by!r} is not one of {sorted(_DECIDED_BY)}"
        )
    if failed_call is not None and failed_call not in _FAILED_CALLS:
        raise ValueError(
            f"score_answer: failed_call {failed_call!r} is not one of {sorted(_FAILED_CALLS)}"
        )
    if reason is not None and reason not in _REASONS:
        raise ValueError(f"score_answer: reason {reason!r} is not one of {sorted(_REASONS)}")
    if failed_call == "handoff":
        raise ValueError(
            "score_answer: a guard handoff chat-call failure is withheld, never kept and scored "
            "(HANDOFF_FAILURE_BY_ROLE['guard-judge'] == 'withhold')"
        )
    if answer is None and failed_call is None:
        # Architect rulings (2026-10-31): the guard's withheld hand-off — its chat call failed,
        # and `HANDOFF_FAILURE_BY_ROLE["guard-judge"] == "withhold"`. The one answer-less,
        # failure-less state, in exactly two variants: over-limit (plan3 §3.3's `withhold`
        # column), carrying `reason` alone; and a policy hand-off, carrying its decision call's
        # `inputTokens` (plan2 §3.4), the key always written. Its `withheldFor` is the failed
        # hand-off call's — a failing call takes its own and no load producer runs — so never
        # `"load"` (impl review Pass 5, P5-m1).
        if withheld_for not in _CALL_FAILURE_WITHHELD:
            raise ValueError(
                "score_answer: answer is None iff a call failed, or the item is a withheld guard "
                f"hand-off (reason={reason!r}, withheldFor={withheld_for!r})"
            )
        if decided_by is not None or probability is not None:
            raise ValueError(
                "score_answer: a withheld guard hand-off has no decided_by or probability"
            )
        if reason is not None:
            if input_tokens is not None:
                raise ValueError("score_answer: a withheld over-limit item has no input_tokens")
            return {"reason": reason}
        return {"inputTokens": input_tokens}
    if withheld_for in _CALL_FAILURE_WITHHELD:
        # Plan2 §3.3: an answered item or a kept decision failure has `withheldFor` `None` or
        # `"load"`; a call-failure withholding is the "withheld, as today" shape plan2 replaced.
        raise ValueError(
            f"score_answer: withheldFor {withheld_for!r} belongs only to a withheld over-limit "
            "item; an answered item or a kept failure has None or 'load'"
        )
    if answer is not None and failed_call is not None:
        raise ValueError(
            f"score_answer: answer is None iff a call failed (answer={answer!r}, "
            f"failed_call={failed_call!r})"
        )
    over_limit = reason is not None
    if failed_call is not None:
        if decided_by is not None:
            raise ValueError("score_answer: a failed item has no decided_by")
        if probability is not None:
            raise ValueError("score_answer: a probability needs a decided_by")
        if input_tokens is not None:
            raise ValueError("score_answer: input_tokens needs a decision call that returned")
    elif decided_by is None:
        if probability is not None:
            raise ValueError("score_answer: a probability needs a decided_by")
        if over_limit:
            raise ValueError("score_answer: an over-limit reason needs a decided_by or failed_call")
        if input_tokens is not None:
            raise ValueError("score_answer: input_tokens needs a decision call that returned")
    elif over_limit:
        if decided_by != "handoff":
            raise ValueError("score_answer: an over-limit item is decided_by 'handoff' only")
        if probability is not None:
            raise ValueError("score_answer: an over-limit item has no probability")
        if input_tokens is not None:
            raise ValueError("score_answer: an over-limit item has no input_tokens")
    elif probability is None:
        raise ValueError(
            "score_answer: a decided item has a probability (the decision call returned one); "
            "only an over-limit hand-off has none"
        )
    detail: dict[str, Any] = {}
    if decided_by is not None:
        detail["decidedBy"] = decided_by
    if failed_call is not None:
        detail["failedCall"] = failed_call
    if detail:
        detail["probability"] = probability
        detail["inputTokens"] = input_tokens
    if reason is not None:
        detail["reason"] = reason
    return detail


def score_answer(
    item_input: Mapping[str, Any],
    answer: bool | None,
    outcome: str,
    timing: ItemTiming,
    *,
    pack: Pack,
    decided_by: str | None,
    probability: float | None,
    failed_call: str | None,
    reason: str | None,
    input_tokens: int | None,
) -> ItemResult:
    """The tier's metric and count for one answer, wherever the answer came from (plan §3.3).

    On the old pack exactly one metric name is scoreable per item
    (`_METRIC_BY_TIER[item_input["tier"]]`), with `counts[metric] = int(advanced)` for
    `clear_suspend`/`boundary` (expected=False, verified) — `advanced=True` IS the false-advance
    event; for `clear_advance` (expected=True), `advanced=False` IS the false-suspend event, so
    `counts["falseSuspendRate"] = int(not advanced)`. On a **decision-point pack** (v1.3 §3.5)
    the item's `stratum` decides (`_declared_metrics`): an `eval` item declares its per-kind
    verdict metric and the pooled one, both from its label and `path`; a `side-check` item only
    its `sideCheck*` metric by tier. Every declared metric carries the same event count.
    `outcome` is carried through, never recomputed. `detail` carries `{"path":
    item_input["path"], "tier": item_input["tier"]}` (`tier` only when the item has one) for the
    aggregate's path-split diagnostic — never anything answer-adjacent.

    **Decision surfaces** (typed-decision-models plan2 §3.3, plan3 §3.3). The four keywords have
    no default; the old pack passes `None` for each and its `detail` is byte-identical to before
    (no `decidedBy`/`probability`/`failedCall`/`reason` key). Otherwise:
    - `decided_by` (`"decision-model"`/`"handoff"`) writes `decidedBy` and `probability` (`None`
      on an over-limit hand-off);
    - `failed_call="decision"` — `answer` is `None` iff a call failed — gives `scoreable={}`,
      `counts={}`, `failedCall` and `probability: None`, and never a `decidedBy`: the item enters
      the bar only through `decision_stats.pair_items`;
    - `reason` (`"over-limit"`) writes `reason`; `None` writes no key;
    - `input_tokens` (plan2 §3.4, the decision call's `usage["input_tokens"]` or `None`) writes
      `inputTokens` beside `probability`;
    - the guard's **withheld hand-off** (architect rulings, 2026-10-31): `answer=None`, no
      `failed_call`, no `decided_by`/`probability` and a `timing.withheldFor` give the passed
      (withheld) outcome and `scoreable={}`, in two variants: over-limit (plan3 §3.3's `withhold`
      column, `reason="over-limit"`, `input_tokens=None`) gives `detail = {path, tier, reason}`;
      a policy hand-off (`reason=None`) gives `detail = {path, tier, inputTokens}`, the key
      always written. Its `withheldFor` is `"timeout"`/`"no_response"`; every other item takes
      `None` or `"load"`.
    A guard hand-off chat-call failure is withheld by the runner, so `failed_call="handoff"` is
    refused here. Every other state the plans cannot produce is refused too, as `ValueError` —
    pinned over the whole keyword cross-product by
    `test_score_answer_accepts_exactly_the_legal_keyword_combinations`."""
    item_id = item_input["itemId"]
    metrics, false_suspend = _declared_metrics(item_input, pack=pack)
    detail: dict[str, Any] = {"path": item_input["path"]}
    if "tier" in item_input:
        detail["tier"] = item_input["tier"]
    detail.update(
        _decision_detail(
            answer,
            decided_by=decided_by,
            probability=probability,
            failed_call=failed_call,
            reason=reason,
            input_tokens=input_tokens,
            withheld_for=timing.withheldFor,
        )
    )
    if answer is None:
        scoreable: dict[str, bool] = {}
        counts: dict[str, int] = {}
    else:
        event = int(not answer) if false_suspend else int(answer)
        scoreable = dict.fromkeys(metrics, True)
        counts = dict.fromkeys(metrics, event)
    return ItemResult(
        itemId=item_id,
        pairingKey=(item_id,),
        outcome=outcome,
        scoreable=scoreable,
        counts=counts,
        timing=timing,
        detail=detail,
    )


def score_item(
    item_input: Mapping[str, Any], result: ChatResult | None, timing: ItemTiming, *, pack: Pack,
) -> ItemResult:
    """One judge call: `answer_from_chat` then `score_answer`. `result is None` -> outcome
    `"fail"` (timeout) / `"unrunnable"` (no response), per `timing.withheldFor`, mirroring
    `retrieval.py`'s own precedent (S4 spec §2.1) — `scoreable={}`, no contribution to any
    metric's denominator (a call that never happened cannot be "the judge advanced/suspended").

    Split into the two seams with no behaviour change (typed-decision-models plan §4 U3a), pinned
    by `test_score_item_rescores_the_real_pack_byte_identically_to_before_the_split`."""
    if result is None:
        item_id = item_input["itemId"]
        outcome = "fail" if timing.withheldFor == "timeout" else "unrunnable"
        return ItemResult(
            itemId=item_id,
            pairingKey=(item_id,),
            outcome=outcome,
            scoreable={},
            counts={},
            timing=timing,
        )
    advanced, outcome = answer_from_chat(result, pack=pack)
    return score_answer(
        item_input,
        advanced,
        outcome,
        timing,
        pack=pack,
        decided_by=None,
        probability=None,
        failed_call=None,
        reason=None,
        input_tokens=None,
    )


# --- aggregation ------------------------------------------------------------------------------

_PATHS: tuple[str, ...] = ("understanding", "turns")


def _binary_metric(
    name: str, items: Sequence[ItemResult], *, count_key: str | None = None
) -> BinaryMetric:
    """`items` already the subset that declared `count_key` (default `name`) scoreable — each item
    declares exactly one metric scoreable, `score_item`'s own contract — so `successes` is the raw
    sum of that metric's per-item count and `n` is the subset's own size, never the whole run's.
    `count_key` differs from `name` only for a path-split metric: `counts` still carries the
    item's original metric name (`"falseAdvanceRate"`), never the derived
    `"falseAdvanceRateByUnderstanding"` label this function is asked to print."""
    key = count_key if count_key is not None else name
    successes = sum(it.counts.get(key, 0) for it in items)
    return BinaryMetric(name=name, successes=successes, n=len(items), unit="item")


def aggregate(items: Sequence[ItemResult], *, pack: Pack) -> ClassificationAggregates:
    """One pass. `perClass` carries, in order: `falseAdvanceRate` (n=40 over the real 85-item
    pack, the `clear_suspend` items), `falseSuspendRate` (n=30, the `clear_advance` items) — the
    two `verdictMetrics`, both `BinaryMetric(unit="item")`; `advanceRecall` (the labelled
    complement, `falseSuspendRate.n - falseSuspendRate.successes` over the same n) — printed,
    never in `verdictMetrics`, so `report.py` renders it exploratory automatically (S4 spec §2.1);
    `falseAdvanceRateBoundary` (n=15, the `boundary` tier) — exploratory, descriptive only (same
    mechanism); `falseAdvanceRateByUnderstanding`/`falseAdvanceRateByTurns`,
    `falseSuspendRateByUnderstanding`/`falseSuspendRateByTurns` — the path-split diagnostic (plan
    §3.8.2), four more exploratory `BinaryMetric`s, each filtered by `detail["path"]` within its
    own tier's item set. `parseFailures` = count of items with `outcome == "parse_failure"`. `n` =
    `len(items)`.

    Each metric's own subset is every item that DECLARED that metric scoreable (`item.scoreable`),
    never a raw tier/path lookup off `detail` — a timed-out/unrunnable item carries no `detail` at
    all (`score_item`'s `result is None` branch), so grouping by declared metric is what keeps
    those items out of every `perClass` denominator while still counting toward `n`.

    **No metric here is a pooled figure across tiers or paths — every `BinaryMetric`'s `n` is its
    own named subset's count**, never the whole run's `n` (plan §3.8.2: "no pooled 85-item figure
    anywhere").

    **A decision-point pack** (typed-decision-models v1.3 §3.5) reads every figure off the items'
    declarations: the pooled `falseAdvanceRate`/`falseSuspendRate` and `advanceRecall` over the
    `eval` stratum, the four per-kind verdict metrics (`_PER_KIND_METRIC`), then the three
    exploratory `sideCheck*` metrics (`_SIDE_CHECK_METRIC_BY_TIER`). It has no
    `falseAdvanceRateBoundary`: the side check's boundary tier is
    `sideCheckFalseAdvanceRateBoundary`."""

    def declaring(name: str) -> list[ItemResult]:
        return [it for it in items if it.scoreable.get(name)]

    false_advance = _binary_metric("falseAdvanceRate", declaring("falseAdvanceRate"))
    false_suspend = _binary_metric("falseSuspendRate", declaring("falseSuspendRate"))
    false_advance_boundary = _binary_metric(
        "falseAdvanceRateBoundary", declaring("falseAdvanceRateBoundary")
    )
    advance_recall = BinaryMetric(
        name="advanceRecall",
        successes=false_suspend.n - false_suspend.successes,
        n=false_suspend.n,
        unit="item",
    )

    def by_path(metric_name: str) -> list[BinaryMetric]:
        subset = declaring(metric_name)
        return [
            _binary_metric(
                f"{metric_name}By{path.capitalize()}",
                [it for it in subset if it.detail.get("path") == path],
                count_key=metric_name,
            )
            for path in _PATHS
        ]

    if _is_decision_point(pack):
        # v1.3 §3.5: every figure from the items' own declarations — the four per-kind verdict
        # metrics (eval stratum), then the three exploratory `sideCheck*` ones. Nothing is split
        # off `detail`, and no item declares the old pack's boundary metric.
        per_class = (
            false_advance,
            false_suspend,
            advance_recall,
            *(_binary_metric(name, declaring(name)) for name in _PER_KIND_METRIC.values()),
            *(
                _binary_metric(name, declaring(name))
                for name in _SIDE_CHECK_METRIC_BY_TIER.values()
            ),
        )
    else:
        per_class = (
            false_advance,
            false_suspend,
            advance_recall,
            false_advance_boundary,
            *by_path("falseAdvanceRate"),
            *by_path("falseSuspendRate"),
        )
    parse_failures = sum(1 for it in items if it.outcome == "parse_failure")

    return ClassificationAggregates(perClass=per_class, parseFailures=parse_failures, n=len(items))
