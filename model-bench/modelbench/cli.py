"""The command surface. Plan §3.6a is the table this implements.

S1 shipped `compare` (including `--negative-control`), `index rebuild`, and the stored-records
half of `models --tested`. S2 adds `attest`, `validate`, and `run` — the runner-spec's own three
steps (`docs/plans/small-model-benchmarking-runner-spec.md` §7), of which this is the last:
`validate` and `run` wrap already-shipped machinery (`packs.validate_pack`, `runner.run_pack`) and
reimplement no check of their own. This closes S2.

**Exit codes are a closed set** (§3.6a, amended by the dispatch-failure note's §4(d)): `0`
whenever the tool ran and reported, *whatever the scores* — the requirements rule out pass/fail
gating, so a comparison that finds every stored record invalid still exits `0` and prints the
exclusion block. Non-zero is operational only: `2` bad arguments · `3` LM Studio unreachable, or a
hosted run that failed on the way (`docs/plans/simple-hosted-key.md` §3.4) · `4` a hosted run or
`confirm-content` refused before anything was sent, or an invalid pack (`validate` failure, pack
load error, the `callSurface`-versus-catalog-`type`
contradiction, the tool-calling eligibility gate — or, **after `run`'s artifacts are already
written**, a `tool-caller` conversation censored by a dispatch raise: `results/runs/<runId>.json`
and the `PACK DISPATCH FAILURES` disclosure land on disk *before* the process reports `4`, never
an aborted run, dispatch-failure note §4(d)) · `5` fingerprint incomplete, or `host.json`
absent/invalid/stale.

`validate --strict` is accepted but deliberately unimplemented (`_cmd_validate` refuses with exit 2
and one "not implemented" line): the runner-spec (§9) states plainly that `--strict`'s semantics
are never given anywhere in the plan — an accepted flag that silently no-ops is explicitly ruled
out as a third option. Resolve or replace this per
`docs/plans/small-model-benchmarking-runner-spec.md` §9 once the plan states a ruling.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections.abc import Mapping
from datetime import date
from pathlib import Path
from types import ModuleType
from typing import Any, Sequence

from modelbench import hostinfo
from modelbench.lmstudio import LMStudio
from modelbench.missed import missed_view
from modelbench.packs import (
    Pack,
    PackConfigError,
    load_pack,
    pack_ref_from_manifest,
    validate_pack,
)
from modelbench.report import (
    HOSTED_LABEL,
    DecisionPointPack,
    ReplicateGroup,
    ReplicateKind,
    SideBySideRuns,
    compare_report,
    is_hosted,
    rank_report,
    side_by_side_report,
)
from modelbench.results import (
    InvalidRecord,
    RunResult,
    load_history,
    models_with_stored_results,
    rebuild_index,
    store,
)
from modelbench.runner import (
    DispatchFailureDisclosure,
    RunConfig,
    RunRefused,
    _load_item_scorer,
    run_pack,
)


class UnknownModelKey(ValueError):
    """`--models` named a key with no stored run for this pack (§3.6a's exit 2)."""


class CompareArmCountError(ValueError):
    """A plain `compare` (no `--models`) over more than two distinct arms (keys, not runs): which
    two to pair is the caller's call, so it is a usage error (§3.6a's exit 2), never the first two
    by file name. Fewer than two is still a report (the "fewer than two arms" verdict), not a
    refusal."""


class DecisionPointUsageError(ValueError):
    """`compare`/`rank` used on a decision-point pack in a way typed-decision-models plan2 §3.6
    refuses (§3.6a's exit 2, as `UnknownModelKey`): no `--session` or `--models`, more than one
    chat arm or one that is not the incumbent, not exactly one chat-arm run, two content hashes in
    one replicate group, chat timeouts that differ between arms, `--negative-control`, `rank`; a
    hosted arm, which has `side-by-side` (docs/plans/simple-hosted-key.md §3.4)."""


class SideBySideUsageError(ValueError):
    """`side-by-side` on a pack that is no decision point, or `--models` with a key twice or one
    with no chat-model run on the pack as it is now; `--missed` with `--models`, without such a
    run, or on a pack that has changed since the run (exit 2)."""


class AttestUsageError(ValueError):
    """A usage problem with `attest`'s inputs (§3.6a's exit 2) — a malformed `--set key=value`
    pair, an unrecognized key, a value that fails the field's own type (`hostRamGb` not an
    integer), or stdin running out while prompting for a field `--set` did not supply (review
    Pass 13, P13-6 — non-interactive `--set` is the sanctioned route, so this is normal usage,
    not abuse)."""


class RankUsageError(ValueError):
    """A usage problem with `rank`'s own inputs (catalog-sweep plan §3.3's exit 2): a
    `--footprints` file that is not parseable JSON, or whose top level is not a JSON object. A
    malformed **value** under a modelKey degrades to its own `str()` instead (plan §3.3,
    `analyst` review §2.4) — only a malformed *file* reaches this far."""


EXIT_OK = 0
EXIT_USAGE = 2
EXIT_LMSTUDIO_UNREACHABLE = 3
EXIT_BAD_PACK = 4
EXIT_FINGERPRINT = 5


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="model-bench",
        description=(
            "Measure one local model at a time against one versioned task pack. "
            "No CI hook, no pass/fail gate, no leaderboard."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def with_root(p: argparse.ArgumentParser) -> argparse.ArgumentParser:
        p.add_argument(
            "--root",
            default=".",
            help="the model-bench directory holding packs/, results/ and reports/",
        )
        return p

    compare = with_root(sub.add_parser("compare", help="render a comparison for one pack"))
    compare.add_argument("--pack", required=True)
    compare.add_argument("--models", help="comma-separated model keys, in arm order")
    compare.add_argument("--session")
    compare.add_argument(
        "--negative-control",
        action="store_true",
        help="compare one stored run against a copy of itself (a smoke check: b=c=0 by "
        "construction, so it proves the mode is wired, not that the harness is sound)",
    )
    compare.add_argument("--out")

    rank = with_root(
        sub.add_parser("rank", help="render a ranked table across every in-scope model")
    )
    rank.add_argument("--pack", required=True)
    rank.add_argument("--session")
    rank.add_argument(
        "--reference",
        help="a stored model key to anchor FR-8's optional reference-anchored Holm-Bonferroni "
        "family; omitted, the ranked table alone is rendered, no p-value anywhere in the report",
    )
    rank.add_argument(
        "--footprints",
        help="path to a JSON {modelKey: display string} map, passed through to the footprint "
        "column verbatim; never parsed as a number",
    )
    rank.add_argument("--out")

    side_by_side = with_root(
        sub.add_parser(
            "side-by-side",
            help="hosted and local chat models beside each other on one decision-point pack; "
            "with --missed, what one run got wrong on any chat pack",
        )
    )
    side_by_side.add_argument("--pack", required=True)
    side_by_side.add_argument(
        "--models", help="comma-separated model keys, in order; omitted, every chat model"
    )
    side_by_side.add_argument(
        "--missed",
        nargs="?",
        const="",
        metavar="RUN_ID",
        help="instead, on any chat pack: the missed items of one stored run, with question, "
        "expected answer and reply (the newest hosted run unless RUN_ID names one)",
    )

    index = with_root(sub.add_parser("index", help="the derived results/index.csv"))
    index.add_argument("action", choices=["rebuild"])

    models = with_root(sub.add_parser("models", help="models with stored results (FR-17a)"))
    models.add_argument("--tested", action="store_true", required=True)
    models.add_argument("--pack")
    models.add_argument("--role")

    attest = with_root(sub.add_parser("attest", help="write host.json, the operator-attested "
                                       "fingerprint half"))
    attest.add_argument("--api-base-url", default="http://localhost:1234")
    attest.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="key=value",
        dest="set_",
        help=f"one of {', '.join(hostinfo.ATTESTED_FIELD_NAMES)}, repeatable; unset fields are "
        "prompted for interactively",
    )

    validate = sub.add_parser(
        "validate", help="structural pack integrity — no LM Studio connection, no model catalog"
    )
    validate.add_argument("--pack", required=True, help="path to the pack directory")
    validate.add_argument(
        "--strict",
        action="store_true",
        help="not yet implemented (runner-spec §9) — refused with exit 2 rather than silently "
        "no-op",
    )

    run = with_root(
        sub.add_parser("run", help="one model x one pack; validates first and fails closed")
    )
    run.add_argument("--pack", required=True, help="pack id under packs/ (plan §3.3 convention)")
    arm = run.add_mutually_exclusive_group(required=True)
    arm.add_argument("--model", help="an LM Studio catalog id: a chat or embeddings arm")
    arm.add_argument(
        "--candidate",
        help="a candidate id under candidates/: a decision-model arm on the pack's decisions "
        "surface, or its handoff surface when the candidate has a handoffModel "
        "(typed-decision-models plan v1.3 §3.3)",
    )
    arm.add_argument(
        "--hosted-model",
        help="a hosted model, through the LLM gateway's simple key mode: only claude-haiku-5-5; "
        "sends the pack to Anthropic and costs money",
    )
    run.add_argument(
        "--limit-usd",
        help="with --hosted-model: the spending limit of this run in US dollars, in place of the "
        "owner's stored one; refused in an agent's session",
    )
    run.add_argument("--session")
    run.add_argument("--warmup", type=int, help="extra untimed warm-up calls, additive")
    run.add_argument("--first-call-timeout", type=float)
    run.add_argument("--request-timeout", type=float)

    with_root(
        sub.add_parser(
            "confirm-content",
            help="the owner confirms which packs a hosted run may send",
        )
    )

    return parser


def _report_path(root: Path, pack_id: str, infix: str = "") -> Path:
    """`reports/<pack-id><infix>-<date>-<n>.md`, `<n>` a two-digit same-day sequence (plan §3.5).

    A same-day re-run is the normal case while a pack is being developed, and silently overwriting
    the earlier comparison is the one behaviour a tool built around durable history must not have.
    """
    directory = root / "reports"
    directory.mkdir(parents=True, exist_ok=True)
    stamp = date.today().strftime("%Y%m%d")
    for n in range(1, 100):
        candidate = directory / f"{pack_id}{infix}-{stamp}-{n:02d}.md"
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"more than 99 comparisons for {pack_id} on {stamp}")


def _rank_report_path(root: Path, pack_id: str) -> Path:
    """`reports/<pack-id>-rank-<date>-<n>.md` — identical to `_report_path` (same two-digit,
    never-overwrites same-day sequence) but with a `-rank-` infix, so the consolidation step
    (catalog-sweep plan §3.5, `scripts/consolidate_sweep_reports.py`) can find "the ranked report"
    unambiguously and never picks up an ordinary two-arm `compare` report by accident."""
    directory = root / "reports"
    directory.mkdir(parents=True, exist_ok=True)
    stamp = date.today().strftime("%Y%m%d")
    for n in range(1, 100):
        candidate = directory / f"{pack_id}-rank-{stamp}-{n:02d}.md"
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"more than 99 rank reports for {pack_id} on {stamp}")


def _select_arms(
    runs: Sequence[RunResult], *, models: str | None, session: str | None, negative_control: bool
) -> list[RunResult]:
    candidates = list(runs)
    if session is not None:
        candidates = [r for r in candidates if r.sessionId == session]
    if models:
        wanted = [m.strip() for m in models.split(",") if m.strip()]
        # Keyed on `armKey` (typed-decision-models plan v1.3 §3.3): a candidate id names a
        # candidate arm, a model key a chat arm; the two are equal on every arm before it.
        by_key = {r.armKey: r for r in candidates}
        # A key with no stored run was silently dropped, which is how a user reached a one-arm
        # comparison — `--models cand,incumbnet` rendered a report asserting a reason that is
        # untrue of it. A typo in a model key is a usage error, not a comparison (review M-6).
        missing = [m for m in wanted if m not in by_key]
        if missing:
            raise UnknownModelKey(
                f"no stored run for {', '.join(repr(m) for m in missing)} in this pack "
                "(and session, if --session was given); "
                "`model-bench models --tested --pack <id>` lists what is stored"
            )
        candidates = [by_key[m] for m in wanted]
    elif not negative_control:
        # One arm per key, its newest run (the rule `--models` applies): file-name order is run id
        # order, `<packId>-<armKey>-<UTC start stamp>`, so a key's last run is its newest. Without
        # this the verdict paired a key against its own rerun and counting runs refused a
        # comparison `--models a,b` could not narrow.
        candidates = list({r.armKey: r for r in candidates}.values())
        if len(candidates) > 2:
            raise CompareArmCountError(
                f"compare without --models needs exactly two arms and found {len(candidates)} "
                f"({', '.join(r.armKey for r in candidates)}); --models a,b selects which arms "
                "to compare"
            )
    if negative_control and candidates:
        # Two copies of ONE record, deliberately. The mode's own `--help` text and the report's
        # first banner both say why this cannot fail (`-ml` §9) — the report said nothing at all
        # until review P3-4, and this comment claimed otherwise while it did.
        return [candidates[0], candidates[0]]
    return candidates


def _is_decision_point(manifest: Mapping[str, Any]) -> bool:
    """A decision-point pack is one whose manifest has a `decisionPoint` key, whatever its value
    (v1.3 §3.5) — the same test `packs` keys every decision-point refusal on."""
    return "decisionPoint" in manifest


def _earlier_candidates(run: RunResult, history: Sequence[RunResult]) -> tuple[str, ...]:
    """v1.3 §3.5's K for `run`, as the content hashes it counts: the distinct
    `candidateContentHash` values among `history`'s candidate runs (one pack, every version) with
    `run`'s `evalSetHash` and a `startedAt` strictly earlier than `run`'s, `run`'s own hash
    excluded — so a candidate edited in place under one `candidateId` counts as a new one, and a
    same-`startedAt` run is not earlier."""
    own = run.fingerprint.get("candidateContentHash")
    eval_set = run.fingerprint.get("evalSetHash")
    started = run.fingerprint.get("startedAt")
    return tuple(
        sorted(
            {
                str(other.fingerprint.get("candidateContentHash"))
                for other in history
                if other.fingerprint.get("candidateContentHash")
                and other.fingerprint.get("candidateContentHash") != own
                and other.fingerprint.get("evalSetHash") == eval_set
                and str(other.fingerprint.get("startedAt")) < str(started)
            }
        )
    )


def _resident_at_start(run: RunResult) -> bool:
    """Whether the run's decision model (`fingerprint.modelKey`) was resident when it started."""
    resident = run.fingerprint.get("residentModelsAtStart") or ()
    model = run.fingerprint.get("modelKey")
    return any(isinstance(e, Mapping) and e.get("id") == model for e in resident)


def _replicate_groups(
    runs: Sequence[RunResult], *, session: str, arm_keys: Sequence[str]
) -> dict[str, ReplicateGroup]:
    """Plan2 §3.6's replicate groups, one per candidate `armKey` in `arm_keys`: **every** run of
    that key in `session`, ordered by `startedAt` — never last-wins. `runs` is the pack's whole
    valid history, every session, because K reads it (v1.3 §3.5).

    Refuses (`DecisionPointUsageError`) a group holding more than one `candidateContentHash` — a
    file edited in place is a different candidate — and raises `UnknownModelKey` for a key with no
    run in the session. Each run's kind: `assumed` when `basis == "assumed"`; else `load` for the
    group's first non-assumed run, or one with no `residentModelsAtStart` entry whose `id` is its
    `modelKey`; else `same-load`. K is the earliest run's (`_earlier_candidates`)."""
    groups: dict[str, ReplicateGroup] = {}
    for key in arm_keys:
        members = sorted(
            (r for r in runs if r.sessionId == session and r.armKey == key),
            key=lambda r: str(r.fingerprint.get("startedAt")),
        )
        if not members:
            raise UnknownModelKey(f"no stored run for {key!r} in session {session!r}")
        hashes = {r.fingerprint.get("candidateContentHash") for r in members}
        if len(hashes) > 1:
            raise DecisionPointUsageError(
                f"candidate {key!r} has {len(hashes)} content hashes in session {session!r}: a "
                "candidate file edited in place is a different candidate; re-run it under a new "
                "candidateId (typed-decision-models plan2 §3.6)"
            )
        kinds: list[ReplicateKind] = []
        for run in members:
            if run.basis == "assumed":
                kinds.append("assumed")
            elif "load" not in kinds or not _resident_at_start(run):
                kinds.append("load")
            else:
                kinds.append("same-load")
        earlier = _earlier_candidates(members[0], runs)
        groups[key] = ReplicateGroup(
            runs=tuple(members),
            kind=tuple(kinds),
            loadCount=kinds.count("load"),
            k=len(earlier),
            earlierCandidates=earlier,
        )
    return groups


def _decision_point_arms(
    runs: Sequence[RunResult],
    *,
    manifest: Mapping[str, Any],
    models: str | None,
    session: str | None,
    negative_control: bool,
) -> tuple[RunResult | None, dict[str, ReplicateGroup]]:
    """Plan2 §3.6's arm set for `compare` on a decision-point pack: the chat arm's one run (or
    `None`) and one replicate group per candidate arm, in `--models` order. Every refusal is a
    `DecisionPointUsageError` (exit 2), and a key with no run in the session `UnknownModelKey`."""
    if negative_control:
        raise DecisionPointUsageError(
            "--negative-control is refused on a decision-point pack (plan2 §3.6)"
        )
    if session is None or not models:
        raise DecisionPointUsageError(
            "compare on a decision-point pack needs --session and --models: every replicate of "
            "each named arm in that session enters the bar, never a last-wins pick (plan2 §3.6)"
        )
    wanted = [m.strip() for m in models.split(",") if m.strip()]
    if len(set(wanted)) != len(wanted):
        raise DecisionPointUsageError(f"--models names an arm twice: {', '.join(wanted)}")
    in_session = [r for r in runs if r.sessionId == session]
    missing = [m for m in wanted if not any(r.armKey == m for r in in_session)]
    if missing:
        raise UnknownModelKey(
            f"no stored run for {', '.join(repr(m) for m in missing)} in this pack and session "
            f"{session!r}; `model-bench models --tested --pack <id>` lists what is stored"
        )
    hosted = [m for m in wanted if any(r.armKey == m and is_hosted(r) for r in in_session)]
    if hosted:
        raise DecisionPointUsageError(
            f"{', '.join(hosted)} is a hosted arm, which no requirement bar takes; `side-by-side "
            "--pack <id>` shows hosted and local results together (simple-hosted-key §3.4)"
        )
    chat_keys = [
        m for m in wanted
        if not any(r.armKey == m and r.fingerprint.get("candidateId") for r in in_session)
    ]
    candidate_keys = [m for m in wanted if m not in chat_keys]
    if len(chat_keys) > 1:
        raise DecisionPointUsageError(
            f"--models names {len(chat_keys)} chat arms ({', '.join(chat_keys)}); a "
            "decision-point comparison takes at most one (plan2 §3.6)"
        )
    chat: RunResult | None = None
    if chat_keys:
        key = chat_keys[0]
        decision_point = manifest.get("decisionPoint")
        incumbent = decision_point.get("incumbent") if isinstance(decision_point, Mapping) else None
        if incumbent is not None and key != incumbent:
            raise DecisionPointUsageError(
                f"the chat arm {key!r} is not this speed-up pack's incumbent {incumbent!r} "
                "(plan2 §3.6)"
            )
        chat_runs = [r for r in in_session if r.armKey == key]
        if len(chat_runs) != 1:
            raise DecisionPointUsageError(
                f"session {session!r} holds {len(chat_runs)} runs of the chat arm {key!r}; the "
                "bar pairs every replicate with exactly one (plan2 §3.6)"
            )
        chat = chat_runs[0]
    groups = _replicate_groups(runs, session=session, arm_keys=candidate_keys)
    timeouts = {r.requestTimeoutSeconds for g in groups.values() for r in g.runs}
    if chat is not None:
        timeouts.add(chat.requestTimeoutSeconds)
    if len(timeouts) > 1:
        shown = ", ".join(
            "none recorded" if t is None else f"{t:g} s"
            for t in sorted(timeouts, key=lambda t: (t is not None, t or 0.0))
        )
        raise DecisionPointUsageError(
            f"the arms ran at different chat timeouts ({shown}); a bar compares arms at one "
            "(plan2 §3.2)"
        )
    return chat, groups


def _select_rank_arms(runs: Sequence[RunResult], *, session: str | None) -> list[RunResult]:
    """Every distinct arm with a stored run for this pack (and session, if given) — never a
    fixed arm count (catalog-sweep plan §3.3). `--session` filters exactly as `_select_arms`
    does; dedup then keeps the newest-stored run per `armKey` (equal to `modelKey` on every chat,
    embeddings and deterministic arm; the candidate id on a candidate run, so two candidates on
    one decision model stay two arms — impl review P6-n1) via the same last-value-wins
    dict-comprehension `_select_arms`'s own `--models` path already uses above — `load_history`
    returns records sorted oldest-first (`results.py`'s `sorted(directory.glob("*.json"))`), so
    the last occurrence of a key is the newest one. `rank_report` itself still refuses a
    duplicate `modelKey` (`DuplicateModelInReport`) as a backstop, not the mechanism."""
    candidates = list(runs)
    if session is not None:
        candidates = [r for r in candidates if r.sessionId == session]
    by_key = {r.armKey: r for r in candidates}
    return list(by_key.values())


def _hosted_not_shown(
    runs: Sequence[RunResult], arms: Sequence[RunResult]
) -> dict[str, list[str]]:
    """For each hosted arm, by run id, the ids of the other stored runs of its model on the same
    pack version and content that the arms leave out, from any session. One hosted run is one draw,
    so a report says that it shows one of several."""

    def subject(run: RunResult) -> tuple[Any, ...]:
        get = run.fingerprint.get
        return run.armKey, get("packVersion"), get("packContentHash")

    shown = {arm.runId for arm in arms}
    left_out = [r for r in runs if is_hosted(r) and r.runId not in shown]
    return {
        arm.runId: [r.runId for r in left_out if subject(r) == subject(arm)]
        for arm in arms
        if is_hosted(arm)
    }


def _side_by_side_runs(
    runs: Sequence[RunResult], *, version: str, content_hash: str, models: str | None
) -> SideBySideRuns:
    """The latest run per chat model, hosted or local, on this version and content of the pack.
    Candidates are not chat models. What that selection leaves out is returned with it."""
    chat = [r for r in runs if r.fingerprint.callSurface in ("chat", "hosted-chat")]
    on_pack: dict[str, list[RunResult]] = {}
    other_content: dict[str, int] = {}
    for run in sorted(chat, key=lambda r: (str(r.fingerprint.get("startedAt")), r.runId)):
        content = (run.fingerprint.get("packVersion"), run.fingerprint.get("packContentHash"))
        if content == (version, content_hash):
            on_pack.setdefault(run.armKey, []).append(run)
        else:
            other_content[run.armKey] = other_content.get(run.armKey, 0) + 1
    wanted = sorted(on_pack)
    if models is not None:
        wanted = [m.strip() for m in models.split(",") if m.strip()]
        if not wanted or len(set(wanted)) != len(wanted):
            raise SideBySideUsageError(f"--models needs one or more different keys, got {models!r}")
        if missing := [m for m in wanted if m not in on_pack]:
            detail = ", ".join(
                f"{m!r} ({other_content.get(m, 0)} on another version or content)" for m in missing
            )
            raise SideBySideUsageError(
                f"no stored chat-model run on the pack as it is now for {detail}; `model-bench "
                "models --tested --pack <id>` lists what is stored"
            )
        other_content = {m: n for m, n in other_content.items() if m in wanted}
    return SideBySideRuns(
        shown=tuple(on_pack[m][-1] for m in wanted),
        older={m: tuple(r.runId for r in on_pack[m][:-1]) for m in wanted if on_pack[m][:-1]},
        other_content=dict(sorted(other_content.items())),
    )


def _run_with_missed_items(
    runs: Sequence[RunResult], invalid: Sequence[InvalidRecord], *, run_id: str, pack: Pack
) -> RunResult:
    """The chat model's run that `--missed` names, or the newest hosted one. Refused when the pack
    is not the one that ran: questions and expected answers are read from the pack."""
    chat = [r for r in runs if r.fingerprint.callSurface in ("chat", "hosted-chat")]
    chat.sort(key=lambda r: (str(r.fingerprint.get("startedAt")), r.runId))
    hosted = [r for r in chat if is_hosted(r)]
    found = [r for r in chat if r.runId == run_id] if run_id else hosted[-1:]
    if not found:
        unreadable = len(invalid)
        raise SideBySideUsageError(
            (
                f"no stored run {run_id!r} of a chat model on {pack.packId}"
                if run_id
                else f"no stored hosted run on {pack.packId}"
            )
            + (f" ({unreadable} stored results cannot be read)" if unreadable else "")
        )
    [run] = found

    def content(of: RunResult) -> tuple[Any, Any]:
        return of.fingerprint.get("packVersion"), of.fingerprint.get("packContentHash")

    now = (pack.packVersion, pack.contentHash)
    if content(run) != now:
        version, ran_on = content(run)
        fitting = [r.runId for r in hosted if content(r) == now]
        raise SideBySideUsageError(
            f"{pack.packId} has changed since run {run.runId}: it ran on version {version}, "
            f"content {str(ran_on)[:8]}, and the pack is now version {now[0]}, content "
            f"{now[1][:8]}. Its questions and expected answers may differ, so nothing is shown. "
            + (
                f"Hosted runs on the pack as it is now: {', '.join(fitting)}"
                if fitting
                else "No hosted run on the pack as it is now is stored"
            )
        )
    return run


def _print_missed(args: argparse.Namespace, root: Path, pack: Pack) -> int:
    """`side-by-side --missed`: to the terminal only. Reads stored results and the pack."""
    if args.models is not None:
        raise SideBySideUsageError("--missed shows one run; name it with --missed RUN_ID")
    valid, invalid = load_history(root, packId=pack.packId)
    run = _run_with_missed_items(valid, invalid, run_id=args.missed, pack=pack)
    view = missed_view(run, pack=pack)
    try:
        print(view, flush=True)
    except BrokenPipeError:  # the reader closed `less` before the end
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
    return EXIT_OK


def _load_footprints(path: str | None) -> dict[str, str] | None:
    """`--footprints <path.json>`: a flat `{"<modelKey>": "<display string>"}` map, read from disk
    and passed through to `rank_report`'s `footprints` parameter verbatim — never parsed for a
    number (catalog-sweep plan §3.3). `None` when `--footprints` was not given, so every footprint
    cell renders `—`.

    A malformed *file* (unparseable JSON, or a JSON value that isn't an object) is a usage error,
    `RankUsageError` — the same shape `_gather_attested_fields` already uses for a bad `attest`
    input. A malformed *value* under a modelKey (a JSON number, object, or array) degrades to its
    own `str()` instead of raising — a wrong-looking display cell, never a computation error
    (plan §3.3, `analyst` review §2.4)."""
    if path is None:
        return None
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except OSError as exc:
        raise RankUsageError(f"--footprints {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise RankUsageError(f"--footprints {path}: not valid JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise RankUsageError(
            f"--footprints {path}: expected a JSON object, got {type(raw).__name__}"
        )
    return {str(k): v if isinstance(v, str) else str(v) for k, v in raw.items()}


def _cmd_compare(args: argparse.Namespace) -> int:
    root = Path(args.root)
    manifest = root / "packs" / args.pack / "pack.json"
    if not manifest.is_file():
        print(f"model-bench: no pack manifest at {manifest}", file=sys.stderr)
        return EXIT_BAD_PACK
    try:
        pack = pack_ref_from_manifest(manifest)
    except (PackConfigError, KeyError, ValueError) as exc:
        print(f"model-bench: invalid pack {args.pack}: {exc}", file=sys.stderr)
        return EXIT_BAD_PACK

    # The manifest's `packId`, not the pack **directory** name: they coincide by the §3.3
    # convention (`packs/<pack-id>/`) and nothing enforces it, so this was latent (review m-6).
    valid, invalid = load_history(root, packId=pack.packId)
    decision_point: DecisionPointPack | None = None
    replicates: dict[str, ReplicateGroup] = {}
    try:
        if _is_decision_point(json.loads(manifest.read_text(encoding="utf-8"))):
            # The bar section reads the pack itself: its labels and every item's stratum (v1.3
            # §3.5, impl review P16-n2), so a decision-point compare loads the whole pack.
            loaded = load_pack(manifest.parent)
            decision_point = DecisionPointPack.from_pack(loaded)
            chat, replicates = _decision_point_arms(
                valid,
                manifest=loaded.manifest,
                models=args.models,
                session=args.session,
                negative_control=args.negative_control,
            )
            arms = [chat] if chat is not None else []
        else:
            arms = _select_arms(
                valid,
                models=args.models,
                session=args.session,
                negative_control=args.negative_control,
            )
    except (UnknownModelKey, DecisionPointUsageError, CompareArmCountError) as exc:
        print(f"model-bench: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except (OSError, PackConfigError) as exc:
        print(f"model-bench: invalid pack {args.pack}: {exc}", file=sys.stderr)
        return EXIT_BAD_PACK
    try:
        markdown = compare_report(
            arms,
            pack=pack,
            invalid=invalid,
            negative_control=args.negative_control,
            decision_point=decision_point,
            replicates=replicates,
            hosted_not_shown=_hosted_not_shown(valid, arms),
        )
    except PackConfigError as exc:
        print(f"model-bench: invalid pack {args.pack}: {exc}", file=sys.stderr)
        return EXIT_BAD_PACK

    # The manifest's `packId`, not the pack **directory** name — the same distinction the
    # `load_history` call above draws, and the half Pass 1's m-6 left behind: `_report_path`'s
    # parameter is `pack_id` and its docstring promises `reports/<pack-id>-…` (review P3-14).
    target = Path(args.out) if args.out else _report_path(root, pack.packId)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(markdown, encoding="utf-8")
    print(markdown)
    print(f"wrote {target}")
    return EXIT_OK


def _cmd_rank(args: argparse.Namespace) -> int:
    """catalog-sweep plan §3.3: mirrors `_cmd_compare`'s structure — load the manifest, select
    every in-scope arm (never a fixed count), render, write to `reports/` **and** stdout."""
    root = Path(args.root)
    manifest = root / "packs" / args.pack / "pack.json"
    if not manifest.is_file():
        print(f"model-bench: no pack manifest at {manifest}", file=sys.stderr)
        return EXIT_BAD_PACK
    try:
        pack = pack_ref_from_manifest(manifest)
    except (PackConfigError, KeyError, ValueError) as exc:
        print(f"model-bench: invalid pack {args.pack}: {exc}", file=sys.stderr)
        return EXIT_BAD_PACK

    if _is_decision_point(json.loads(manifest.read_text(encoding="utf-8"))):
        # Plan2 §3.6: a ranked table over a decision-point pack would pick one run per arm and
        # rank candidate runs outside the replicate rule — an unrecorded selection on the bars.
        print(
            f"model-bench: rank is refused on decision-point pack {pack.packId}; use compare "
            "--session <id> --models <incumbent>,<candidate>... (plan2 §3.6)",
            file=sys.stderr,
        )
        return EXIT_USAGE

    try:
        footprints = _load_footprints(args.footprints)
    except RankUsageError as exc:
        print(f"model-bench: {exc}", file=sys.stderr)
        return EXIT_USAGE

    # Same `packId`-not-directory-name distinction `_cmd_compare` draws above (review m-6).
    valid, invalid = load_history(root, packId=pack.packId)
    arms = _select_rank_arms(valid, session=args.session)
    try:
        markdown = rank_report(
            arms,
            pack=pack,
            invalid=invalid,
            reference=args.reference,
            footprints=footprints,
            hosted_not_shown=_hosted_not_shown(valid, arms),
        )
    except PackConfigError as exc:
        print(f"model-bench: invalid pack {args.pack}: {exc}", file=sys.stderr)
        return EXIT_BAD_PACK
    except ValueError as exc:
        # `rank_report`'s own raise for an unknown/absent `--reference` model key (plan §3.3: "a
        # usage-shaped error at the rank_report/CLI boundary") and its `DuplicateModelInReport`
        # backstop (unreachable via this CLI path — `_select_rank_arms` already dedupes) both
        # land here; `PackConfigError` is caught first above since it is also a `ValueError`.
        print(f"model-bench: {exc}", file=sys.stderr)
        return EXIT_USAGE

    target = Path(args.out) if args.out else _rank_report_path(root, pack.packId)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(markdown, encoding="utf-8")
    print(markdown)
    print(f"wrote {target}")
    return EXIT_OK


def _cmd_side_by_side(args: argparse.Namespace) -> int:
    """`side-by-side` (docs/plans/simple-hosted-key.md §3.4). Its documented form is run from the
    repository root, so `--root` is resolved as for the other hosted commands."""
    root = _owner_root(args.root)
    try:
        loaded = load_pack(_pack_root(root, args.pack))
        if args.missed is not None:
            return _print_missed(args, root, loaded)
        if not _is_decision_point(loaded.manifest):
            raise SideBySideUsageError(
                f"side-by-side is for decision-point packs, and {loaded.packId} is not one; use "
                "compare or rank, or --missed for what a run got wrong"
            )
        pack = pack_ref_from_manifest(loaded.root / "pack.json")
        decision_point = DecisionPointPack.from_pack(loaded)
        valid, invalid = load_history(root, packId=pack.packId)
        runs = _side_by_side_runs(
            valid,
            version=pack.packVersion,
            content_hash=decision_point.contentHash,
            models=args.models,
        )
    except SideBySideUsageError as exc:
        print(f"model-bench: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except (OSError, PackConfigError, KeyError) as exc:
        print(f"model-bench: invalid pack {args.pack}: {exc}", file=sys.stderr)
        return EXIT_BAD_PACK
    markdown = side_by_side_report(runs, pack=pack, decision_point=decision_point, invalid=invalid)
    target = _report_path(root, pack.packId, "-side-by-side")
    target.write_text(markdown, encoding="utf-8")
    print(markdown)
    print(f"wrote {target}")
    return EXIT_OK


def _cmd_index(args: argparse.Namespace) -> int:
    print(rebuild_index(Path(args.root)))
    return EXIT_OK


def _cmd_models(args: argparse.Namespace) -> int:
    given = {"packId": args.pack, "role": args.role}
    hosted = models_with_stored_results(Path(args.root), callSurface="hosted-chat", **given)
    for key in models_with_stored_results(Path(args.root), **given):
        print(f"{key} {HOSTED_LABEL}" if key in hosted else key)
    return EXIT_OK


def _parse_set_flags(pairs: Sequence[str]) -> dict[str, str]:
    """`--set key=value`, repeated. Raises `AttestUsageError` on a malformed pair or an
    unrecognized key — `attested`'s four names are closed, not a place for a typo to silently add
    a fifth field `host.json`'s schema does not expect."""
    out: dict[str, str] = {}
    for raw in pairs:
        if "=" not in raw:
            raise AttestUsageError(f"--set expects key=value, got {raw!r}")
        key, _, value = raw.partition("=")
        if key not in hostinfo.ATTESTED_FIELD_NAMES:
            raise AttestUsageError(
                f"--set {key!r} is not one of {', '.join(hostinfo.ATTESTED_FIELD_NAMES)}"
            )
        out[key] = value
    return out


def _coerce_attested_value(name: str, raw: str) -> Any:
    """`hostRamGb` is a number and `otherResidentWorkloads` a list (plan §3.4.4's schema); the
    other two are free-form strings, taken verbatim."""
    if name == "hostRamGb":
        try:
            return int(raw)
        except ValueError as exc:
            raise AttestUsageError(f"--set hostRamGb: {raw!r} is not an integer") from exc
    if name == "otherResidentWorkloads":
        return [item.strip() for item in raw.split(",") if item.strip()]
    return raw


def _gather_attested_fields(args: argparse.Namespace) -> dict[str, Any]:
    """The four operator-attested fields: from `--set`, or prompted for interactively when a
    field is not named there (§3.6a: "Prompts for the four operator-attested fields, ...
    non-interactive `--set k=v`").

    Raises `AttestUsageError` — never `EOFError` — when stdin has nothing left to give a prompt
    (review Pass 13, P13-6): `--set` is §3.6a's own non-interactive route, so a partly-specified
    non-interactive invocation is normal usage, not abuse, and every field still unset is named in
    one message rather than failing prompt by prompt.
    """
    set_values = _parse_set_flags(args.set_)
    fields: dict[str, Any] = {}
    unset: list[str] = []
    for name in hostinfo.ATTESTED_FIELD_NAMES:
        if name in set_values:
            raw = set_values[name]
        else:
            try:
                raw = input(f"{name}: ")
            except EOFError:
                unset.append(name)
                continue
        fields[name] = _coerce_attested_value(name, raw)
    if unset:
        raise AttestUsageError(
            f"no more input to prompt with, and {', '.join(unset)} "
            f"{'was' if len(unset) == 1 else 'were'} never given via --set"
        )
    return fields


def _cmd_attest(args: argparse.Namespace) -> int:
    root = Path(args.root)
    try:
        attested = _gather_attested_fields(args)
    except AttestUsageError as exc:
        print(f"model-bench: {exc}", file=sys.stderr)
        return EXIT_USAGE

    client = LMStudio(args.api_base_url)
    try:
        path = hostinfo.attest(
            root, api_base_url=args.api_base_url, attested=attested, client=client
        )
    except hostinfo.AttestProbeFailed as exc:
        print(f"model-bench: {exc}", file=sys.stderr)
        return EXIT_LMSTUDIO_UNREACHABLE
    except hostinfo.HostInfoError as exc:
        # `attest()`'s own defensive re-validation (e.g. an empty `--api-base-url`) — a usage
        # problem with the arguments given, not an LM Studio reachability failure (review Pass 13,
        # P13-5: this previously escaped as an uncaught traceback, exit 1).
        print(f"model-bench: {exc}", file=sys.stderr)
        return EXIT_USAGE
    print(f"wrote {path}")
    return EXIT_OK


def _cmd_validate(args: argparse.Namespace) -> int:
    """plan §3.6a's `validate` row: structural only — no LM Studio connection, no model catalog
    (`validate_pack`'s own docstring already states this scope, `packs.py` `:735-737`).

    `--strict` is named in §3.6a's table with no elaboration anywhere in the plan (runner-spec §9:
    "a genuine gap, not merely scattered"). Silently accepting it as a no-op is the one option the
    spec rules out, so it is a deliberate, documented deferral instead: refuse, don't pretend.
    """
    if args.strict:
        print(
            "model-bench: validate --strict: not implemented (its semantics are undecided, "
            "runner-spec §9); run `validate` without --strict",
            file=sys.stderr,
        )
        return EXIT_USAGE
    try:
        pack = load_pack(Path(args.pack))
    except (OSError, PackConfigError) as exc:
        print(f"model-bench: cannot load pack at {args.pack}: {exc}", file=sys.stderr)
        return EXIT_BAD_PACK
    problems = validate_pack(pack)
    if problems:
        for p in problems:
            print(p, file=sys.stderr)
        return EXIT_BAD_PACK
    print(f"{pack.packId} {pack.packVersion} ({pack.role}): valid")
    return EXIT_OK


def _pack_root(root: Path, pack_id: str) -> Path:
    """`packs/<pack-id>/` under `--root` (§3.3's `packs/<pack-id>/` convention) — `run`'s own
    resolution of a bare `--pack <id>`, the counterpart to `_cmd_compare`'s inline
    `root / "packs" / args.pack / "pack.json"` lookup one level up (manifest read vs. full load)."""
    return root / "packs" / pack_id


def _owner_root(given: str) -> Path:
    """`--root` for the hosted commands and `side-by-side`, which are run from the repository root
    (`docs/plans/simple-hosted-key.md` §3.4, §5): with no `packs/` in the working directory the
    default is this component's own folder."""
    if given == "." and not Path("packs").is_dir():
        return Path(__file__).resolve().parents[1]
    return Path(given)


def _load_hosted() -> ModuleType:
    """`modelbench.hosted`, which needs the gateway. Imported here only, so nothing else does."""
    try:
        from modelbench import hosted
    except ModuleNotFoundError as exc:
        if (exc.name or "").split(".")[0] != "llmgateway":
            raise
        raise RunRefused(
            "hosted use needs the LLM gateway, which is not installed here. Run "
            "`model-bench/setup.sh --with-gateway` once.",
            exitCode=EXIT_BAD_PACK,
        ) from None
    return hosted


def _cmd_run_hosted(
    args: argparse.Namespace, pack: Pack, root: Path, options: Mapping[str, Any] | None
) -> int:
    """`run --hosted-model` (`docs/plans/simple-hosted-key.md` §3.4), after the pack is validated.
    `--model` always means LM Studio, and nothing here contacts it."""
    if args.warmup is not None or args.first_call_timeout is not None:
        print(
            "model-bench: --warmup and --first-call-timeout are for a local model, which is "
            "loaded first",
            file=sys.stderr,
        )
        return EXIT_USAGE
    timeout = args.request_timeout
    if timeout is not None and not 0 < timeout < math.inf:
        print("model-bench: --request-timeout must be a positive number", file=sys.stderr)
        return EXIT_USAGE
    cfg = RunConfig(
        modelKey=args.hosted_model,
        sessionId=args.session,
        referenceKey=None,
        requestTimeoutSeconds=timeout,
    )
    try:
        hosted = _load_hosted()
        limit = None
        if args.limit_usd is not None:
            try:
                limit = hosted.parse_usd(args.limit_usd)
            except ValueError:
                print(
                    "model-bench: --limit-usd must be an amount in US dollars, 0 or more",
                    file=sys.stderr,
                )
                return EXIT_USAGE
        run, disclosures = hosted.run_hosted_pack(
            pack, cfg, root=root, run_limit_nanousd=limit, client_options=options
        )
    except RunRefused as exc:
        print(f"model-bench: {exc}", file=sys.stderr)
        return exc.exitCode
    print(f"stored: {store(run, root)}")
    return _report_dispatch_failures(disclosures)


def _report_dispatch_failures(disclosures: Sequence[DispatchFailureDisclosure]) -> int:
    """The dispatch-failure note §4(d)'s funnel-head block, after the record was written."""
    if not disclosures:
        return EXIT_OK
    print("PACK DISPATCH FAILURES")
    for d in disclosures:
        print(f"  {d.scriptId} turn {d.turn}: {d.tool} — {d.reason}")
    return EXIT_BAD_PACK


def _cmd_confirm_content(args: argparse.Namespace) -> int:
    try:
        _load_hosted().confirm_packs(_owner_root(args.root))
    except RunRefused as exc:
        print(f"model-bench: {exc}", file=sys.stderr)
        return exc.exitCode
    return EXIT_OK


def _cmd_run(args: argparse.Namespace, hosted_options: Mapping[str, Any] | None = None) -> int:
    """plan §3.6a's `run` row (`:1918`): "calls validate first and fails closed" (spec §6.2).

    Every deeper refusal — LM Studio unreachable, the `callSurface`/catalog-`type` cross-check, the
    tool-calling eligibility gate, a stale attestation — is `run_pack`'s own capture-order logic
    (`runner.py`, already covered by its own offline suite); this wraps it: load the pack, validate
    it, build the `LMStudio` client from `host.json`'s own `apiBaseUrl` (`run` takes no
    `--api-base-url` of its own — §3.6a's flag list has none), and map `RunRefused` plus the
    dispatch-failure funnel onto §3.6a's exit codes.
    """
    hosted_run = args.hosted_model is not None
    if args.limit_usd is not None and not hosted_run:
        print("model-bench: --limit-usd is for a run with --hosted-model", file=sys.stderr)
        return EXIT_USAGE
    root = _owner_root(args.root) if hosted_run else Path(args.root)
    try:
        pack = load_pack(_pack_root(root, args.pack))
    except (OSError, PackConfigError) as exc:
        print(f"model-bench: cannot load pack {args.pack}: {exc}", file=sys.stderr)
        return EXIT_BAD_PACK

    problems = validate_pack(pack)
    if problems:
        for p in problems:
            print(p, file=sys.stderr)
        return EXIT_BAD_PACK

    if hosted_run:
        return _cmd_run_hosted(args, pack, root, hosted_options)

    try:
        host = hostinfo.read_host_info(root)
    except hostinfo.HostInfoError as exc:
        print(f"model-bench: {exc}", file=sys.stderr)
        return EXIT_FINGERPRINT

    lmstudio = LMStudio(host["apiBaseUrl"])
    cfg = RunConfig(
        modelKey=args.model,
        candidateId=args.candidate,
        sessionId=args.session,
        referenceKey=None,  # the field stays on `RunConfig`; `run` has no `--reference`
        warmupExtra=args.warmup or 0,
        firstCallTimeoutSeconds=args.first_call_timeout or 300.0,
        # `None` when absent (or 0, as before): `run_pack` resolves the default, or the decision-
        # point pin and its refusal (typed-decision-models plan2 §3.2).
        requestTimeoutSeconds=args.request_timeout or None,
    )
    try:
        run, disclosures = run_pack(pack, cfg, lmstudio=lmstudio, root=root)
    except RunRefused as exc:
        print(f"model-bench: {exc}", file=sys.stderr)
        return exc.exitCode

    path = store(run, root)  # raises InvalidFingerprint on a runner defect — no bypass anywhere
                              # (plan §3.4.5 point 1); deliberately uncaught here.
    print(f"stored: {path}")

    # S3 spec §3.3/§7.2 — the deterministic-arm hook: `getattr`-guarded exactly like `prime`/
    # `embed_text` (§3.2), so this is a no-op for any role whose scorer has no `deterministic_arm`
    # (every role but `embedder`, today), and skipped outright for `tool-caller`, which resolves
    # its scorer through `_load_conversation_scorer`, a different function this hook does not
    # touch. `_load_item_scorer` itself is not expected to fail here in production — a non-
    # `tool-caller` role's `run_pack` call above already resolved the same pack's scorer inside
    # `_drive_single_call_items`, so `run_pack` would already have raised `RunRefused` and this
    # line would never be reached — but this optional, additive step degrades to a no-op rather
    # than crashing an already-successfully-stored `run` if it ever does.
    if pack.role != "tool-caller":
        try:
            scorer = _load_item_scorer(pack)
        except RunRefused:
            scorer = None
        deterministic_arm = getattr(scorer, "deterministic_arm", None)
        if deterministic_arm is not None:
            arm_run = deterministic_arm(pack=pack, session_id=cfg.sessionId)
            arm_path = store(arm_run, root)
            print(f"stored (deterministic arm): {arm_path}")

    return _report_dispatch_failures(disclosures)


def main(
    argv: Sequence[str] | None = None, *, hosted_options: Mapping[str, Any] | None = None
) -> int:
    """`hosted_options` go to the gateway's client, for tests and a test launcher only: no option
    or environment variable reaches them (`docs/plans/simple-hosted-key.md` §6)."""
    parser = _build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:
        return EXIT_USAGE if exc.code else EXIT_OK

    if args.command == "compare":
        return _cmd_compare(args)
    if args.command == "rank":
        return _cmd_rank(args)
    if args.command == "side-by-side":
        return _cmd_side_by_side(args)
    if args.command == "index":
        return _cmd_index(args)
    if args.command == "models":
        return _cmd_models(args)
    if args.command == "attest":
        return _cmd_attest(args)
    if args.command == "validate":
        return _cmd_validate(args)
    if args.command == "run":
        return _cmd_run(args, hosted_options)
    if args.command == "confirm-content":
        return _cmd_confirm_content(args)
    return EXIT_USAGE  # pragma: no cover - argparse rejects unknown commands first
