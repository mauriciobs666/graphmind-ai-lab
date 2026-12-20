"""Blocked work (FR-7, plan 3.1): a unit with an unmet `Needs`, an item whose `Depends on` is open.

`collect_blocked(graph, identity)` reads through a `ReadOnlyGraph` and the registry read of
`identity_ro`; it raises `SourceUnreadable("registry-unreadable")` when the registry is absent,
because without it every dependency would read as unknown, which is "nothing blocked".

Blocked unit: `statusToken` queued, paused or in-flight in a non-archived ledger, with `Needs`
recorded, and coordgraph's own derivation (`needs_view.needs_for`) saying `blocked`.
Blocked item (plan-defined: coordgraph derives it for units only): an open item whose marker
word is `proposed` or `in-progress`, with a recorded `Depends on` token that resolves to an
item still open and not `rejected` (a rejected one counts as finished; a deferred one still
blocks). A token that resolves to no item is unknown, never blocked, and is counted.

The coverage line states how many of the evaluated units and items record dependencies at all,
so an empty list is never read as a verified "nothing is blocked". N and M are counted over
exactly the set the rules above evaluate.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from coordgraph.needs_view import needs_for
from coordgraph.parse.backlog import STATUS_WORDS
from coordgraph.views import Q_UNITS, ro

from dashboard.checks.waiting import TITLE_CLIP, free_text, plain
from dashboard.model import Finding, ReasonClass

SOURCE = "coordination"
UNIT_STATUSES = frozenset({"queued", "paused", "in-flight"})
ITEM_WORDS = frozenset({"proposed", "in-progress"})
FINISHED_WORD = "rejected"  # open in the graph, but counted as finished for a dependency

Q_ITEMS = """MATCH (b:Backlog)-[:HAS_ITEM]->(i:Item) WHERE i.open = true
RETURN b.path AS path, i.ref AS ref, i.scope AS scope, i.statusMarker AS marker,
       i.title AS title, i.dependsOn AS dependsOn
ORDER BY path, i.ord"""

Q_DEP = """MATCH (d:Item) WHERE d.ref IN $candidates
RETURN d.ref AS ref, d.backlogPath AS path, d.open AS open, d.statusMarker AS marker"""


class SourceUnreadable(Exception):
    """The source cannot be read; `reason` is a member of the closed `ReasonClass` set.

    The message is the class itself, never the underlying text (that goes to the log)."""

    def __init__(self, reason: ReasonClass) -> None:
        super().__init__(reason)
        self.reason: ReasonClass = reason


@dataclass(frozen=True)
class BlockedReport:
    findings: tuple[Finding, ...]
    coverage: tuple[str, ...]


@dataclass(frozen=True)
class _Hit:
    key: str
    path: str


def marker_word(marker: str | None) -> str | None:
    """The status word of a backlog marker, by the same rule coordgraph parses it with."""
    lowered = (marker or "").casefold()
    return next((w for w in STATUS_WORDS if w in lowered), None)


def _title(text: str) -> str:
    return text if len(text) <= TITLE_CLIP else text[: TITLE_CLIP - 1] + "…"


def _units(graph: Any, identity: Any) -> tuple[list[Finding], int, int, int]:
    """(findings, units evaluated, units with needs recorded, units with an unresolvable need)."""
    rows = [r for r in ro(graph, Q_UNITS) if r["status"] in UNIT_STATUSES]
    needs = needs_for(graph, identity, [_Hit(r["key"], r["path"]) for r in rows])
    findings: list[Finding] = []
    recorded = unresolved = 0
    for r in rows:
        n = needs.get(r["key"])
        if n is None or n.status.state == "not-recorded":
            continue
        recorded += 1
        if n.status.state == "unresolvable":
            unresolved += 1
        if n.status.state != "blocked":
            continue
        unmet = [
            res.reason or tok
            for tok, res in zip(n.tokens, n.status.results, strict=True)
            if res.state == "unmet"
        ]
        unit = plain(r.get("unit") or r["key"], 120)
        findings.append(
            Finding.create(
                area="execution",
                kind="blocked-unit",
                key=str(r["key"]),
                title=_title(f"{unit}: blocked by {plain(', '.join(unmet), 120)}"),
                source=SOURCE,
                detail={
                    "ledger": plain(r["path"]),
                    "unit": unit,
                    "status": plain(r["status"]),
                    "status text": free_text(r.get("statusText") or ""),
                    "needs": plain(", ".join(n.tokens)),
                    "waiting on": plain("; ".join(unmet)),
                },
            )
        )
    return findings, len(rows), recorded, unresolved


def _dependencies(
    graph: Any, identity: Any, row: Mapping[str, Any], cache: dict[tuple[str, ...], list[dict]]
) -> tuple[list[str], int]:
    """(open blockers as 'ref (backlog)', count of tokens that resolve to no item)."""
    blockers: list[str] = []
    unknown = 0
    for token in row["dependsOn"] or []:
        candidates = tuple(sorted(identity.resolve(token, row.get("scope") or "").candidates))
        if candidates not in cache:
            cache[candidates] = ro(graph, Q_DEP, {"candidates": list(candidates)})
        found = [
            d
            for d in cache[candidates]
            if not (d["ref"] == row["ref"] and d["path"] == row["path"])
        ]
        if not found:
            unknown += 1
            continue
        blocking = [
            d for d in found if d["open"] is True and marker_word(d["marker"]) != FINISHED_WORD
        ]
        blockers += [f"{d['ref']} ({d['path']})" for d in blocking[:1]]
    return blockers, unknown


def _items(graph: Any, identity: Any) -> tuple[list[Finding], int, int, int]:
    """(findings, items evaluated, items with `Depends on` recorded, unresolved tokens)."""
    rows = [r for r in ro(graph, Q_ITEMS) if marker_word(r["marker"]) in ITEM_WORDS]
    findings: list[Finding] = []
    recorded = unknown = 0
    cache: dict[tuple[str, ...], list[dict]] = {}
    for r in rows:
        if r["dependsOn"] is None:
            continue
        recorded += 1
        blockers, missing = _dependencies(graph, identity, r, cache)
        unknown += missing
        if not blockers:
            continue
        ref = plain(r["ref"], 120)
        findings.append(
            Finding.create(
                area="execution",
                kind="blocked-item",
                key=f"{r['path']}#{r['ref']}",
                title=_title(f"{ref}: blocked by {plain(', '.join(blockers), 120)}"),
                source=SOURCE,
                detail={
                    "backlog": plain(r["path"]),
                    "ref": ref,
                    "title": free_text(r.get("title") or ""),
                    "status": plain(r["marker"]),
                    "depends on": plain(", ".join(r["dependsOn"])),
                    "waiting on": plain("; ".join(blockers)),
                },
            )
        )
    return findings, len(rows), recorded, unknown


def _coverage(
    units: tuple[int, int], items: tuple[int, int], unresolved_units: int, unknown_tokens: int
) -> tuple[str, ...]:
    lines = [
        f"Needs recorded on {units[0]} of {units[1]} units; "
        f"Depends on recorded on {items[0]} of {items[1]} items"
    ]
    if unresolved_units or unknown_tokens:
        lines.append(
            f"{unresolved_units} unit(s) and {unknown_tokens} item dependency token(s) "
            "could not be resolved (not counted as blocked)"
        )
    return tuple(lines)


def collect_blocked(graph: Any, identity: Any) -> BlockedReport:
    """Blocked units and items plus the coverage line; raises if the graph or registry fails."""
    if getattr(identity, "registry", None) is None:
        raise SourceUnreadable("registry-unreadable")
    unit_findings, u_total, u_recorded, u_unresolved = _units(graph, identity)
    item_findings, i_total, i_recorded, i_unknown = _items(graph, identity)
    coverage = _coverage((u_recorded, u_total), (i_recorded, i_total), u_unresolved, i_unknown)
    return BlockedReport(tuple([*unit_findings, *item_findings]), coverage)
