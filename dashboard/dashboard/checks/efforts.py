"""Efforts, their documents and their stage (plan `docs/plans/dashboard4.md` 2.2 to 2.4).

Pure: every function takes the registry `Identity`, the repo root and plain rows, and returns
values. Nothing here opens a connection, runs a process or writes; the two graph reads the facts
need (`Q_ALL_UNITS`, `blocked.Q_ITEMS`) are issued by the caller, which passes their rows in.

Efforts are the registered, non-retired features (FR-1). A document belongs to the efforts its
header (`Item:`, `Aliases:`, `Tracks:`) names, resolved through the registry; a document naming
no registered effort belongs to the effort sharing its slug (the "link rule"). Stage is the
furthest signal ever reached, except Archived, which is read now; Delivered needs a delivery
heading **and** nothing left open, so a partial-delivery heading can never hide an open effort.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from coordgraph.history import backlog_path_for, delivery_headings, find_id_tokens
from coordgraph.parse.header import parse_header
from coordgraph.scope import load_legacy_paths, scope_of

from dashboard.checks.blocked import FINISHED_WORD, Q_ITEMS, SourceUnreadable, marker_word
from dashboard.checks.waiting import (
    _CLOSED,
    _PRUNED_TOP,
    _component_of,
    _docs_dirs,
    _listing,
    _read_head,
    _safe_file,
    _slug_bases,
)
from dashboard.model import PROGRESS_KEYS, STAGES, Stage

ALL_KINDS = ("requirements", "plans", "test-plans", "test-reports", "reviews", "manuals")
HISTORY_MAX_BYTES = 16 * 1024 * 1024  # a longer file is read to here (later headings unseen)
BUILDING_TOKENS = frozenset({"in-flight", "paused", "delivered", "gated", "accepted"})
LIVE_TOKENS = frozenset({"queued", "in-flight", "paused"})
_PROGRESS_OF = {
    "accepted": "done",
    "in-flight": "inFlight",
    "paused": "inFlight",
    "delivered": "inFlight",
    "gated": "inFlight",
    "queued": "notStarted",
}

# Every unit of every ledger, archived included (an archived ledger still proves Building).
Q_ALL_UNITS = """MATCH (l:Ledger)-[:HAS_UNIT]->(u:Unit)
RETURN l.path AS path, coalesce(l.docStatus, '') AS ledgerStatus,
       u.statusToken AS status, u.needs AS needs
ORDER BY path, u.tableIdx, u.rowIdx"""

__all__ = [
    "ALL_KINDS",
    "Q_ALL_UNITS",
    "Q_ITEMS",
    "Assessment",
    "Doc",
    "Effort",
    "assess_efforts",
    "history_files",
    "matched_docs",
    "registered_efforts",
    "scan_docs",
    "slug_matches",
]


@dataclass(frozen=True)
class Effort:
    uid: str
    id: str
    slug: str | None
    title: str | None
    home: str
    candidates: frozenset[str]  # every string the registry stores this effort's identity under


@dataclass(frozen=True)
class Doc:
    path: str
    kind: str  # the `docs/<kind>` directory
    status: str | None  # the header's canonical Status token, None without a header
    efforts: frozenset[str]  # uids of the registered features its header names

    @property
    def is_ledger(self) -> bool:
        return self.kind == "plans" and PurePosixPath(self.path).stem.endswith("-coordination")


@dataclass(frozen=True)
class Assessment:
    effort: Effort
    docs: tuple[str, ...]
    ledgers: tuple[str, ...]
    stage: Stage | None
    progress: dict[str, int] | None  # None without unit rows
    blocked_recorded: bool
    delivery_heading: bool  # a delivery-shaped heading names it (the Delivered signal alone)

    @property
    def state(self) -> str:
        return {"Delivered": "delivered", "Archived": "archived"}.get(self.stage or "", "open")


# --- the efforts -------------------------------------------------------------------------------


def registered_efforts(identity: Any) -> list[Effort]:
    """Non-retired `F` items of the registry fold, by ID; raises when the registry is degraded."""
    if getattr(identity, "registry", None) is None:
        raise SourceUnreadable("registry-unreadable")
    out = [
        Effort(
            uid=item.uid,
            id=item.id,
            slug=item.slug,
            title=item.title,
            home=item.home,
            candidates=frozenset(identity.candidates(item.id, "")),
        )
        for item in identity.registry.state.items.values()
        if item.type == "F" and not item.retired
    ]
    return sorted(out, key=lambda e: e.id)


# --- documents and the link rule -----------------------------------------------------------------


def slug_matches(path: str, slug: str | None) -> bool:
    """The stem, minus at most one role suffix and trailing digits (or as written), is the slug."""
    return bool(slug) and slug in _slug_bases(path)


def _doc_scope(path: str, legacy_paths: Mapping[str, str]) -> str:
    comp = _component_of(path)
    backlog = f"{comp}/docs/BACKLOG.md" if comp else "docs/BACKLOG.md"
    return scope_of(backlog, legacy_paths) or ""


def _named_features(header: Any, scope: str, identity: Any) -> frozenset[str]:
    tokens = [*header.item_tokens, *header.alias_tokens, *find_id_tokens(header.tracks or "")]
    uids = set()
    for token in tokens:
        res = identity.resolve(token, scope)
        if res.state == "resolved" and res.type == "F" and res.uid:
            uids.add(res.uid)
    return frozenset(uids)


def scan_docs(root: Path | str, identity: Any) -> list[Doc]:
    """Every regular document under `<c>/docs/<kind>/*.md`, header read from its first 16 KiB."""
    root = Path(root)
    legacy_paths = load_legacy_paths(root)
    docs = []
    for rel_dir in _docs_dirs(root, ALL_KINDS):
        kind = rel_dir.rsplit("/", 1)[1]
        for name in _listing(root, rel_dir):
            path = f"{rel_dir}/{name}"
            text = _read_head(root, path)
            if text is None:
                continue
            header = parse_header(text)
            if header is None:
                docs.append(Doc(path, kind, None, frozenset()))
                continue
            scope = _doc_scope(path, legacy_paths)
            docs.append(
                Doc(path, kind, header.doc_status, _named_features(header, scope, identity))
            )
    return docs


def matched_docs(effort: Effort, docs: Iterable[Doc]) -> list[Doc]:
    """Documents whose header names the effort, else (naming none at all) its slug family."""
    return [
        d
        for d in docs
        if effort.uid in d.efforts or (not d.efforts and slug_matches(d.path, effort.slug))
    ]


# --- delivery headings ---------------------------------------------------------------------------


def history_files(root: Path | str) -> list[str]:
    """`docs/HISTORY.md`, `<top>/docs/HISTORY.md`, `<top>/kaizen/history.md` and
    `<top>/<sub>/kaizen/history.md` (the agents' own), regular files inside the root, sorted."""
    root = Path(root)
    found: set[str] = set()

    def probe(rel: str) -> None:
        if _safe_file(root, rel) is not None:
            found.add(rel)

    probe("docs/HISTORY.md")
    try:
        tops = [
            e.name
            for e in os.scandir(root)
            if e.is_dir(follow_symlinks=False)
            and not e.name.startswith(".")
            and e.name not in _PRUNED_TOP
        ]
    except OSError:
        tops = []
    for top in tops:
        probe(f"{top}/docs/HISTORY.md")
        probe(f"{top}/kaizen/history.md")
        try:
            subs = [e.name for e in os.scandir(root / top) if e.is_dir(follow_symlinks=False)]
        except OSError:
            subs = []
        for sub in subs:
            probe(f"{top}/{sub}/kaizen/history.md")
    return sorted(found)


def delivery_heading_efforts(
    root: Path | str, identity: Any, efforts: Sequence[Effort]
) -> frozenset[str]:
    """Uids of the efforts a delivery-shaped heading of some history file names, by candidates."""
    root = Path(root)
    legacy_paths = load_legacy_paths(root)
    owners: dict[str, set[str]] = {}
    for effort in efforts:
        for cand in effort.candidates:
            owners.setdefault(cand, set()).add(effort.uid)
    hit: set[str] = set()
    for rel in history_files(root):
        path = _safe_file(root, rel)
        if path is None:
            continue
        backlog = backlog_path_for(rel)
        scope = (scope_of(backlog, legacy_paths) if backlog else None) or ""
        with open(path, "rb") as fh:
            text = fh.read(HISTORY_MAX_BYTES).decode("utf-8", "replace")
        for heading in delivery_headings(text):
            for token in heading.tokens:
                for cand in identity.candidates(token, scope):
                    hit |= owners.get(cand, set())
    return frozenset(hit)


# --- stage and facts -----------------------------------------------------------------------------


def _open_items(effort: Effort, items: Iterable[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """Open backlog items of the effort whose marker word is not `rejected`."""
    return [
        i
        for i in items
        if i.get("ref") in effort.candidates and marker_word(i.get("marker")) != FINISHED_WORD
    ]


def _progress(units: Sequence[Mapping[str, Any]]) -> dict[str, int] | None:
    if not units:
        return None
    counts = dict.fromkeys(PROGRESS_KEYS, 0)
    for u in units:
        counts[_PROGRESS_OF.get(u["status"], "other")] += 1
    return counts


def _stage(
    docs: Sequence[Doc],
    units: Sequence[Mapping[str, Any]],
    heading: bool,
    open_item: bool,
) -> Stage | None:
    if (
        docs
        and any(d.status == "archived" for d in docs)
        and all(d.status in _CLOSED for d in docs)
    ):
        return "Archived"
    live = any(u["ledgerStatus"] != "archived" and u["status"] in LIVE_TOKENS for u in units)
    reached: list[Stage] = []
    if any(d.kind == "requirements" for d in docs):
        reached.append("Requirements")
    if any(d.kind == "plans" and not d.is_ledger for d in docs):
        reached.append("Design")
    if any(u["status"] in BUILDING_TOKENS for u in units):
        reached.append("Building")
    if any(d.kind == "test-plans" for d in docs):
        reached.append("Testing")
    if heading and not open_item and not live:
        reached.append("Delivered")
    return max(reached, key=STAGES.index) if reached else None


def assess_efforts(
    root: Path | str,
    identity: Any,
    units: Iterable[Mapping[str, Any]],
    items: Iterable[Mapping[str, Any]],
) -> list[Assessment]:
    """One `Assessment` per registered effort.

    `units` are the rows of `Q_ALL_UNITS`, `items` the rows of `blocked.Q_ITEMS`."""
    root = Path(root)
    efforts = registered_efforts(identity)
    docs = scan_docs(root, identity)
    units, items = list(units), list(items)
    delivered = delivery_heading_efforts(root, identity, efforts)
    out = []
    for effort in efforts:
        mine = matched_docs(effort, docs)
        ledgers = tuple(d.path for d in mine if d.is_ledger)
        its_units = [u for u in units if u["path"] in ledgers]
        its_items = _open_items(effort, items)
        heading = effort.uid in delivered
        out.append(
            Assessment(
                effort=effort,
                docs=tuple(d.path for d in mine),
                ledgers=ledgers,
                stage=_stage(mine, its_units, heading, bool(its_items)),
                progress=_progress(its_units),
                blocked_recorded=any(u.get("needs") is not None for u in its_units)
                or any(i.get("dependsOn") is not None for i in its_items),
                delivery_heading=heading,
            )
        )
    return out
