"""Efforts, their documents and their stage (plan `docs/plans/dashboard4.md` 2.2 to 2.4).

Pure: every function takes the registry `Identity`, the repo root and plain rows, and returns
values. Nothing here opens a connection, runs a process or writes; the two graph reads the facts
need (`Q_ALL_UNITS`, `blocked.Q_ITEMS`) are issued by the caller, which passes their rows in.

Efforts are the registered, non-retired features (FR-1). A document belongs to the efforts its
header (`Item:`, `Aliases:`, `Tracks:`) names, resolved through the registry; a document naming
no registered effort belongs to the effort sharing its slug (the "link rule"). Stage is the
furthest signal ever reached, except Archived, which is read now; Delivered needs a delivery
heading **and** nothing left open, so a partial-delivery heading can never hide an open effort.

Stated limits (for the live spec):
- An open backlog item is the effort's when its ref is one of the effort's identity strings or
  a descendant (`<ID>-S01`). A feature ID cited only in an item's marker text
  (`teco:K-016 ... in-progress (GAL-F0053)`) does not count.
- A bare legacy ID in a header that does not resolve in the document's scope is tried in each
  home of its namespace and counts only when exactly one registered feature owns it.
- A header naming more than `MAX_EFFORTS_PER_DOC` efforts names none. A symlinked document is
  not read. A `<slug>-coordination` plan is a ledger only with a unit table or graph unit rows.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from coordgraph.history import backlog_path_for, delivery_headings, find_id_tokens
from coordgraph.parse.header import parse_header
from coordgraph.parse.ledger import map_columns
from coordgraph.parse.tables import find_tables
from coordgraph.scope import load_legacy_paths, scope_of

from dashboard.checks.blocked import FINISHED_WORD, Q_ITEMS, SourceUnreadable, marker_word
from dashboard.checks.waiting import (
    _CLOSED,
    _PRUNED_TOP,
    _ROLE_SUFFIXES,
    _component_of,
    _docs_dirs,
    _listing,
    _read_head,
    _safe_file,
    _slug_bases,
    open_regular,
)
from dashboard.model import PROGRESS_KEYS, STAGES, Stage

ALL_KINDS = ("requirements", "plans", "test-plans", "test-reports", "reviews", "manuals")
MAX_EFFORTS_PER_DOC = (
    8  # a header naming more efforts than this names none (no document blocks all)
)
# Real corpus (24 history files): largest 735 KiB, longest line 3,809 characters, longest `##`
# heading 362. A longer file is read to HISTORY_MAX_BYTES (later headings unseen); a longer line is
# cut to HISTORY_LINE_MAX before parsing (`delivery_headings` is quadratic in one line's length).
HISTORY_MAX_BYTES = 4 * 1024 * 1024
HISTORY_LINE_MAX = 8192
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
    "match_all",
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
    ledger_table: bool = False  # its first 16 KiB hold a unit table (`Unit` and `Status` columns)

    @property
    def named_ledger(self) -> bool:
        """Named like one (the rule the graph's file discovery uses); see `is_ledger`."""
        return self.kind == "plans" and PurePosixPath(self.path).stem.endswith("-coordination")

    def is_ledger(self, unit_paths: Collection[str]) -> bool:
        """A `<slug>-coordination` plan is a ledger when it holds a unit table or the graph has
        unit rows for it; `docs/plans/cross-initiative-coordination.md` is a plan."""
        return self.named_ledger and (self.ledger_table or self.path in unit_paths)


@dataclass(frozen=True)
class Assessment:
    effort: Effort
    docs: tuple[str, ...]
    ledgers: tuple[str, ...]
    stage: Stage | None
    progress: dict[str, int] | None  # None without unit rows
    blocked_recorded: bool
    delivery_heading: bool  # a delivery-shaped heading names it (the Delivered signal alone)
    plans: tuple[str, ...] = ()  # live main plans: in `plans/`, open, no role suffix

    @property
    def state(self) -> str:
        return {"Delivered": "delivered", "Archived": "archived"}.get(self.stage or "", "open")


class AssessmentList(list[Assessment]):
    """The assessments, one per registered effort; `timed_out` when the deadline cut the work."""

    timed_out: bool = False


def is_live_plan(doc: Doc) -> bool:
    """A main plan in force: in `plans/`, not closed, no role suffix (so not a ledger)."""
    return (
        doc.kind == "plans"
        and doc.status not in _CLOSED
        and not PurePosixPath(doc.path).stem.endswith(_ROLE_SUFFIXES)
    )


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


def _feature_uid(token: str, scope: str, identity: Any) -> str | None:
    """The registered feature a header token names, or None.

    A scheme ID or a legacy name resolves through the registry. A bare legacy ID that does not
    resolve in the document's scope (`K-030` in `claude/docs/...`, a scope that is no home of
    its namespace) is tried as `<home>:<ID>` for each home of its namespace and accepted only
    when exactly one registered feature owns it (none, or several, leave it unresolved)."""
    res = identity.resolve(token, scope)
    if res.state == "resolved":
        return res.uid if res.type == "F" and res.uid else None
    if res.route != "legacy-bare" or res.state not in {"unknown", "unminted", "ambiguous"}:
        return None
    homes = identity.registry.namespaces.get(token[:2], [])
    owners = set()
    for home in homes:
        qualified = identity.resolve(f"{home}:{token}", "")
        if qualified.state == "resolved" and qualified.type == "F" and qualified.uid:
            owners.add(qualified.uid)
    return owners.pop() if len(owners) == 1 else None


def _named_features(header: Any, scope: str, identity: Any) -> frozenset[str]:
    tokens = [*header.item_tokens, *header.alias_tokens, *find_id_tokens(header.tracks or "")]
    uids = {_feature_uid(token, scope, identity) for token in tokens} - {None}
    return frozenset(uids) if len(uids) <= MAX_EFFORTS_PER_DOC else frozenset()


def _has_unit_table(text: str) -> bool:
    for table in find_tables(text):
        cols = map_columns(table.header)
        if "unit" in cols and "status" in cols:
            return True
    return False


def scan_docs(
    root: Path | str, identity: Any, expired: Callable[[], bool] = lambda: False
) -> list[Doc]:
    """Every regular document under `<c>/docs/<kind>/*.md`, header read from its first 16 KiB.

    Stops (returning what it has) when `expired()` turns true; the caller must treat that as cut."""
    root = Path(root)
    legacy_paths = load_legacy_paths(root)
    real_root = root.resolve()
    docs = []
    for rel_dir in _docs_dirs(root, ALL_KINDS):
        kind = rel_dir.rsplit("/", 1)[1]
        for name in _listing(root, rel_dir):
            if expired():
                return docs
            path = f"{rel_dir}/{name}"
            if (root / path).resolve() != real_root / path:
                continue  # a symlink (even inside the root) would count the document twice
            text = _read_head(root, path)
            if text is None:
                continue
            header = parse_header(text)
            table = _has_unit_table(text) if path.endswith("-coordination.md") else False
            if header is None:
                docs.append(Doc(path, kind, None, frozenset(), table))
                continue
            scope = _doc_scope(path, legacy_paths)
            named = _named_features(header, scope, identity)
            docs.append(Doc(path, kind, header.doc_status, named, table))
    return docs


def matched_docs(effort: Effort, docs: Iterable[Doc]) -> list[Doc]:
    """Documents whose header names the effort, else (naming none at all) its slug family."""
    return [
        d
        for d in docs
        if effort.uid in d.efforts or (not d.efforts and slug_matches(d.path, effort.slug))
    ]


def match_all(efforts: Sequence[Effort], docs: Sequence[Doc]) -> dict[str, list[Doc]]:
    """`matched_docs` for every effort in one pass over the documents (documents keep their order).

    The documents are indexed once: by each effort uid their header names and, for those naming
    none, by each slug base of their stem; a lookup per effort replaces the pair loop."""
    by_uid: dict[str, list[int]] = {}
    by_base: dict[str, list[int]] = {}
    for i, d in enumerate(docs):
        for uid in d.efforts:
            by_uid.setdefault(uid, []).append(i)
        if not d.efforts:
            for base in _slug_bases(d.path):
                by_base.setdefault(base, []).append(i)
    out: dict[str, list[Doc]] = {}
    for e in efforts:
        idx = set(by_uid.get(e.uid, ()))
        if e.slug:
            idx.update(by_base.get(e.slug, ()))
        out[e.uid] = [docs[i] for i in sorted(idx)]
    return out


# --- delivery headings ---------------------------------------------------------------------------


def history_files(root: Path | str) -> list[str]:
    """`docs/HISTORY.md`, `<top>/docs/HISTORY.md`, `<top>/kaizen/history.md`,
    `<top>/<sub>/kaizen/history.md` (the agents' own) and `<top>/<sub>/docs/HISTORY.md` (a
    sub-component such as `skills/work-items`), regular files inside the root, sorted."""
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
            probe(f"{top}/{sub}/docs/HISTORY.md")
    return sorted(found)


def _bounded_lines(text: str) -> str:
    """The text with every line cut to `HISTORY_LINE_MAX` (the line count is unchanged)."""
    return "\n".join(line[:HISTORY_LINE_MAX] for line in text.splitlines())


def delivery_heading_efforts(
    root: Path | str,
    identity: Any,
    efforts: Sequence[Effort],
    expired: Callable[[], bool] = lambda: False,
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
        if expired():
            break
        path = _safe_file(root, rel)
        if path is None:
            continue
        backlog = backlog_path_for(rel)
        scope = (scope_of(backlog, legacy_paths) if backlog else None) or ""
        fh = open_regular(path)
        if fh is None:
            continue
        with fh:
            text = fh.read(HISTORY_MAX_BYTES).decode("utf-8", "replace")
        for heading in delivery_headings(_bounded_lines(text)):
            for token in heading.tokens:
                for cand in identity.candidates(token, scope):
                    hit |= owners.get(cand, set())
    return frozenset(hit)


# --- stage and facts -----------------------------------------------------------------------------


def _owns(effort: Effort, ref: object) -> bool:
    """A backlog ref is the effort's when it is one of its candidates or a descendant of one
    (`GAL-F0057-S01`; the hyphen keeps `GAL-F0005` apart from `GAL-F00050`)."""
    if not isinstance(ref, str):
        return False
    return ref in effort.candidates or any(ref.startswith(c + "-") for c in effort.candidates)


def _open_items(effort: Effort, items: Iterable[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """Open backlog items of the effort (itself or a story under it) whose marker word is not
    `rejected`. Stated limit: a feature ID cited only inside an item's marker text
    (`teco:K-016 ... in-progress (GAL-F0053)`) does not count."""
    return [
        i
        for i in items
        if _owns(effort, i.get("ref")) and marker_word(i.get("marker")) != FINISHED_WORD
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
    ledger_paths: Collection[str],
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
    if any(d.kind == "plans" and d.path not in ledger_paths for d in docs):
        reached.append("Design")
    if any(u["status"] in BUILDING_TOKENS for u in units):
        reached.append("Building")
    if any(d.kind == "test-plans" for d in docs):
        reached.append("Testing")
    if heading and not open_item and not live:
        reached.append("Delivered")
    return max(reached, key=STAGES.index) if reached else None


def _unrecorded(effort: Effort) -> Assessment:
    """What a cut-off assessment says about an effort: nothing recorded."""
    return Assessment(effort, (), (), None, None, False, False)


def assess_efforts(
    root: Path | str,
    identity: Any,
    units: Iterable[Mapping[str, Any]],
    items: Iterable[Mapping[str, Any]],
    deadline: float | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> AssessmentList:
    """One `Assessment` per registered effort.

    `units` are the rows of `Q_ALL_UNITS`, `items` the rows of `blocked.Q_ITEMS`. Past `deadline`
    (an absolute `clock()` reading) the work stops cooperatively and `timed_out` is set: a cut
    document scan or history read leaves every effort unrecorded (a partial scan could claim
    Archived), a cut effort loop leaves only the remaining efforts unrecorded."""
    root = Path(root)
    efforts = registered_efforts(identity)
    cut = False

    def expired() -> bool:
        nonlocal cut
        cut = cut or (deadline is not None and clock() >= deadline)
        return cut

    docs = scan_docs(root, identity, expired)
    units, items = list(units), list(items)
    delivered = frozenset() if cut else delivery_heading_efforts(root, identity, efforts, expired)
    out = AssessmentList()
    if cut:
        out.extend(_unrecorded(e) for e in efforts)
        out.timed_out = True
        return out
    unit_paths = {u["path"] for u in units}
    units_of: dict[str, list[Mapping[str, Any]]] = {}
    for u in units:
        units_of.setdefault(u["path"], []).append(u)
    matched = match_all(efforts, docs)
    for effort in efforts:
        if expired():
            out.append(_unrecorded(effort))
            continue
        mine = matched[effort.uid]
        ledgers = tuple(d.path for d in mine if d.is_ledger(unit_paths))
        its_units = [u for p in dict.fromkeys(ledgers) for u in units_of.get(p, ())]
        its_items = _open_items(effort, items)
        heading = effort.uid in delivered
        out.append(
            Assessment(
                effort=effort,
                docs=tuple(d.path for d in mine),
                ledgers=ledgers,
                stage=_stage(mine, ledgers, its_units, heading, bool(its_items)),
                progress=_progress(its_units),
                blocked_recorded=any(u.get("needs") is not None for u in its_units)
                or any(i.get("dependsOn") is not None for i in its_items),
                delivery_heading=heading,
                plans=tuple(d.path for d in mine if is_live_plan(d)),
            )
        )
    out.timed_out = cut
    return out
