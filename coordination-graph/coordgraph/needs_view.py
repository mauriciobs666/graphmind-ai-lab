"""`unit --needs`: a unit's `Needs` cell as met / unmet / unresolvable (GAL-F0036; plan3 section 3.4, AC-3, AC-4).

Read side only: this module imports `identity` and is itself imported lazily by `views`, so the sync path
never loads it. `NeedReads` answers the four reads `identity.resolve_need` asks (graph note 7.3/7.6) through
`RO_QUERY`; `needs_for` fetches the `Needs` facts of the units found and folds each cell with
`identity.needs_status`. A need never copies another ledger's status.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .identity import LedgerRef, LedgerRow, NeedsStatus, UnitRow, needs_status
from .keys import norm_value
from .parse.ledger import parse_ledger
from .shapes import UNSCOPED

_COLS = """RETURN u.key AS key, u.ledgerPath AS ledgerPath, u.slug AS slug, u.unitKey AS unitKey,
       u.unitLabel AS unitLabel, u.statusToken AS status, u.itemId AS itemId, u.statusText AS statusText,
       u.tableIdx AS tableIdx, u.rowIdx AS rowIdx
ORDER BY u.ledgerPath, u.tableIdx, u.rowIdx"""

Q_UNIT_NEEDS = """MATCH (u:Unit) WHERE u.key IN $keys
RETURN u.key AS key, u.needs AS needs, u.needsError AS needsError, u.component AS component"""
Q_NEED_UNITS_ITEM = "MATCH (u:Unit) WHERE u.itemId IN $candidates\n" + _COLS
Q_NEED_UNITS_SLUG = ("MATCH (l:Ledger {slug: $slug})-[:HAS_UNIT]->(u:Unit)\n"
                     "WHERE u.unitKey = $unit OR u.unitLabel = $unit\n" + _COLS)
Q_NEED_UNITS_PATH = ("MATCH (l:Source {path: $path})-[:HAS_UNIT]->(u:Unit)\n"
                     "WHERE u.unitKey = $unit OR u.unitLabel = $unit\n" + _COLS)
Q_NEED_LEDGERS = """MATCH (l:Source) WHERE l.kind = 'ledger' AND l.itemId IN $candidates
OPTIONAL MATCH (l)-[:HAS_UNIT]->(u:Unit)
RETURN l.path AS path, l.slug AS slug, l.docStatus AS docStatus, count(u) AS units,
       sum(CASE WHEN u.statusToken = 'accepted' THEN 1 ELSE 0 END) AS accepted,
       l.component AS component, l.itemId AS itemId
ORDER BY path"""


def _unit(r) -> UnitRow:
    return UnitRow(r["key"], r["ledgerPath"], r["slug"], r["unitKey"], r["unitLabel"], r["status"],
                   r.get("itemId"), r.get("statusText"))


class NeedReads:
    """The reads of `resolve_need`, over a graph with `ro_query`."""

    def __init__(self, graph):
        self.graph = graph

    def _ro(self, query, params):
        from .views import ro  # noqa: PLC0415 - views imports this module lazily

        return ro(self.graph, query, params)

    def units_with_item(self, cands):
        return [_unit(r) for r in self._ro(Q_NEED_UNITS_ITEM, {"candidates": sorted(cands)})]

    def units_matching(self, slug, unit):
        return [_unit(r) for r in self._ro(Q_NEED_UNITS_SLUG, {"slug": norm_value(slug), "unit": norm_value(unit)})]

    def units_in_ledger(self, path, unit):
        return [_unit(r) for r in self._ro(Q_NEED_UNITS_PATH, {"path": path, "unit": norm_value(unit)})]

    def ledgers_carrying(self, cands):
        return [LedgerRow(r["path"], r["slug"], r["docStatus"], r["units"], r["accepted"], r.get("component"),
                          r.get("itemId")) for r in self._ro(Q_NEED_LEDGERS, {"candidates": sorted(cands)})]


def file_cell_reader(root: Path):
    """`read_cell` for `resolve_need`: an archived unit keeps no cell text in the graph, so its raw status
    cell comes from the ledger file; None when the file or the row is gone."""
    base = root.resolve()

    def read(u: UnitRow) -> str | None:
        try:
            path = (base / u.ledger_path).resolve()  # `..`, an absolute path and a symlink all land here
            if not path.is_relative_to(base):
                return None
            doc = parse_ledger(u.ledger_path, path.read_bytes())
        except Exception:  # noqa: BLE001 - a missing or unreadable file only loses the cell text
            return None
        return next((x.status_text for x in doc.units if x.key == u.key), None)

    return read


@dataclass(frozen=True)
class UnitNeeds:
    tokens: tuple[str, ...]
    status: NeedsStatus


def needs_for(graph, identity, hits, read_cell=None) -> dict[str, UnitNeeds]:
    """`{unit key: UnitNeeds}` for the units found; a unit the graph holds no `Needs` row for (an archived
    ledger mirrors none) is `not-recorded`."""
    if not hits:
        return {}
    from .views import ro  # noqa: PLC0415

    facts = {r["key"]: r for r in ro(graph, Q_UNIT_NEEDS, {"keys": [h.key for h in hits]})}
    reads = NeedReads(graph)
    out: dict[str, UnitNeeds] = {}
    for h in hits:
        f = facts.get(h.key, {})
        needs = f.get("needs")
        ledger = LedgerRef(h.path, "", f.get("component") or UNSCOPED)  # `resolve_need` never reads the slug
        out[h.key] = UnitNeeds(tuple(needs or ()),
                               needs_status(needs, f.get("needsError"), ledger, identity, reads, read_cell))
    return out


def render_needs(n: UnitNeeds) -> list[str]:
    """The lines under one unit: the state, then each token's state and reason (or the missing facts)."""
    lines = [f"    needs: {n.status.state}"]
    if not n.status.results:
        lines += [f"      {r}" for r in n.status.reasons]
        return lines
    for tok, res in zip(n.tokens, n.status.results, strict=True):
        lines.append(f"      {tok}\t{res.state}" + (f"\t{res.reason}" if res.reason else ""))
    return lines
