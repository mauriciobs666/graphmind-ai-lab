"""A scripted coordination graph for the blocked, drift and assembly tests (D4b).

It answers, by query text, exactly the reads those checks issue: the unit list, the `Needs`
facts and need lookups of coordgraph's needs view, the item and dependency reads, and the two
reads of `drift.check`. Like the server's `GRAPH.RO_QUERY` it rejects write text, and `query`
exists only so a test can prove nothing calls it.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from coordgraph.needs_view import (
    Q_NEED_LEDGERS,
    Q_NEED_UNITS_ITEM,
    Q_NEED_UNITS_PATH,
    Q_NEED_UNITS_SLUG,
    Q_UNIT_NEEDS,
)
from coordgraph.views import Q_PAUSED, Q_REVIEWS, Q_UNITS
from graphfakes import WRITE_WORDS, FakeResult

from dashboard.checks.blocked import Q_DEP, Q_ITEMS
from dashboard.checks.efforts import Q_ALL_UNITS
from dashboard.checks.waiting import Q_READY
from dashboard.identity_ro import WILIB_REL, import_pinned_wilib

import_pinned_wilib(Path(__file__).resolve().parents[2] / WILIB_REL)
from wilib.resolve import ResolveError  # noqa: E402

DRIFT_SOURCES = "MATCH (s:Source) RETURN s.path, s.sha256, s.syncedAt, s.parserVersion"


class StubRegistry:
    """Resolves the legacy names it is given; anything else is unknown (never a crash)."""

    def __init__(self, known: set[str]) -> None:
        self.known = known

    def lookup(self, name: str) -> dict:
        if name not in self.known:
            raise ResolveError(f"unknown {name}", 4)
        return {"id": name, "uid": f"uid-{name}", "aliases": [], "retired": False, "type": "T"}

    def legacy_name(self, uid: str) -> str | None:
        return None


class Raw:
    """A result with only `.result_set`, the shape `drift.check` reads."""

    def __init__(self, rows: list[list[Any]]) -> None:
        self.result_set = rows


def unit(
    ledger: str,
    name: str,
    status: str = "queued",
    needs: list[str] | None = None,
    text: str | None = "ok",
    needs_error: str | None = None,
    item_id: str | None = None,
) -> dict[str, Any]:
    return {
        "ledger": ledger,
        "slug": ledger.rsplit("/", 1)[-1].removesuffix(".md").removesuffix("-coordination"),
        "name": name,
        "status": status,
        "needs": needs,
        "needs_error": needs_error,
        "text": text,
        "item_id": item_id,
        "key": f"{ledger}#{name}",
    }


def item(
    backlog: str,
    ref: str,
    marker: str = "🔵 proposed",
    depends_on: list[str] | None = None,
    open_: bool = True,
    scope: str | None = "a",
    title: str = "an item",
) -> dict[str, Any]:
    return {
        "path": backlog,
        "ref": ref,
        "scope": scope,
        "marker": marker,
        "title": title,
        "dependsOn": depends_on,
        "open": open_,
    }


class ScriptedGraph:
    def __init__(
        self,
        units: list[dict[str, Any]] | None = None,
        items: list[dict[str, Any]] | None = None,
        sources: list[list[Any]] | None = None,
        paused: list[dict] | None = None,
        ready: list[dict] | None = None,
        reviews: list[dict] | None = None,
        all_units: list[dict[str, Any]] | None = None,
    ) -> None:
        # rows of `efforts.Q_ALL_UNITS` (path, ledgerStatus, status, needs); default: `units`
        self.all_units = all_units
        self.units = units or []
        self.items = items or []
        self.sources = sources or []
        self.paused, self.ready, self.reviews = paused or [], ready or [], reviews or []
        self.ro_calls: list[str] = []
        self.write_calls: list[str] = []

    # one handler per statement text ------------------------------------------------------
    def _unit_rows(self, u: dict[str, Any]) -> dict[str, Any]:
        return {
            "key": u["key"],
            "ledgerPath": u["ledger"],
            "slug": u["slug"],
            "unitKey": u["name"],
            "unitLabel": u["name"],
            "status": u["status"],
            "itemId": u["item_id"],
            "statusText": u["text"],
            "tableIdx": 0,
            "rowIdx": 0,
        }

    def _answer(self, q: str, p: Mapping[str, Any]) -> Any:
        if q == Q_UNITS:
            return FakeResult(
                [
                    {
                        "component": u["ledger"].split("/")[0],
                        "path": u["ledger"],
                        "syncedAt": 1,
                        "key": u["key"],
                        "unit": u["name"],
                        "owner": "coder",
                        "status": u["status"],
                        "statusText": u["text"],
                        "agentId": None,
                        "deliverable": None,
                    }
                    for u in self.units
                ]
            )
        if q == Q_UNIT_NEEDS:
            return FakeResult(
                [
                    {
                        "key": u["key"],
                        "needs": u["needs"],
                        "needsError": u["needs_error"],
                        "component": u["ledger"].split("/")[0],
                    }
                    for u in self.units
                    if u["key"] in p["keys"]
                ]
            )
        if q == Q_NEED_UNITS_SLUG:
            return FakeResult(
                [
                    self._unit_rows(u)
                    for u in self.units
                    if u["slug"] == p["slug"] and p["unit"] in (u["name"],)
                ]
            )
        if q == Q_NEED_UNITS_PATH:
            return FakeResult(
                [
                    self._unit_rows(u)
                    for u in self.units
                    if u["ledger"] == p["path"] and p["unit"] == u["name"]
                ]
            )
        if q == Q_NEED_UNITS_ITEM:
            return FakeResult(
                [self._unit_rows(u) for u in self.units if u["item_id"] in p["candidates"]]
            )
        if q == Q_ALL_UNITS:
            if self.all_units is not None:
                return FakeResult(self.all_units)
            return FakeResult(
                [
                    {"path": u["ledger"], "ledgerStatus": "active", "status": u["status"],
                     "needs": u["needs"]}
                    for u in self.units
                ]
            )
        if q == Q_NEED_LEDGERS:
            return FakeResult([])
        if q == Q_ITEMS:
            return FakeResult(self.items)
        if q == Q_DEP:
            return FakeResult(
                [
                    {
                        "ref": i["ref"],
                        "path": i["path"],
                        "open": i["open"],
                        "marker": i["marker"],
                    }
                    for i in self.items
                    if i["ref"] in p["candidates"]
                ]
            )
        if q == DRIFT_SOURCES:
            return Raw(self.sources)
        if q == Q_PAUSED:
            return FakeResult(self.paused)
        if q == Q_READY:
            return FakeResult(self.ready)
        if q == Q_REVIEWS:
            return FakeResult(self.reviews)
        if "HAS_ITEM" in q or "[]->(c)" in q:  # drift's child read for a changed file
            return Raw([])
        raise AssertionError(f"unscripted read: {q[:80]}")

    def ro_query(self, q: str, params: Mapping | None = None, timeout: int | None = None):
        self.ro_calls.append(q)
        if WRITE_WORDS.search(q):
            raise RuntimeError("write rejected by RO_QUERY")
        return self._answer(q, params or {})

    def query(self, q: str, params: Mapping | None = None):  # pragma: no cover - must stay unused
        self.write_calls.append(q)
        raise AssertionError("a write entry point was used")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
