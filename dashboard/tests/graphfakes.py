"""Test doubles and tree builders for the read plumbing and the waiting check (D4a)."""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from coordgraph.views import Q_PAUSED, Q_REVIEWS

from dashboard.checks.waiting import Q_READY

WRITE_WORDS = re.compile(r"\b(CREATE|MERGE|DELETE|SET|REMOVE|DROP|CALL)\b", re.IGNORECASE)


class FakeResult:
    """What `coordgraph.views.records` reads: `.header` and `.result_set`."""

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        names = list(rows[0]) if rows else []
        self.header = [[1, n] for n in names]
        self.result_set = [[r[n] for n in names] for r in rows]


class FakeGraph:
    """A graph double with the two entry points the real client has.

    `ro_query` rejects write text like the server's `GRAPH.RO_QUERY`; `query` exists only so a
    test can prove the wrapper never forwards to it.
    """

    def __init__(
        self,
        paused: list[dict] | None = None,
        ready: list[dict] | None = None,
        reviews: list[dict] | None = None,
    ) -> None:
        self.answers = {Q_PAUSED: paused or [], Q_READY: ready or [], Q_REVIEWS: reviews or []}
        self.ro_calls: list[tuple[str, Mapping | None, int | None]] = []
        self.write_calls: list[str] = []

    def ro_query(self, q: str, params: Mapping | None = None, timeout: int | None = None):
        self.ro_calls.append((q, params, timeout))
        if WRITE_WORDS.search(q):
            raise RuntimeError("write rejected by RO_QUERY")
        return FakeResult(self.answers.get(q, []))

    def query(self, q: str, params: Mapping | None = None):  # pragma: no cover - must stay unused
        self.write_calls.append(q)
        raise AssertionError("a write entry point was used")


def doc(status: str = "active", extra: str = "", body: str = "text") -> str:
    """A family document: H1, the one-line header, a body."""
    header = f"> **Status:** {status} · **Owner:** `analyst` · **Tracks:** —{extra}"
    return f"# Title\n\n{header}\n\n{body}\n"


def build(root: Path, files: Mapping[str, str]) -> Path:
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    return root


def review_row(path: str, verdict: str = "needs changes", pass_no: int = 1) -> dict:
    comp = path.split("/")[0] if not path.startswith("docs/") else "root"
    return {
        "component": comp,
        "path": path,
        "pass": pass_no,
        "verdict": verdict,
        "syncedAt": 1,
    }


def req_row(path: str, status: str = "Ready for design") -> dict:
    comp = path.split("/")[0] if not path.startswith("docs/") else "root"
    return {"component": comp, "path": path, "status": status, "syncedAt": 1}


def paused_row(
    unit: str = "U1",
    question: str | None = "which port?",
    path: str = "a/docs/plans/x-coordination.md",
    asked: str | None = "2026-12-01",
    status_text: str | None = "relayed",
) -> dict:
    return {
        "component": path.split("/")[0],
        "path": path,
        "key": f"{path}#{unit}",
        "unit": unit,
        "statusText": status_text,
        "question": question,
        "askedOn": asked,
        "syncedAt": 1,
    }
