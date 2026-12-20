"""Regenerate `tests/fixtures/state_kinds.json`, `state_kinds_unreadable.json` (restyle R1) and
`state_drift.json` (guidance round G1: hostile file names in `paths`).

The page leads each row with a short label and puts the path or ref on a secondary line, so it
depends on the title shape and the `detail` keys of every finding kind. A hand-written fixture
would hide a producer rewording; this one runs the real collectors (waiting, blocked, drift,
probe, seams, notices) over the test doubles and through the real `compose`.

    python tests/gen_fixtures.py          # rewrite the file
    pytest tests/test_web_page.py         # fails if a file differs from a fresh run
"""

# ruff: noqa: E501
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from coordfakes import ScriptedGraph, StubRegistry, item, sha, unit  # noqa: E402
from coordgraph import drift as cg_drift  # noqa: E402
from coordgraph.identity import Identity  # noqa: E402
from fakes import FakeCheck  # noqa: E402
from graphfakes import FakeGraph, build, doc, paused_row, req_row, review_row  # noqa: E402

from dashboard.checks import drift as dash_drift  # noqa: E402
from dashboard.checks.blocked import collect_blocked  # noqa: E402
from dashboard.checks.drift import collect_drift  # noqa: E402
from dashboard.checks.probe_resp import unhealthy_result  # noqa: E402
from dashboard.checks.waiting import collect_waiting  # noqa: E402
from dashboard.compose import compose  # noqa: E402
from dashboard.model import CheckResult  # noqa: E402
from dashboard.registry import SeamsEnabledCheck  # noqa: E402

TARGET = HERE / "fixtures" / "state_kinds.json"
TARGET_UNREADABLE = HERE / "fixtures" / "state_kinds_unreadable.json"
TARGET_DRIFT = HERE / "fixtures" / "state_drift.json"
NOW = 1000.0
AGE = 3.5

LEDGER = "claude/docs/plans/connected-code-graph-egress-spec3-indexer-security-coordination.md"
REQUIREMENT = "docs/requirements/connected-code-graph-egress-spec3-indexer-security-with-a-deliberately-long-slug.md"
REVIEW = "docs/reviews/connected-code-graph-egress-spec3-indexer-security-impl.md"
SUBJECT = "docs/plans/connected-code-graph-egress-spec3-indexer-security-impl.md"
BACKLOG = "a/docs/BACKLOG.md"
SYNCED = "a/docs/reviews/synced.md"
UNSYNCED = "a/docs/reviews/never-synced-by-the-graph.md"


def _review(i: int) -> str:
    return f"docs/reviews/topic-number-{i}.md"


def coordination_result(root: Path) -> CheckResult:
    build(
        root,
        {
            REVIEW: doc(body="Verdict: needs changes"),
            SUBJECT: doc("active"),
            **{_review(i): doc(body="Verdict: needs changes") for i in range(1, 7)},
            **{f"docs/plans/topic-number-{i}.md": doc("active") for i in range(1, 7)},
            SYNCED: doc(),
            UNSYNCED: doc(),
        },
    )
    questions = [
        paused_row(
            "U1",
            "Which database should the dashboard store its history in, and where should the file live?",
            path=LEDGER,
            asked="2026-12-19",
        ),
        paused_row("U2", "Is a 60 second freshness bound enough for the owner?", path=LEDGER),
        paused_row("U3", "Should the page follow the OS light/dark setting?", path=LEDGER),
    ]
    waiting_graph = FakeGraph(
        paused=questions,
        ready=[req_row(REQUIREMENT)],
        reviews=[review_row(REVIEW), *(review_row(_review(i)) for i in range(1, 7))],
    )
    waiting = collect_waiting(waiting_graph, root)

    units = [
        unit(LEDGER, "S1", "queued"),
        unit(LEDGER, "S2", "in-flight", needs=["connected-code-graph-egress-spec3-indexer-security:S1"]),
    ]
    items = [
        item(BACKLOG, "a:K-1", depends_on=["K-2"]),
        item(BACKLOG, "a:K-2", marker="🔵 proposed"),
    ]
    report = collect_blocked(
        ScriptedGraph(units=units, items=items),
        Identity(StubRegistry({"connected-code-graph-egress-spec3-indexer-security:S1", "K-2"})),
    )
    drift_graph = ScriptedGraph(sources=[[SYNCED, sha(root / SYNCED), 1, _parser_version()]])
    drift = collect_drift(drift_graph, root)
    return CheckResult(
        source="coordination",
        observed_at=NOW - AGE,
        findings=tuple([*waiting, *report.findings, *drift]),
        unreadable=None,
        coverage=report.coverage,
    )


def _parser_version():
    from coordgraph.parse.source import PARSER_VERSION

    return PARSER_VERSION


# Names a file may carry: the first ones are whole and get a command, the rest never reach `paths`.
DRIFT_NAMES = (
    ("docs/reviews/a;b.md", "changed", ""),
    ("docs/reviews/it's.md", "unsynced", ""),
    ("docs/reviews/x (y).md", "unsynced", ""),
    ("docs/reviews/$(touch X).md", "unsynced", ""),
    ("-x.md", "unsynced", ""),
    ("docs/reviews/a\u00adb.md", "unsynced", ""),
    ("docs/reviews/a\ue000b.md", "unsynced", ""),
    ("docs/reviews/a  b.md", "unsynced", ""),
    ("docs/reviews/a\nb.md", "unsynced", ""),
    ("docs/reviews/broken.md", "changed", "does not parse: boom"),
)


def drift_result(root: Path) -> CheckResult:
    report = cg_drift.DriftReport(
        len(DRIFT_NAMES),
        None,
        None,
        [cg_drift.SourceDrift(p, state, note=note) for p, state, note in DRIFT_NAMES],
    )
    with mock.patch.object(dash_drift.drift, "check", lambda *a, **k: report):
        findings = collect_drift(ScriptedGraph(), root)
    return CheckResult("coordination", NOW - AGE, tuple(findings), None)


def build_snapshot(coordination_unreadable: bool = False, drift_only: bool = False) -> dict:
    """Compose the whole snapshot; with the flag the coordination source cannot read its graph."""
    with tempfile.TemporaryDirectory() as tmp:
        if drift_only:
            coordination = drift_result(Path(tmp))
        else:
            coordination = coordination_result(Path(tmp))
    if coordination_unreadable:
        coordination = CheckResult("coordination", NOW - AGE, (), "graph-unreadable")
    seams = SeamsEnabledCheck().run()
    checks = {
        "coordination": FakeCheck("coordination", areas=("waiting", "execution")),
        "falkordb-dev": FakeCheck("falkordb-dev"),
        "falkor-chat": FakeCheck("falkor-chat", depends_on=("falkordb-dev",)),
        "cypher-mcp": FakeCheck("cypher-mcp"),
        "test-seams": FakeCheck("test-seams"),
    }
    results = {
        "coordination": coordination,
        "falkordb-dev": _at(unhealthy_result("falkordb-dev", "refused", clock=lambda: NOW - AGE)),
        "falkor-chat": _at(unhealthy_result("falkor-chat", "http-5xx", clock=lambda: NOW - AGE)),
        "cypher-mcp": CheckResult("cypher-mcp", NOW - AGE, (), "timeout"),
        "test-seams": CheckResult("test-seams", NOW - AGE, seams.findings, None),
    }
    return compose(results, checks, NOW)  # type: ignore[arg-type]


def _at(result: CheckResult) -> CheckResult:
    return result


def render(coordination_unreadable: bool = False, drift_only: bool = False) -> str:
    snap = build_snapshot(coordination_unreadable, drift_only)
    return json.dumps(snap, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def render_drift() -> str:
    return render(drift_only=True)


if __name__ == "__main__":
    TARGET.write_text(render(), encoding="utf-8")
    TARGET_UNREADABLE.write_text(render(True), encoding="utf-8")
    TARGET_DRIFT.write_text(render_drift(), encoding="utf-8")
    print(f"wrote {TARGET}, {TARGET_UNREADABLE} and {TARGET_DRIFT}")
