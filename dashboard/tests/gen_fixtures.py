"""Regenerate `tests/fixtures/state_initiatives.json` and `state_initiatives_unreadable.json`
(initiatives page U1: a hand-built report through the real `compose`; the real check's own
output joins them in U4's parity test), `tests/fixtures/state_kinds.json`, `state_kinds_unreadable.json` (restyle R1) and
`state_drift.json` (guidance round G1: hostile file names in `paths`).

The page leads each row with a short label and puts the path or ref on a secondary line, so it
depends on the title shape and the `detail` keys of every finding kind. A hand-written fixture
would hide a producer rewording; this one runs the real collectors (waiting, blocked, drift,
probe, seams, spending, notices) over the test doubles and through the real `compose`.

    python tests/gen_fixtures.py          # rewrite the file
    pytest tests/test_web_page.py         # fails if a file differs from a fresh run
"""

# ruff: noqa: E501
from __future__ import annotations

import json
import sys
import tempfile
from dataclasses import replace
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
from spendrecord import Shop  # noqa: E402

from dashboard.checks import drift as dash_drift  # noqa: E402
from dashboard.checks.blocked import collect_blocked  # noqa: E402
from dashboard.checks.drift import collect_drift  # noqa: E402
from dashboard.checks.probe_resp import unhealthy_result  # noqa: E402
from dashboard.checks.shop_spend import ShopSpendCheck  # noqa: E402
from dashboard.checks.waiting import collect_waiting  # noqa: E402
from dashboard.compose import compose  # noqa: E402
from dashboard.model import (  # noqa: E402
    CheckResult,
    InitiativeCoverage,
    InitiativeRow,
    InitiativesReport,
)
from dashboard.registry import SeamsEnabledCheck  # noqa: E402

TARGET = HERE / "fixtures" / "state_kinds.json"
TARGET_UNREADABLE = HERE / "fixtures" / "state_kinds_unreadable.json"
TARGET_DRIFT = HERE / "fixtures" / "state_drift.json"
TARGET_INITIATIVES = HERE / "fixtures" / "state_initiatives.json"
TARGET_INITIATIVES_UNREADABLE = HERE / "fixtures" / "state_initiatives_unreadable.json"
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


def shop_spend_result(root: Path, unreadable: bool) -> CheckResult:
    """The real check on a record written by the shop's real code, or on a path without one."""
    path = root / "spend.sqlite3"
    if not unreadable:
        shop = Shop(path)
        shop.paid(5_020_000_000)
        shop.timed_out()
    return replace(ShopSpendCheck(path, path_is_set=unreadable).run(), observed_at=NOW - AGE)


def build_snapshot(coordination_unreadable: bool = False, drift_only: bool = False) -> dict:
    """Compose the whole snapshot; with the flag neither coordination nor spending is readable."""
    with tempfile.TemporaryDirectory() as tmp:
        if drift_only:
            coordination = drift_result(Path(tmp))
        else:
            coordination = coordination_result(Path(tmp))
            spending = shop_spend_result(Path(tmp), coordination_unreadable)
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
    if not drift_only:
        checks["shop-spend"] = FakeCheck("shop-spend", areas=("waiting",))
        results["shop-spend"] = spending
    return compose(results, checks, NOW)  # type: ignore[arg-type]


def _row(id_: str, **over) -> InitiativeRow:
    kw: dict = dict(
        id=id_, title=f"Effort {id_}", slug=None, component="repo", state="open", stage=None,
        progress=None, blocked=None, waiting=[], changed=None, ageDays=None, stale=False,
        flagged=False, docs=[], docsMore=0,
    )  # fmt: skip
    return InitiativeRow(**(kw | over))


def initiatives_report() -> InitiativesReport:
    """Every stage, an open row each of flagged, stale and undated, rows with nothing recorded."""
    prog = {"done": 2, "inFlight": 1, "notStarted": 3, "other": 0}
    rows = [
        _row("GAL-F0001", title="Requirements only", component="dashboard", stage="Requirements",
             changed="2026-12-20T09:30:00Z", ageDays=1, docs=["docs/requirements/a.md"]),
        _row("GAL-F0002", title="Designed", slug="designed", component="dashboard", stage="Design",
             changed="2026-12-18T00:00:00Z", ageDays=3, docs=["docs/plans/designed.md"]),
        _row("GAL-F0003", title="Building, blocked and asking", slug="building",
             component="falkor-chat", stage="Building", progress=prog,
             blocked={"by": ["GAL-F0002:U1", "K-2"]}, waiting=["Which database should it use?"],
             changed="2026-12-21T08:00:00Z", ageDays=0, flagged=True,
             docs=[f"docs/plans/building-{i}.md" for i in range(12)], docsMore=4),
        _row("GAL-F0004", title="Testing, stale", component="cpg", stage="Testing",
             changed="2026-12-01T00:00:00Z", ageDays=20, stale=True, flagged=True,
             docs=["docs/test-plans/t.md"]),
        _row("GAL-F0005", title="Delivered long ago", component="cpg", state="delivered",
             stage="Delivered", changed="2026-10-01T00:00:00Z", ageDays=81),
        _row("GAL-F0006", title="Archived", component="claude", state="archived",
             stage="Archived", changed="2026-09-01T00:00:00Z", ageDays=111),
        _row("GAL-F0007", title="Open without a date", stage="Design", docs=["docs/plans/u.md"]),
        _row("GAL-F0008", title="Blocked, nothing unmet", stage="Building", progress=prog,
             blocked={"by": []}, changed="2026-12-20T00:00:00Z", ageDays=1),
        _row("GAL-F0009", title="Migrated backlog item"),
        _row("GAL-F0010", title="Another migrated backlog item", component="skills"),
        _row("GAL-F0011", title="Hostile <b>title</b> & \"quotes\" " + "x" * 200),
    ]
    stage = sum(r.stage is not None for r in rows)
    return InitiativesReport(
        rows=rows,
        coverage=InitiativeCoverage(
            total=len(rows),
            stage=stage,
            progress=sum(r.progress is not None for r in rows),
            blocked=sum(r.blocked is not None for r in rows),
            changed=sum(r.changed is not None for r in rows),
        ),
        notices=[{"source": "git", "text": "git unreadable: timeout"}],
    )


def build_initiatives_snapshot(unreadable: bool = False) -> dict:
    """The page-2 fixtures: one fresh `initiatives` result (or its outage) plus drift."""
    with tempfile.TemporaryDirectory() as tmp:
        coordination = drift_result(Path(tmp))
    if unreadable:
        initiatives = CheckResult("initiatives", NOW - AGE, (), "graph-unreadable")
        coordination = CheckResult("coordination", NOW - AGE, (), "graph-unreadable")
    else:
        initiatives = CheckResult(
            "initiatives", NOW - AGE, (), None, initiatives=initiatives_report()
        )
    checks = {
        "coordination": FakeCheck("coordination", areas=("waiting", "execution")),
        "initiatives": FakeCheck("initiatives", areas=()),
    }
    results = {"coordination": coordination, "initiatives": initiatives}
    return compose(results, checks, NOW)  # type: ignore[arg-type]


def render_initiatives(unreadable: bool = False) -> str:
    snap = build_initiatives_snapshot(unreadable)
    return json.dumps(snap, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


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
    TARGET_INITIATIVES.write_text(render_initiatives(), encoding="utf-8")
    TARGET_INITIATIVES_UNREADABLE.write_text(render_initiatives(True), encoding="utf-8")
    print(
        f"wrote {TARGET}, {TARGET_UNREADABLE}, {TARGET_DRIFT}, "
        f"{TARGET_INITIATIVES} and {TARGET_INITIATIVES_UNREADABLE}"
    )
