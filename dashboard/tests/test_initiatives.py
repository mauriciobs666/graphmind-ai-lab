"""The `initiatives` check: rows, coverage, stale and flagged, attribution, redaction, failure."""

from __future__ import annotations

import json
import logging
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from coordfakes import ScriptedGraph, item, unit
from effortfakes import REPO, edoc, history, make_repo
from graphfakes import paused_row

from dashboard.checks.coordination import CoordinationCheck
from dashboard.checks.gitdates import GitDates
from dashboard.checks.initiatives import InitiativesCheck
from dashboard.compose import compose
from dashboard.identity_ro import WILIB_REL, ReadOnlyIdentity
from dashboard.model import REASON_CLASSES
from dashboard.readonly import ReadOnlyGraph

NOW = datetime(2026, 12, 21, 12, 0, 0, tzinfo=UTC)
WALL = NOW.timestamp()
DAY = 86400
LEDGER = "a/docs/plans/x-coordination.md"
SECRET = "sk-ABCDEFGHIJKLMNOPQRSTUVWXYZ0123"


def ago(**kw) -> datetime:
    return NOW - timedelta(**kw)


def dates_of(table=None, *, failure=None, default=None):
    """A stand-in for `last_changes`: `table` maps a path (or a suffix of one) to a stamp."""
    table = table or {}

    def fn(root, paths, **kw):
        got = {}
        for p in paths:
            got[p] = next((v for k, v in table.items() if p.endswith(k)), default)
        return GitDates(got, failure)

    return fn


def make_check(repo, graph=None, dates=None, wall=WALL, **kw) -> InitiativesCheck:
    graph = graph or ScriptedGraph()
    return InitiativesCheck(
        repo.root,
        "127.0.0.1",
        1,
        connect=lambda *a: ReadOnlyGraph(graph),
        identity=ReadOnlyIdentity(repo.root, REPO / WILIB_REL),
        wall=lambda: wall,
        dates=dates or dates_of(),
        **kw,
    )


def run(repo, graph=None, dates=None, wall=WALL):
    res = make_check(repo, graph, dates, wall).run()
    assert res.unreadable is None, res.unreadable
    return res.initiatives


def rows_by_id(report) -> dict:
    return {r.id: r for r in report.rows}


def alpha(tmp_path, extra=None, **features):
    repo = make_repo(tmp_path, features or {"alpha": "Alpha"})
    return repo


# --- rows and coverage ---------------------------------------------------------------------


def test_every_registered_feature_is_a_row_with_its_facts(tmp_path):
    repo = make_repo(tmp_path, {"alpha": "Alpha title", "beta": "Beta"})
    a = repo.ids["alpha"]
    repo.write({"a/docs/requirements/alpha.md": edoc("Ready for design")})
    report = run(repo, dates=dates_of({"alpha.md": ago(days=2)}))
    rows = rows_by_id(report)
    assert set(rows) == set(repo.ids.values())
    r = rows[a]
    assert (r.title, r.slug, r.component) == ("Alpha title", "alpha", "a")
    assert (r.stage, r.state, r.ageDays, r.stale, r.flagged) == (
        "Requirements",
        "open",
        2,
        False,
        False,
    )
    assert r.docs == ["a/docs/requirements/alpha.md"] and r.docsMore == 0
    assert r.changed == "2026-12-19T12:00:00Z"
    b = rows[repo.ids["beta"]]
    assert (b.stage, b.progress, b.blocked, b.changed, b.ageDays, b.state) == (
        None,
        None,
        None,
        None,
        None,
        "open",
    )


def test_coverage_counts_all_registered_features_hidden_ones_included(tmp_path):
    repo = make_repo(tmp_path, {s: s for s in ("a1", "a2", "a3", "a4", "a5")})
    repo.write(
        {
            "a/docs/requirements/a1.md": edoc("Ready for design"),
            "a/docs/plans/a2.md": edoc(),
            "a/docs/plans/a2-coordination.md": edoc(tracks=repo.ids["a2"]),
        }
    )
    graph = ScriptedGraph(
        all_units=[
            {
                "path": "a/docs/plans/a2-coordination.md",
                "ledgerStatus": "active",
                "status": "in-flight",
                "needs": ["x:U1"],
            }
        ]
    )
    report = run(repo, graph, dates_of({"a1.md": ago(days=1)}))
    c = report.coverage
    assert (c.total, c.stage, c.progress, c.blocked, c.changed) == (5, 2, 1, 1, 1)


def test_a_delivered_and_an_archived_effort_still_count_in_coverage(tmp_path):
    repo = make_repo(tmp_path, {"old": "Old", "gone": "Gone"})
    repo.write({"a/docs/plans/gone.md": edoc("archived")})
    report = run(repo)
    rows = rows_by_id(report)
    assert rows[repo.ids["gone"]].state == "archived"
    assert report.coverage.total == 2 and report.coverage.stage == 1


# --- stale, flagged, the clock -------------------------------------------------------------


def stale_row(tmp_path, delta, status="Ready for design", folder="requirements"):
    repo = make_repo(tmp_path, {"alpha": "Alpha"})
    repo.write({f"a/docs/{folder}/alpha.md": edoc(status)})
    return rows_by_id(run(repo, dates=dates_of({"alpha.md": NOW - delta})))[repo.ids["alpha"]]


def test_exactly_fourteen_days_is_stale_and_flagged(tmp_path):
    r = stale_row(tmp_path, timedelta(days=14))
    assert (r.stale, r.flagged, r.ageDays) == (True, True, 14)


def test_thirteen_days_twenty_three_hours_fifty_nine_minutes_is_not_stale(tmp_path):
    r = stale_row(tmp_path, timedelta(days=13, hours=23, minutes=59))
    assert (r.stale, r.flagged, r.ageDays) == (False, False, 13)


def test_an_archived_effort_unchanged_for_thirty_days_is_never_stale(tmp_path):
    r = stale_row(tmp_path, timedelta(days=30), "archived", "plans")
    assert (r.state, r.stale, r.flagged, r.ageDays) == ("archived", False, False, 30)


def test_a_delivered_effort_unchanged_for_thirty_days_is_never_stale(tmp_path):
    repo = make_repo(tmp_path, {"alpha": "Alpha"})
    repo.write(
        {
            "docs/HISTORY.md": history(f"{repo.ids['alpha']} delivered"),
            "a/docs/plans/alpha.md": edoc(),
        }
    )
    r = rows_by_id(run(repo, dates=dates_of({"alpha.md": ago(days=30)})))[repo.ids["alpha"]]
    assert (r.state, r.stale, r.flagged) == ("delivered", False, False)


def test_a_stamp_ahead_of_the_clock_is_shown_as_is_with_age_zero_never_clamped(tmp_path):
    repo = make_repo(tmp_path, {"alpha": "Alpha"})
    repo.write({"a/docs/requirements/alpha.md": edoc("Ready for design")})
    ahead = NOW + timedelta(minutes=30)
    r = rows_by_id(run(repo, dates=dates_of({"alpha.md": ahead})))[repo.ids["alpha"]]
    assert (r.changed, r.ageDays, r.stale) == ("2026-12-21T12:30:00Z", 0, False)


def test_an_effort_with_no_known_date_is_never_stale(tmp_path):
    repo = make_repo(tmp_path, {"alpha": "Alpha"})
    repo.write({"a/docs/requirements/alpha.md": edoc("Ready for design")})
    r = rows_by_id(run(repo))[repo.ids["alpha"]]
    assert (r.changed, r.ageDays, r.stale, r.flagged) == (None, None, False, False)


def test_the_newest_document_date_is_the_efforts_date(tmp_path):
    repo = make_repo(tmp_path, {"alpha": "Alpha"})
    repo.write(
        {"a/docs/requirements/alpha.md": edoc("Ready for design"), "a/docs/plans/alpha.md": edoc()}
    )
    d = dates_of({"requirements/alpha.md": ago(days=9), "plans/alpha.md": ago(days=3)})
    assert rows_by_id(run(repo, dates=d))[repo.ids["alpha"]].ageDays == 3


def test_the_default_order_is_flagged_then_newest_then_undated_then_id(tmp_path):
    repo = make_repo(tmp_path, {s: s for s in ("old", "new", "none", "mid")})
    repo.write(
        {f"a/docs/requirements/{s}.md": edoc("Ready for design") for s in ("old", "new", "mid")}
    )
    d = dates_of({"old.md": ago(days=20), "new.md": ago(days=1), "mid.md": ago(days=5)})
    order = [r.slug for r in run(repo, dates=d).rows]
    assert order == ["old", "new", "mid", "none"]  # old is stale, so flagged first


# --- progress, blocked, waiting ------------------------------------------------------------


def ledger_repo(tmp_path, **features):
    repo = make_repo(tmp_path, features or {"alpha": "Alpha", "beta": "Beta"})
    repo.write({LEDGER: edoc(tracks=repo.ids["alpha"])})
    return repo


def test_progress_comes_from_the_units_of_the_efforts_ledger(tmp_path):
    repo = ledger_repo(tmp_path)
    rows = [
        {"path": LEDGER, "ledgerStatus": "active", "status": s, "needs": None}
        for s in ("accepted", "accepted", "in-flight", "queued", "abandoned")
    ]
    r = rows_by_id(run(repo, ScriptedGraph(all_units=rows)))
    assert r[repo.ids["alpha"]].progress == {"done": 2, "inFlight": 1, "notStarted": 1, "other": 1}
    assert r[repo.ids["beta"]].progress is None


def test_a_recorded_unmet_need_lists_what_it_waits_on(tmp_path):
    repo = ledger_repo(tmp_path)
    g = ScriptedGraph(
        units=[unit(LEDGER, "U1", "queued"), unit(LEDGER, "U2", "queued", needs=["x:U1"])]
    )
    r = rows_by_id(run(repo, g))
    assert "x:U1" in r[repo.ids["alpha"]].blocked["by"][0]
    assert r[repo.ids["alpha"]].flagged is True
    assert r[repo.ids["beta"]].blocked is None


def test_needs_recorded_but_met_is_blocked_recorded_with_nothing_unmet(tmp_path):
    repo = ledger_repo(tmp_path)
    g = ScriptedGraph(
        units=[unit(LEDGER, "U1", "accepted"), unit(LEDGER, "U2", "queued", needs=["x:U1"])]
    )
    r = rows_by_id(run(repo, g))[repo.ids["alpha"]]
    assert r.blocked == {"by": []} and r.flagged is False


def test_a_blocked_item_of_the_effort_is_listed_by_its_dependency(tmp_path):
    repo = make_repo(tmp_path, {"alpha": "Alpha"})
    a = repo.ids["alpha"]
    g = ScriptedGraph(
        items=[
            item("a/docs/BACKLOG.md", a, "🟡 in-progress", depends_on=["a:K-2"]),
            item("a/docs/BACKLOG.md", "a:K-2"),
        ]
    )
    r = rows_by_id(run(repo, g))[a]
    assert len(r.blocked["by"]) == 1 and "a:K-2" in r.blocked["by"][0] and r.flagged


def test_a_paused_units_question_is_waiting_on_the_owner_even_without_needs(tmp_path):
    repo = ledger_repo(tmp_path)
    g = ScriptedGraph(paused=[paused_row("U9", "which port?", path=LEDGER)])
    r = rows_by_id(run(repo, g))
    assert r[repo.ids["alpha"]].waiting == ["U9: which port?"]
    assert (r[repo.ids["alpha"]].blocked, r[repo.ids["alpha"]].flagged) == (None, True)
    assert r[repo.ids["beta"]].waiting == []


def test_a_waiting_finding_about_nobody_elses_file_belongs_to_no_effort(tmp_path):
    repo = ledger_repo(tmp_path)
    g = ScriptedGraph(paused=[paused_row("U9", "q?", path="a/docs/plans/other-coordination.md")])
    assert all(r.waiting == [] for r in run(repo, g).rows)


# --- redaction at each free-text call site -------------------------------------------------


def leaked(repo, graph, secret=SECRET):
    check = make_check(repo, graph)
    res = check.run()
    assert res.unreadable is None
    snap = compose({check.source: res}, {check.source: check}, now=res.observed_at)
    return secret in json.dumps(snap), snap["initiatives"]


def test_a_credential_in_an_effort_title_is_masked(tmp_path):
    repo = make_repo(tmp_path, {"alpha": f"deploy token={SECRET} now"})
    hit, section = leaked(repo, ScriptedGraph())
    assert not hit and "token=" in section["rows"][0]["title"]


def test_a_credential_in_a_waiting_line_is_masked(tmp_path):
    repo = ledger_repo(tmp_path)
    g = ScriptedGraph(paused=[paused_row(SECRET, "q?", path=LEDGER)])  # the unit label
    hit, section = leaked(repo, g)
    assert not hit
    assert any(r["waiting"] for r in section["rows"])


def test_a_credential_in_a_blocked_by_entry_is_masked(tmp_path):
    low = SECRET.lower()  # a ledger slug is lower case, so the need resolves and is unmet
    other = f"a/docs/plans/{low}-coordination.md"
    repo = ledger_repo(tmp_path)
    g = ScriptedGraph(
        units=[unit(other, "U1", "queued"), unit(LEDGER, "U2", "queued", needs=[f"{low}:U1"])]
    )
    hit, section = leaked(repo, g, low)
    assert not hit
    assert any(r["blocked"] and r["blocked"]["by"] for r in section["rows"])


# --- git and failure -----------------------------------------------------------------------


def test_a_git_failure_keeps_the_rows_undated_and_adds_one_git_notice(tmp_path):
    repo = make_repo(tmp_path, {"alpha": "Alpha"})
    repo.write({"a/docs/requirements/alpha.md": edoc("Ready for design")})
    report = run(repo, dates=dates_of(failure="timeout"))
    assert [dict(n) for n in report.notices] == [
        {"source": "git", "text": "git unreadable: timeout"}
    ]
    assert report.rows[0].changed is None and report.rows[0].stage == "Requirements"


def test_a_check_past_its_own_deadline_keeps_every_row_unrecorded_with_a_timeout_notice(tmp_path):
    repo = make_repo(tmp_path, {"alpha": "Alpha", "beta": "Beta"})
    repo.write({"a/docs/requirements/alpha.md": edoc("Ready for design")})
    ticks = iter(range(0, 10_000, 100))  # every reading is 100 s later than the last
    res = make_check(repo, clock=lambda: next(ticks), timeout_s=12.0).run()
    assert res.unreadable is None
    report = res.initiatives
    assert len(report.rows) == 2 and report.coverage.total == 2
    assert all(r.stage is None and r.docs == [] for r in report.rows)
    assert [dict(n) for n in report.notices] == [
        {"source": "initiatives", "text": "initiatives incomplete: timeout"}
    ]


def test_a_check_within_its_deadline_has_no_timeout_notice(tmp_path):
    repo = make_repo(tmp_path, {"alpha": "Alpha"})
    repo.write({"a/docs/requirements/alpha.md": edoc("Ready for design")})
    report = make_check(repo, clock=lambda: 0.0).run().initiatives
    assert report.notices == () and report.rows[0].stage == "Requirements"


def test_a_healthy_git_read_adds_no_notice(tmp_path):
    assert run(make_repo(tmp_path, {"alpha": "Alpha"})).notices == ()


def test_the_real_git_pass_dates_a_committed_document(tmp_path):
    repo = make_repo(tmp_path, {"alpha": "Alpha"})
    repo.write({"a/docs/requirements/alpha.md": edoc("Ready for design")})
    stamp = "2026-12-10T08:00:00+00:00"
    env = {
        "GIT_COMMITTER_DATE": stamp,
        "GIT_AUTHOR_DATE": stamp,
        "PATH": "/usr/bin:/bin",
        "HOME": str(tmp_path),
    }
    for cmd in (["add", "-A"], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "m"]):
        subprocess.run(["git", *cmd], cwd=tmp_path, check=True, env=env)
    check = InitiativesCheck(
        tmp_path,
        "h",
        1,
        connect=lambda *a: ReadOnlyGraph(ScriptedGraph()),
        identity=ReadOnlyIdentity(tmp_path, REPO / WILIB_REL),
        wall=lambda: WALL,
    )
    row = check.run().initiatives.rows[0]
    assert (row.changed, row.ageDays) == ("2026-12-10T08:00:00Z", 11)


@pytest.mark.parametrize(
    "exc,reason",
    [
        (ConnectionError("x"), "graph-unreadable"),
        (TimeoutError("x"), "timeout"),
        (ValueError("x"), "unexpected"),
    ],
)
def test_a_failure_outside_git_is_one_closed_reason_and_no_report(tmp_path, exc, reason, caplog):
    repo = make_repo(tmp_path, {"alpha": "Alpha"})

    def boom(*a):
        raise exc

    check = make_check(repo)
    check._connect = boom
    with caplog.at_level(logging.WARNING):
        res = check.run()
    assert (res.unreadable, res.initiatives, res.findings) == (reason, None, ())
    assert reason in REASON_CLASSES


def test_a_degraded_registry_is_registry_unreadable(tmp_path):
    check = make_check(make_repo(tmp_path, {"alpha": "Alpha"}))
    (tmp_path / ".work-items" / "registry.jsonl").write_text("{not json\n")
    for f in (tmp_path / ".work-items").glob("*.jsonl"):
        f.write_text("{not json\n")
    res = check.run()
    assert res.unreadable == "registry-unreadable"


def test_a_missing_work_item_directory_is_registry_unreadable(tmp_path):
    (tmp_path / "a").mkdir()
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    check = InitiativesCheck(
        tmp_path,
        "h",
        1,
        connect=lambda *a: ReadOnlyGraph(ScriptedGraph()),
        identity=ReadOnlyIdentity(tmp_path, REPO / WILIB_REL),
    )
    assert check.run().unreadable == "registry-unreadable"


def test_the_result_carries_no_findings_or_coverage_for_page_one(tmp_path):
    res = make_check(make_repo(tmp_path, {"alpha": "Alpha"})).run()
    assert res.findings == () and res.coverage == () and res.source == "initiatives"


def test_it_has_no_summary_area_and_declares_its_page():
    c = InitiativesCheck(Path("."), "h", 1, identity=ReadOnlyIdentity(REPO, REPO / WILIB_REL))
    assert (c.areas, c.page, c.depends_on) == ((), "initiatives", ())


def test_it_only_reads_the_graph(tmp_path):
    g = ScriptedGraph()
    run(make_repo(tmp_path, {"alpha": "Alpha"}), g)
    assert g.write_calls == [] and g.ro_calls


# --- the section as the page receives it ---------------------------------------------------


def both(repo, graph, **kw):
    init = make_check(repo, graph)
    coord = CoordinationCheck(
        repo.root,
        "h",
        1,
        connect=lambda *a: ReadOnlyGraph(graph),
        identity=ReadOnlyIdentity(repo.root, REPO / WILIB_REL),
        **kw,
    )
    return init, coord


def test_graph_drift_of_the_coordination_check_is_copied_to_page_2(tmp_path):
    from coordgraph.parse.source import PARSER_VERSION

    repo = make_repo(tmp_path, {"alpha": "Alpha"})
    repo.write({"a/docs/reviews/one.md": edoc()})
    graph = ScriptedGraph(sources=[["a/docs/reviews/gone.md", "x", 1, PARSER_VERSION]])
    init, coord = both(repo, graph)
    ri, rc = init.run(), coord.run()
    section = compose(
        {"initiatives": ri, "coordination": rc},
        {"initiatives": init, "coordination": coord},
        now=max(ri.observed_at, rc.observed_at),
    )["initiatives"]
    assert section["state"] == "ok" and section["notices"] == []
    drift = {(f["kind"], f["area"]) for f in section["findings"]}
    assert ("graph-drift", "execution") in drift and {k for k, _ in drift} == {"graph-drift"}


def test_one_graph_outage_is_one_notice_on_page_2_and_the_summary_keeps_its_own(tmp_path):
    repo = make_repo(tmp_path, {"alpha": "Alpha"})
    init, coord = both(repo, ScriptedGraph())
    for c in (init, coord):
        c._connect = lambda *a: (_ for _ in ()).throw(ConnectionError("down"))
    ri, rc = init.run(), coord.run()
    snap = compose(
        {"initiatives": ri, "coordination": rc},
        {"initiatives": init, "coordination": coord},
        now=max(ri.observed_at, rc.observed_at),
    )
    section = snap["initiatives"]
    assert section["state"] == "unreadable" and section["rows"] == []
    assert [n["text"] for n in section["notices"]] == ["initiatives unreadable: graph-unreadable"]
    assert {a["id"]: len(a["notices"]) for a in snap["areas"]}["waiting"] == 1


def shape(v, path=""):
    """Every (path, type) a JSON value holds, lists as `[]`: nested keys, entry shapes, types."""
    if isinstance(v, dict):
        for k, x in v.items():
            yield from shape(x, f"{path}.{k}")
    elif isinstance(v, list):
        yield (path + "[]", "list")
        for x in v:
            yield from shape(x, path + "[]")
    else:
        yield (path, type(v).__name__)


def fixture_section(name):
    text = (Path(__file__).parent / "fixtures" / name).read_text()
    return json.loads(text)["initiatives"]


def rich_section(tmp_path):
    """Every row field recorded, a copied drift finding, a git notice: from the real check."""
    from coordgraph.parse.source import PARSER_VERSION
    from graphfakes import req_row

    repo = make_repo(tmp_path, {"alpha": "Alpha", "beta": "Beta"})
    a = repo.ids["alpha"]
    repo.write(
        {
            LEDGER: edoc(tracks=a),
            "a/docs/requirements/alpha.md": edoc("Ready for design"),
            "a/docs/reviews/gone.md": edoc(),
        }
    )
    graph = ScriptedGraph(
        units=[unit(LEDGER, "U1", "queued"), unit(LEDGER, "U2", "queued", needs=["x:U1"])],
        paused=[paused_row("U9", "q?", path=LEDGER)],
        ready=[req_row("a/docs/requirements/alpha.md")],
        sources=[["a/docs/reviews/gone.md", "x", 1, PARSER_VERSION]],
    )
    init, coord = both(repo, graph)
    init._dates = dates_of({"alpha.md": ago(days=20)}, failure="timeout")
    ri, rc = init.run(), coord.run()
    checks = {"initiatives": init, "coordination": coord}
    now = max(ri.observed_at, rc.observed_at)
    return compose({"initiatives": ri, "coordination": rc}, checks, now=now)["initiatives"]


def test_the_real_checks_section_matches_the_ok_fixture_nested_shape_and_types(tmp_path):
    fixture = fixture_section("state_initiatives.json")
    section = rich_section(tmp_path)
    real, committed = set(shape(section)), set(shape(fixture))
    assert real <= committed, sorted(real - committed)
    keys = lambda pairs: {p for p, _ in pairs}  # noqa: E731
    assert keys(real) == keys(committed)  # every nested key the fixture documents, no more
    assert section["state"] == "ok" and section["findings"] and section["notices"]
    row = next(r for r in section["rows"] if r["blocked"] and r["waiting"] and r["progress"])
    assert row["stale"] and row["flagged"] and row["docs"]


def test_the_real_checks_unreadable_section_matches_the_unreadable_fixture(tmp_path):
    fixture = fixture_section("state_initiatives_unreadable.json")
    repo = make_repo(tmp_path, {"alpha": "Alpha"})
    check = make_check(repo)
    check._connect = lambda *a: (_ for _ in ()).throw(ConnectionError("down"))
    res = check.run()
    section = compose({check.source: res}, {check.source: check}, now=res.observed_at)[
        "initiatives"
    ]
    assert set(shape(section)) == set(shape(fixture))
    assert section["state"] == "unreadable" and section["rows"] == []


# --- attribution, caps and the inputs handed to the git pass --------------------------------


def test_an_archived_effort_with_a_waiting_question_lists_it_but_is_never_flagged(tmp_path):
    repo = make_repo(tmp_path, {"alpha": "Alpha"})
    repo.write({LEDGER: edoc("archived", tracks=repo.ids["alpha"])})
    g = ScriptedGraph(paused=[paused_row("U9", "q?", path=LEDGER)])
    r = rows_by_id(run(repo, g, dates_of(default=ago(days=40))))[repo.ids["alpha"]]
    assert (r.state, r.waiting, r.flagged, r.stale) == ("archived", ["U9: q?"], False, False)


def test_each_efforts_blocked_by_lists_only_its_own_ledgers_units(tmp_path):
    repo = make_repo(tmp_path, {"alpha": "Alpha", "beta": "Beta"})
    other = "a/docs/plans/y-coordination.md"
    repo.write({LEDGER: edoc(tracks=repo.ids["alpha"]), other: edoc(tracks=repo.ids["beta"])})
    g = ScriptedGraph(
        units=[
            unit(LEDGER, "U1", "queued"),
            unit(LEDGER, "U2", "queued", needs=["x:U1"]),
            unit(other, "V1", "queued"),
            unit(other, "V2", "queued", needs=["y:V1"]),
        ]
    )
    rows = rows_by_id(run(repo, g))
    assert [b.split(":")[0] for b in rows[repo.ids["alpha"]].blocked["by"]] == ["x"]
    assert [b.split(":")[0] for b in rows[repo.ids["beta"]].blocked["by"]] == ["y"]


def test_documents_are_listed_up_to_twelve_and_the_rest_counted(tmp_path):
    repo = make_repo(tmp_path, {"alpha": "Alpha"})
    repo.write({f"a/docs/reviews/r{i:02d}.md": edoc(tracks=repo.ids["alpha"]) for i in range(14)})
    r = run(repo).rows[0]
    assert len(r.docs) == 12 and r.docsMore == 2 and r.docs == sorted(r.docs)


def test_the_git_pass_gets_the_wanted_documents_the_clock_the_timeout_and_the_path(tmp_path):
    repo = make_repo(tmp_path, {"alpha": "Alpha", "beta": "Beta"})
    repo.write({"a/docs/requirements/alpha.md": edoc("Ready for design")})
    seen = {}

    def spy(root, paths, **kw):
        seen.update(paths=sorted(paths), root=root, **kw)
        return GitDates({})

    check = make_check(repo, dates=spy, timeout_s=7.0, path="/opt/bin")
    check.run()
    assert seen["paths"] == ["a/docs/requirements/alpha.md"] and seen["root"] == repo.root
    assert (seen["timeout_s"], seen["path"], seen["wall"]()) == (7.0, "/opt/bin", WALL)


def test_a_feature_without_a_slug_or_title_reads_its_id(tmp_path):
    from effortfakes import alloc

    repo = make_repo(tmp_path, {"alpha": "Alpha"})
    init = alloc.new(tmp_path, "I", title="two")
    fid = alloc.new(tmp_path, "F", parent=init, home="a")
    r = rows_by_id(run(repo))[fid]
    assert (r.slug, r.title) == (None, fid)


# --- gate U4: attribution keys, caps, hostile names, ordering, titles, UTC ------------------


def test_a_blocked_item_belongs_to_its_effort_only(tmp_path):
    repo = make_repo(tmp_path, {"alpha": "Alpha", "beta": "Beta"})
    a = repo.ids["alpha"]
    repo.write({LEDGER: edoc(tracks=repo.ids["beta"])})
    g = ScriptedGraph(
        units=[unit(LEDGER, "U1", "accepted"), unit(LEDGER, "U2", "queued", needs=["x:U1"])],
        items=[
            item("a/docs/BACKLOG.md", a, "🟡 in-progress", depends_on=["a:K-2"]),
            item("a/docs/BACKLOG.md", "a:K-2"),
        ],
    )
    rows = rows_by_id(run(repo, g))
    assert len(rows[a].blocked["by"]) == 1 and "a:K-2" in rows[a].blocked["by"][0]
    assert rows[repo.ids["beta"]].blocked == {"by": []}  # recorded, nothing unmet


def test_a_requirement_and_a_review_waiting_line_reach_their_own_effort_only(tmp_path):
    from graphfakes import req_row, review_row

    repo = make_repo(tmp_path, {"alpha": "Alpha", "beta": "Beta"})
    a = repo.ids["alpha"]
    repo.write(
        {
            "a/docs/requirements/alpha.md": edoc("Ready for design"),
            "a/docs/plans/zzz.md": edoc(tracks=a),  # a plan, not named after the requirement
            "a/docs/reviews/alpha.md": edoc(tracks=a),
        }
    )
    g = ScriptedGraph(
        ready=[req_row("a/docs/requirements/alpha.md")],
        reviews=[review_row("a/docs/reviews/alpha.md")],
    )
    rows = rows_by_id(run(repo, g))
    assert [w for w in rows[a].waiting if "needs changes" in w]
    assert rows[repo.ids["beta"]].waiting == []


def test_an_unplanned_requirement_line_is_shown_only_while_the_effort_has_no_plan(tmp_path):
    from graphfakes import req_row

    repo = make_repo(tmp_path, {"alpha": "Alpha"})
    a = repo.ids["alpha"]
    repo.write({"a/docs/requirements/alpha.md": edoc("Ready for design")})
    g = ScriptedGraph(ready=[req_row("a/docs/requirements/alpha.md")])
    assert any("no plan" in w for w in rows_by_id(run(repo, g))[a].waiting)
    repo.write({"a/docs/plans/other-name.md": edoc(tracks=a)})
    r = rows_by_id(run(repo, g))[a]
    assert r.waiting == [] and r.flagged is False


def test_six_waiting_lines_and_six_blocked_entries_are_cut_to_five_and_the_page_stays_readable(
    tmp_path,
):
    repo = ledger_repo(tmp_path)
    units = [unit(LEDGER, "U0", "queued")] + [
        unit(LEDGER, f"U{i}", "queued", needs=["x:U0"]) for i in range(1, 7)
    ]
    g = ScriptedGraph(
        units=units, paused=[paused_row(f"P{i}", "q?", path=LEDGER) for i in range(6)]
    )
    r = rows_by_id(run(repo, g))[repo.ids["alpha"]]
    assert len(r.waiting) == 5 and len(r.blocked["by"]) == 5


def test_a_document_name_the_row_cannot_carry_whole_is_left_out_and_counted(tmp_path):
    repo = make_repo(tmp_path, {"alpha": "Alpha"})
    a = repo.ids["alpha"]
    names = {
        "ok.md": "ok",
        "x" * 230 + ".md": "too long",
        "line\nbreak.md": "newline",
        "two  spaces.md": "collapsed by plain()",
        "pua\ue000.md": "printable-looking, not printable",
    }
    repo.write({f"a/docs/reviews/{n}": edoc(tracks=a) for n in names})
    r = run(repo).rows[0]
    assert r.docs == ["a/docs/reviews/ok.md"] and r.docsMore == 4


def test_a_credential_shaped_document_name_is_masked_in_docs(tmp_path):
    repo = make_repo(tmp_path, {"alpha": "Alpha"})
    repo.write({f"a/docs/reviews/ghp_{'A1' * 20}.md": edoc(tracks=repo.ids["alpha"])})
    r = run(repo).rows[0]
    assert len(r.docs) == 1 and "A1A1A1" not in r.docs[0] and "[redacted]" in r.docs[0]


def test_coverage_changed_counts_delivered_and_archived_efforts_too(tmp_path):
    repo = make_repo(tmp_path, {"gone": "Gone", "open": "Open", "none": "None"})
    repo.write(
        {"a/docs/plans/gone.md": edoc("archived"), "a/docs/requirements/open.md": edoc("Ready")}
    )
    c = run(repo, dates=dates_of(default=ago(days=40))).coverage
    assert (c.total, c.changed, c.stage) == (3, 2, 2)


def test_equal_flag_and_date_order_by_id_whatever_the_input_order(tmp_path):
    from dashboard.checks.initiatives import _default_order

    repo = make_repo(tmp_path, {s: s for s in ("one", "two", "three")})
    for s in ("one", "two", "three"):
        repo.write({f"a/docs/requirements/{s}.md": edoc("Ready")})
    rows = run(repo, dates=dates_of(default=ago(days=1))).rows
    ids = sorted(r.id for r in rows)
    assert [r.id for r in rows] == ids
    assert [r.id for r in _default_order(list(reversed(rows)))] == ids


def test_an_effort_with_a_slug_and_no_title_reads_its_slug(tmp_path):
    from effortfakes import alloc

    repo = make_repo(tmp_path, {"alpha": "Alpha"})
    init = alloc.new(tmp_path, "I", title="two")
    fid = alloc.new(tmp_path, "F", parent=init, slug="gamma", home="a")
    assert rows_by_id(run(repo))[fid].title == "gamma"


@pytest.mark.parametrize("junk", ["\x07\x07", "\u200b", "\u00ad"])
def test_a_title_that_sanitises_to_nothing_reads_the_slug_then_the_id(tmp_path, junk):
    from effortfakes import alloc

    repo = make_repo(tmp_path, {"alpha": junk})
    init = alloc.new(tmp_path, "I", title="two")
    bare = alloc.new(tmp_path, "F", parent=init, title=junk, home="a")
    rows = rows_by_id(run(repo))
    assert rows[repo.ids["alpha"]].title == "alpha" and rows[bare].title == bare


def test_a_stamp_in_another_zone_is_shown_in_utc(tmp_path):
    from datetime import timezone

    repo = make_repo(tmp_path, {"alpha": "Alpha"})
    repo.write({"a/docs/requirements/alpha.md": edoc("Ready")})
    stamp = datetime(2026, 12, 20, 17, 0, 0, tzinfo=timezone(timedelta(hours=5)))
    r = run(repo, dates=dates_of({"alpha.md": stamp})).rows[0]
    assert r.changed == "2026-12-20T12:00:00Z"


# --- gate U4 pass 2: what counts as "the effort has a plan" (N1) and attribution (N2) -------


def _unplanned_line_row(tmp_path, plan_path, plan_status="active", *, units=None):
    from graphfakes import req_row

    repo = make_repo(tmp_path, {"alpha": "Alpha"})
    a = repo.ids["alpha"]
    repo.write({"a/docs/requirements/alpha.md": edoc("Ready for design")})
    if plan_path:
        repo.write({plan_path: edoc(plan_status, tracks=a)})
    g = ScriptedGraph(ready=[req_row("a/docs/requirements/alpha.md")], units=units or [])
    return rows_by_id(run(repo, g))[a]


@pytest.mark.parametrize(
    ("plan_path", "status"),
    [
        ("a/docs/plans/other-name.md", "superseded"),
        ("a/docs/plans/other-name.md", "archived"),
        ("a/docs/plans/alpha-ml.md", "active"),
        ("a/docs/plans/alpha-graph.md", "active"),
        ("a/docs/plans/alpha-coordination.md", "active"),  # no unit rows: not a ledger
        ("a/docs/test-plans/other-name.md", "active"),  # not the `plans` directory
    ],
)
def test_a_plan_that_is_closed_a_role_note_or_elsewhere_does_not_clear_the_unplanned_line(
    tmp_path, plan_path, status
):
    r = _unplanned_line_row(tmp_path, plan_path, status)
    assert any("no plan" in w for w in r.waiting) and r.flagged is True


def test_a_ledger_alone_does_not_clear_the_unplanned_line(tmp_path):
    ledger = "a/docs/plans/alpha-coordination.md"
    r = _unplanned_line_row(tmp_path, ledger, units=[unit(ledger, "U1", "accepted")])
    assert any("no plan" in w for w in r.waiting)


def test_an_active_plan_clears_the_unplanned_line(tmp_path):
    r = _unplanned_line_row(tmp_path, "a/docs/plans/other-name.md", "active")
    assert r.waiting == [] and r.flagged is False


def test_an_unrelated_blocked_item_in_the_same_backlog_is_not_attributed_to_the_effort(tmp_path):
    repo = make_repo(tmp_path, {"alpha": "Alpha"})
    a = repo.ids["alpha"]
    g = ScriptedGraph(
        items=[
            item("a/docs/BACKLOG.md", a, "🟡 in-progress", depends_on=["a:K-2"]),
            item("a/docs/BACKLOG.md", "a:K-2"),
            item("a/docs/BACKLOG.md", "a:K-9", "🟡 in-progress", depends_on=["a:K-7"]),
            item("a/docs/BACKLOG.md", "a:K-7"),
        ]
    )
    by = rows_by_id(run(repo, g))[a].blocked["by"]
    assert len(by) == 1 and "a:K-2" in by[0] and not any("a:K-7" in b for b in by)
