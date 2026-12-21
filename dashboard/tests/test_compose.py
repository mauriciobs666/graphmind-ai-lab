"""compose(results, checks, now) -> Snapshot: pure, total, never `clear` on missing/old data."""

from __future__ import annotations

import copy
import json
import math

import pytest
from fakes import FakeCheck, finding, result

from dashboard.compose import compose
from dashboard.model import MAX_AGE_S, POLL_S, SCHEMA_VERSION


def area(snap, area_id):
    return next(a for a in snap["areas"] if a["id"] == area_id)


def one(source="falkordb-dev", areas=("health",), **kw):
    return {source: FakeCheck(source, areas, **kw)}


def test_all_fresh_and_empty_is_clear_in_fixed_order():
    checks = one()
    snap = compose({"falkordb-dev": result("falkordb-dev", 100.0)}, checks, 101.0)
    assert snap["schemaVersion"] == SCHEMA_VERSION
    assert snap["pollS"] == POLL_S
    assert snap["stale"] is False
    assert [a["id"] for a in snap["areas"]] == ["waiting", "execution", "health"]
    assert all(a["state"] == "clear" and a["count"] == 0 for a in snap["areas"])
    assert all(a["findings"] == [] and a["notices"] == [] for a in snap["areas"])


def test_snapshot_is_json_serializable():
    checks = one()
    snap = compose(
        {"falkordb-dev": result("falkordb-dev", 1.0, finding("falkordb-dev"))}, checks, 2.0
    )
    assert json.loads(json.dumps(snap)) == snap


def test_missing_result_is_unreadable_never_clear_and_stale():
    snap = compose({}, one("ccg-falkordb"), 50.0)
    h = area(snap, "health")
    assert h["state"] == "unreadable"
    assert h["count"] == 1
    assert h["notices"] == [{"source": "ccg-falkordb", "text": "no fresh result from ccg-falkordb"}]
    assert snap["stale"] is True
    assert snap["ageS"] > MAX_AGE_S


def test_result_exactly_at_max_age_is_still_fresh():
    snap = compose({"falkordb-dev": result("falkordb-dev", 0.0)}, one(), MAX_AGE_S)
    assert area(snap, "health")["state"] == "clear"
    assert snap["stale"] is False
    assert snap["ageS"] == MAX_AGE_S


def test_result_older_than_max_age_is_replaced_by_unreadable_finding():
    stale_finding = finding("falkordb-dev", title="old problem")
    snap = compose(
        {"falkordb-dev": result("falkordb-dev", 0.0, stale_finding)}, one(), MAX_AGE_S + 0.5
    )
    h = area(snap, "health")
    assert h["state"] == "unreadable"
    assert h["findings"] == []  # the old finding is not shown as current
    assert h["notices"][0]["text"] == "no fresh result from falkordb-dev"
    assert snap["stale"] is True


def test_age_is_the_oldest_result_across_sources():
    checks = {**one("a"), **one("b")}
    res = {"a": result("a", 90.0), "b": result("b", 70.0)}
    snap = compose(res, checks, 100.0)
    assert snap["ageS"] == 30.0
    assert snap["stale"] is False


def test_one_old_source_makes_only_its_areas_unreadable():
    checks = {**one("coordination", ("waiting", "execution")), **one("falkordb-dev")}
    res = {
        "coordination": result("coordination", 0.0),
        "falkordb-dev": result("falkordb-dev", 99.0),
    }
    snap = compose(res, checks, 100.0)
    assert area(snap, "waiting")["state"] == "unreadable"
    assert area(snap, "execution")["state"] == "unreadable"
    assert area(snap, "health")["state"] == "clear"
    assert snap["stale"] is True


def test_observed_at_slightly_ahead_of_now_gives_zero_age():
    snap = compose({"falkordb-dev": result("falkordb-dev", 10.0)}, one(), 9.5)
    assert snap["ageS"] == 0.0
    assert area(snap, "health")["state"] == "clear"


@pytest.mark.parametrize(
    "observed_at, now",
    [
        (10.0, 5.0),  # stamped well in the future
        (1_700_000_000.0, 100.0),  # wall-clock stamp against a monotonic now
        (float("nan"), 100.0),
        (float("inf"), 100.0),
        (float("-inf"), 100.0),
        (100.0, float("nan")),
        (100.0, float("inf")),
    ],
)
def test_untrustworthy_stamps_are_not_fresh(observed_at, now):
    snap = compose({"falkordb-dev": result("falkordb-dev", observed_at)}, one(), now)
    h = area(snap, "health")
    assert h["state"] == "unreadable"
    assert h["notices"][0]["text"] == "no fresh result from falkordb-dev"
    assert snap["stale"] is True
    assert math.isfinite(snap["ageS"])
    json.dumps(snap, allow_nan=False)


def test_area_titles_are_pinned():
    snap = compose({}, {}, 0.0)
    assert [a["title"] for a in snap["areas"]] == ["Waiting on you", "Execution", "Health"]


def test_cause_only_on_service_unhealthy_findings():
    res = {
        "falkordb-dev": result("falkordb-dev", 1.0, finding("falkordb-dev")),
        "falkor-chat": result(
            "falkor-chat",
            1.0,
            finding("falkor-chat", "health", "test-seams-enabled", "seams"),
            finding("falkor-chat", "health", "service-unhealthy", "down"),
        ),
    }
    h = area(compose(res, _dep_checks(), 2.0), "health")
    causes = {f["kind"]: f["cause"] for f in h["findings"] if f["source"] == "falkor-chat"}
    assert causes == {"test-seams-enabled": None, "service-unhealthy": "falkordb-dev"}


def test_dependency_needs_a_service_unhealthy_finding_not_any_health_finding():
    res = {
        "falkordb-dev": result(
            "falkordb-dev", 1.0, finding("falkordb-dev", "health", "test-seams-enabled", "s")
        ),
        "falkor-chat": result("falkor-chat", 1.0, finding("falkor-chat")),
    }
    h = area(compose(res, _dep_checks(), 2.0), "health")
    assert [f["cause"] for f in h["findings"] if f["source"] == "falkor-chat"] == [None]


def test_unreadable_wins_over_problems_when_both_fall_in_one_area():
    checks = {**one("coordination", ("waiting",)), **one("falkor-chat", ("waiting",))}
    res = {
        "coordination": result("coordination", 1.0, unreadable="timeout"),
        "falkor-chat": result("falkor-chat", 1.0, finding("falkor-chat", "waiting", "question")),
    }
    w = area(compose(res, checks, 2.0), "waiting")
    assert w["state"] == "unreadable"
    assert len(w["findings"]) == 1 and len(w["notices"]) == 1
    assert w["count"] == 2


def test_self_dependency_gives_no_cause_and_no_crash():
    checks = one("falkor-chat", depends_on=("falkor-chat",))
    res = {"falkor-chat": result("falkor-chat", 1.0, finding("falkor-chat"))}
    h = area(compose(res, checks, 2.0), "health")
    assert h["findings"][0]["cause"] is None
    assert h["count"] == 1


def test_cyclic_dependencies_give_no_cause_and_no_crash():
    checks = {
        **one("a", depends_on=("b",)),
        **one("b", depends_on=("c",)),
        **one("c", depends_on=("a",)),
    }
    res = {s: result(s, 1.0, finding(s)) for s in "abc"}
    h = area(compose(res, checks, 2.0), "health")
    assert [f["cause"] for f in h["findings"]] == [None, None, None]
    assert h["count"] == 3


def test_dependency_on_an_unknown_source_is_ignored():
    checks = one("falkor-chat", depends_on=("ghost",))
    res = {"falkor-chat": result("falkor-chat", 1.0, finding("falkor-chat"))}
    assert area(compose(res, checks, 2.0), "health")["findings"][0]["cause"] is None


def test_findings_land_in_their_area_and_are_counted():
    checks = one("coordination", ("waiting", "execution"))
    q = finding("coordination", "waiting", "question", "q1")
    b = finding("coordination", "execution", "blocked-unit", "b1")
    b2 = finding("coordination", "execution", "blocked-unit", "b2")
    snap = compose({"coordination": result("coordination", 1.0, q, b, b2)}, checks, 2.0)
    assert (area(snap, "waiting")["state"], area(snap, "waiting")["count"]) == ("problems", 1)
    assert (area(snap, "execution")["state"], area(snap, "execution")["count"]) == ("problems", 2)
    assert area(snap, "health")["state"] == "clear"
    assert [f["id"] for f in area(snap, "execution")["findings"]] == [b.id, b2.id]


def test_unreadable_result_gives_a_counted_notice_in_each_declared_area():
    checks = one("coordination", ("waiting", "execution"))
    res = {"coordination": result("coordination", 1.0, unreadable="graph-unreadable")}
    snap = compose(res, checks, 2.0)
    for a_id in ("waiting", "execution"):
        a = area(snap, a_id)
        assert a["state"] == "unreadable"
        assert a["count"] == 1
        assert "coordination graph" in a["notices"][0]["text"]
        assert "graph-unreadable" in a["notices"][0]["text"]
        assert a["notices"][0]["source"] == "coordination"
    assert area(snap, "health")["state"] == "clear"


def test_unreadable_result_drops_its_findings():
    checks = one("coordination", ("waiting",))
    q = finding("coordination", "waiting", "question")
    snap = compose(
        {"coordination": result("coordination", 1.0, q, unreadable="timeout")}, checks, 2.0
    )
    assert area(snap, "waiting")["findings"] == []


def test_unreadable_notice_is_not_clear_even_alongside_findings_of_other_source():
    checks = {**one("coordination", ("waiting",)), **one("falkordb-dev")}
    res = {
        "coordination": result("coordination", 1.0, unreadable="timeout"),
        "falkordb-dev": result("falkordb-dev", 1.0, finding("falkordb-dev")),
    }
    snap = compose(res, checks, 2.0)
    assert area(snap, "waiting")["state"] == "unreadable"
    assert area(snap, "health")["state"] == "problems"


def _dep_checks():
    return {
        **one("falkordb-dev"),
        **one("falkor-chat", depends_on=("falkordb-dev",)),
    }


def test_cause_is_attached_when_dependency_is_also_unhealthy_and_not_counted():
    res = {
        "falkordb-dev": result("falkordb-dev", 1.0, finding("falkordb-dev")),
        "falkor-chat": result("falkor-chat", 1.0, finding("falkor-chat")),
    }
    h = area(compose(res, _dep_checks(), 2.0), "health")
    by_source = {f["source"]: f for f in h["findings"]}
    assert by_source["falkor-chat"]["cause"] == "falkordb-dev"
    assert by_source["falkordb-dev"]["cause"] is None
    assert len(h["findings"]) == 2  # the caused finding is kept
    assert h["count"] == 1  # but not counted


def test_no_cause_when_dependency_is_healthy():
    res = {
        "falkordb-dev": result("falkordb-dev", 1.0),
        "falkor-chat": result("falkor-chat", 1.0, finding("falkor-chat")),
    }
    h = area(compose(res, _dep_checks(), 2.0), "health")
    assert h["findings"][0]["cause"] is None
    assert h["count"] == 1


def test_no_cause_when_dependency_result_is_stale_or_missing():
    res = {"falkor-chat": result("falkor-chat", 1.0, finding("falkor-chat"))}
    h = area(compose(res, _dep_checks(), 2.0), "health")
    caused = [f for f in h["findings"] if f["source"] == "falkor-chat"]
    assert caused[0]["cause"] is None


def test_no_cause_when_dependency_is_only_unreadable():
    res = {
        "falkordb-dev": result("falkordb-dev", 1.0, unreadable="unexpected"),
        "falkor-chat": result("falkor-chat", 1.0, finding("falkor-chat")),
    }
    h = area(compose(res, _dep_checks(), 2.0), "health")
    assert [f["cause"] for f in h["findings"]] == [None]


def test_cause_never_crosses_areas():
    checks = {
        **one("falkordb-dev"),
        **one("coordination", ("waiting", "execution"), depends_on=("falkordb-dev",)),
    }
    res = {
        "falkordb-dev": result("falkordb-dev", 1.0, finding("falkordb-dev")),
        "coordination": result("coordination", 1.0, finding("coordination", "waiting", "question")),
    }
    snap = compose(res, checks, 2.0)
    w = area(snap, "waiting")
    assert w["findings"][0]["cause"] is None
    assert w["count"] == 1


def test_a_preset_cause_is_not_trusted():
    res = {
        "falkordb-dev": result("falkordb-dev", 1.0),
        "falkor-chat": result("falkor-chat", 1.0, finding("falkor-chat")),
    }
    from dataclasses import replace

    forged = replace(res["falkor-chat"].findings[0], cause="falkordb-dev")
    res["falkor-chat"] = result("falkor-chat", 1.0, forged)
    h = area(compose(res, _dep_checks(), 2.0), "health")
    assert h["findings"][0]["cause"] is None


def test_coverage_is_shown_in_execution_only():
    checks = one("coordination", ("waiting", "execution"))
    res = {
        "coordination": result("coordination", 1.0, coverage=["0 of 5 items record dependencies"])
    }
    snap = compose(res, checks, 2.0)
    assert area(snap, "execution")["coverage"] == ["0 of 5 items record dependencies"]
    assert area(snap, "waiting")["coverage"] == []
    assert area(snap, "health")["coverage"] == []


def test_no_checks_is_clear_and_not_stale():
    snap = compose({}, {}, 5.0)
    assert snap["stale"] is False and snap["ageS"] == 0.0
    assert all(a["state"] == "clear" for a in snap["areas"])


def test_results_for_unknown_sources_are_ignored():
    snap = compose({"ghost": result("ghost", 0.0, finding("ghost"))}, {}, 1000.0)
    assert snap["stale"] is False
    assert all(a["state"] == "clear" for a in snap["areas"])


def test_compose_is_pure_and_deterministic():
    checks = _dep_checks()
    res = {
        "falkordb-dev": result("falkordb-dev", 1.0, finding("falkordb-dev")),
        "falkor-chat": result("falkor-chat", 1.0, finding("falkor-chat")),
    }
    before = copy.deepcopy((res, checks))
    first = compose(res, checks, 2.0)
    second = compose(res, checks, 2.0)
    assert first == second
    assert (res, checks) == before
    assert res["falkor-chat"].findings[0].cause is None  # input findings not mutated


def test_a_new_fact_appears_in_the_next_snapshot():
    checks = one()
    s1 = compose({"falkordb-dev": result("falkordb-dev", 10.0)}, checks, 11.0)
    s2 = compose(
        {"falkordb-dev": result("falkordb-dev", 25.0, finding("falkordb-dev"))}, checks, 26.0
    )
    assert area(s1, "health")["state"] == "clear"
    assert area(s2, "health")["state"] == "problems"


def test_no_cause_from_a_dependency_whose_result_is_unreadable_even_with_findings():
    res = {
        "falkordb-dev": result("falkordb-dev", 1.0, finding("falkordb-dev"), unreadable="timeout"),
        "falkor-chat": result("falkor-chat", 1.0, finding("falkor-chat")),
    }
    h = area(compose(res, _dep_checks(), 2.0), "health")
    assert [f["cause"] for f in h["findings"]] == [None]


def test_skew_boundary_plus_one_second_is_clear_and_just_beyond_is_unreadable():
    at_edge = compose({"falkordb-dev": result("falkordb-dev", 101.0)}, one(), 100.0)
    beyond = compose({"falkordb-dev": result("falkordb-dev", 101.02)}, one(), 100.0)
    assert area(at_edge, "health")["state"] == "clear"
    assert area(beyond, "health")["state"] == "unreadable"


def test_non_health_service_unhealthy_finding_gets_no_cause_and_does_not_raise():
    res = {
        "falkordb-dev": result("falkordb-dev", 1.0, finding("falkordb-dev")),
        "falkor-chat": result(
            "falkor-chat", 1.0, finding("falkor-chat", "waiting", "service-unhealthy", "odd")
        ),
    }
    checks = {
        **one("falkordb-dev"),
        **one("falkor-chat", ("waiting",), depends_on=("falkordb-dev",)),
    }
    w = area(compose(res, checks, 2.0), "waiting")
    assert w["findings"][0]["cause"] is None
    assert w["count"] == 1


def test_a_dependency_cycle_not_passing_through_the_source_terminates():
    import threading

    checks = {
        **one("a", depends_on=("b",)),
        **one("b", depends_on=("c",)),
        **one("c", depends_on=("b",)),
    }
    res = {s: result(s, 1.0, finding(s)) for s in "abc"}
    out: list = []
    t = threading.Thread(target=lambda: out.append(compose(res, checks, 2.0)), daemon=True)
    t.start()
    t.join(2.0)
    assert out, "compose did not terminate on a dependency cycle"
    h = area(out[0], "health")
    causes = {f["source"]: f["cause"] for f in h["findings"]}
    assert causes["a"] == "b"  # b is unhealthy and does not depend back on a
    assert causes["b"] is None and causes["c"] is None


# ------------------------------------------------------------ initiatives section (GAL-F0057, U1)

from dashboard import model  # noqa: E402
from dashboard.model import CheckResult, Finding  # noqa: E402


def _irow(id_="GAL-F0001", **over):
    kw = dict(
        id=id_, title="An effort", slug=None, component="repo", state="open", stage="Design",
        progress=None, blocked=None, waiting=[], changed=None, ageDays=None, stale=False,
        flagged=False, docs=[], docsMore=0,
    )  # fmt: skip
    return model.InitiativeRow(**(kw | over))


def _report(*rows, notices=()):
    n = len(rows)
    cov = model.InitiativeCoverage(total=n, stage=n, progress=0, blocked=0, changed=0)
    return model.InitiativesReport(rows=rows, coverage=cov, notices=notices)


def _ires(at=100.0, report=None, unreadable=None):
    rep = _report(_irow()) if report is None and unreadable is None else report
    return CheckResult("initiatives", at, (), unreadable, initiatives=rep)


def _ichecks(coordination=False):
    checks = {"initiatives": FakeCheck("initiatives", areas=())}
    if coordination:
        checks["coordination"] = FakeCheck("coordination", areas=("waiting", "execution"))
    return checks


def _drift():
    return Finding.create(
        area="execution", kind="graph-drift", key="d", title="drift", source="coordination",
        paths=("docs/a.md",),
    )


def test_no_initiatives_key_unless_the_check_is_registered():
    snap = compose({"falkordb-dev": result("falkordb-dev", 100.0)}, one(), 101.0)
    assert "initiatives" not in snap


def test_a_registered_check_with_a_fresh_result_emits_the_section():
    snap = compose({"initiatives": _ires()}, _ichecks(), 101.0)
    sec = snap["initiatives"]
    assert list(sec) == ["state", "notices", "findings", "staleDays", "coverage", "rows"]
    assert (sec["state"], sec["notices"], sec["findings"], sec["staleDays"]) == ("ok", [], [], 14)
    assert sec["coverage"] == {"total": 1, "stage": 1, "progress": 0, "blocked": 0, "changed": 0}
    assert [r["id"] for r in sec["rows"]] == ["GAL-F0001"]
    assert sec["rows"][0] == model.row_to_json(_irow())
    json.dumps(snap)


def test_the_section_leaves_the_areas_and_the_schema_version_alone():
    with_sec = compose({"initiatives": _ires()}, _ichecks(), 101.0)
    assert with_sec["schemaVersion"] == SCHEMA_VERSION == 1
    assert all(a["state"] == "clear" and a["count"] == 0 for a in with_sec["areas"])
    assert all(a["notices"] == [] and a["findings"] == [] for a in with_sec["areas"])


def test_a_missing_result_gives_an_unreadable_section_with_no_fresh_result():
    snap = compose({}, _ichecks(), 101.0)
    sec = snap["initiatives"]
    assert sec["state"] == "unreadable" and sec["rows"] == []
    assert sec["notices"] == [{"source": "initiatives", "text": "no fresh result from initiatives"}]
    assert sec["coverage"] == {"total": 0, "stage": 0, "progress": 0, "blocked": 0, "changed": 0}
    assert snap["stale"] is True  # the source counts toward ageS like any other


def test_an_old_result_gives_the_same_notice_and_no_rows():
    snap = compose({"initiatives": _ires(at=100.0)}, _ichecks(), 100.0 + MAX_AGE_S + 0.5)
    sec = snap["initiatives"]
    assert sec["state"] == "unreadable" and sec["rows"] == []
    assert sec["notices"][0]["text"] == "no fresh result from initiatives"


def test_a_failed_check_gives_unreadable_with_the_reason_and_no_rows():
    snap = compose(
        {"initiatives": _ires(report=None, unreadable="graph-unreadable")}, _ichecks(), 101.0
    )
    sec = snap["initiatives"]
    assert sec["state"] == "unreadable" and sec["rows"] == []
    assert sec["notices"] == [
        {"source": "initiatives", "text": "initiatives unreadable: graph-unreadable"}
    ]


def test_a_readable_result_without_a_report_is_unreadable_unexpected():
    snap = compose({"initiatives": CheckResult("initiatives", 100.0, (), None)}, _ichecks(), 101.0)
    assert snap["initiatives"]["state"] == "unreadable"
    assert snap["initiatives"]["notices"][0]["text"] == "initiatives unreadable: unexpected"


def test_the_checks_own_notices_are_kept():
    n = {"source": "git", "text": "git unreadable: timeout"}
    snap = compose({"initiatives": _ires(report=_report(_irow(), notices=[n]))}, _ichecks(), 101.0)
    assert snap["initiatives"]["notices"] == [n]
    assert len(snap["initiatives"]["rows"]) == 1


def test_fresh_coordination_drift_is_copied_into_the_section_only():
    d = _drift()
    res = {"initiatives": _ires(), "coordination": result("coordination", 100.0, d)}
    snap = compose(res, _ichecks(coordination=True), 101.0)
    assert [f["id"] for f in snap["initiatives"]["findings"]] == [d.id]
    assert snap["initiatives"]["findings"][0] == model.finding_to_json(d)
    assert [f["id"] for f in area(snap, "execution")["findings"]] == [d.id]  # page 1 keeps it


def test_only_graph_drift_findings_are_copied():
    q = Finding.create(area="waiting", kind="question", key="q", title="q", source="coordination")
    b = Finding.create(
        area="execution", kind="blocked-unit", key="b", title="b", source="coordination"
    )
    res = {"initiatives": _ires(), "coordination": result("coordination", 100.0, q, b, _drift())}
    snap = compose(res, _ichecks(coordination=True), 101.0)
    assert [f["kind"] for f in snap["initiatives"]["findings"]] == ["graph-drift"]


def test_stale_coordination_drift_is_not_copied_and_its_notice_is_added():
    res = {"initiatives": _ires(), "coordination": result("coordination", 10.0, _drift())}
    snap = compose(res, _ichecks(coordination=True), 100.5)
    sec = snap["initiatives"]
    assert sec["findings"] == [] and sec["state"] == "ok"
    assert sec["notices"] == [
        {"source": "coordination", "text": "no fresh result from coordination"}
    ]


def test_an_unreadable_coordination_adds_its_notice_and_no_findings():
    res = {
        "initiatives": _ires(),
        "coordination": result("coordination", 100.0, _drift(), unreadable="graph-unreadable"),
    }
    sec = compose(res, _ichecks(coordination=True), 101.0)["initiatives"]
    assert sec["findings"] == []
    assert sec["notices"] == [
        {"source": "coordination", "text": "coordination graph unreadable: graph-unreadable"}
    ]


def test_the_coordination_notice_is_added_only_while_initiatives_is_readable():
    res = {
        "initiatives": _ires(report=None, unreadable="graph-unreadable"),
        "coordination": result("coordination", 100.0, unreadable="graph-unreadable"),
    }
    sec = compose(res, _ichecks(coordination=True), 101.0)["initiatives"]
    assert [n["source"] for n in sec["notices"]] == ["initiatives"]  # one notice per outage
    sec = compose({}, _ichecks(coordination=True), 101.0)["initiatives"]
    assert [n["source"] for n in sec["notices"]] == ["initiatives"]


def test_a_clean_coordination_adds_nothing():
    res = {"initiatives": _ires(), "coordination": result("coordination", 100.0)}
    sec = compose(res, _ichecks(coordination=True), 101.0)["initiatives"]
    assert sec["findings"] == [] and sec["notices"] == []


def test_the_section_does_not_mutate_its_inputs():
    res = {"initiatives": _ires(), "coordination": result("coordination", 100.0, _drift())}
    checks = _ichecks(coordination=True)
    a = compose(res, checks, 101.0)
    a["initiatives"]["rows"][0]["docs"].append("x")
    assert compose(res, checks, 101.0)["initiatives"]["rows"][0]["docs"] == []


# ---------------------------------------------------------------- initiatives fixtures (U1)

from pathlib import Path  # noqa: E402

import gen_fixtures  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.mark.parametrize(
    "name,unreadable", [("initiatives", False), ("initiatives_unreadable", True)]
)
def test_initiatives_fixtures_are_exactly_what_the_generator_produces(name, unreadable):
    got = (FIXTURES / f"state_{name}.json").read_text(encoding="utf-8")
    assert got == gen_fixtures.render_initiatives(unreadable), (
        f"state_{name}.json is stale: run `python tests/gen_fixtures.py` and review the diff"
    )


def test_the_initiatives_fixture_covers_every_stage_and_state():
    sec = json.loads((FIXTURES / "state_initiatives.json").read_text())["initiatives"]
    assert {r["stage"] for r in sec["rows"]} == {*model.STAGES, None}
    assert {r["state"] for r in sec["rows"]} == {"open", "delivered", "archived"}
    assert any(r["stale"] for r in sec["rows"]) and any(r["flagged"] for r in sec["rows"])
    assert any(r["state"] == "open" and r["changed"] is None for r in sec["rows"])
    assert sec["coverage"]["total"] == len(sec["rows"]) > sec["coverage"]["stage"]
    assert sec["findings"] and sec["notices"]


def test_the_unreadable_initiatives_fixture_has_no_rows_and_one_notice_per_outage():
    sec = json.loads((FIXTURES / "state_initiatives_unreadable.json").read_text())["initiatives"]
    assert sec["state"] == "unreadable" and sec["rows"] == [] and sec["findings"] == []
    assert [n["source"] for n in sec["notices"]] == ["initiatives"]


def test_the_older_fixtures_carry_no_initiatives_section():
    for p in FIXTURES.glob("state_*.json"):
        if "initiatives" not in p.name:
            assert "initiatives" not in json.loads(p.read_text()), p.name


def test_an_unusable_initiatives_check_raises_no_summary_notice_and_no_area_problem():
    # its failures belong to the page that shows its data (plan dashboard4 2.1)
    broken = {"initiatives": _ires(report=None, unreadable="graph-unreadable")}
    for results in ({}, broken):
        snap = compose(results, _ichecks(), 101.0)
        assert all(a["state"] == "clear" and a["count"] == 0 for a in snap["areas"])
        assert all(a["notices"] == [] and a["findings"] == [] for a in snap["areas"])


def test_an_initiatives_result_own_findings_and_coverage_never_reach_the_areas():
    f = Finding.create(
        area="health", kind="service-unhealthy", key="k", title="t", source="initiatives"
    )
    rep = _report(_irow())
    res = CheckResult("initiatives", 100.0, (f,), None, ("Needs recorded on 1 of 1",), rep)
    snap = compose({"initiatives": res}, _ichecks(), 101.0)
    for a in snap["areas"]:
        assert a["findings"] == [] and a["coverage"] == [] and a["count"] == 0
    assert snap["initiatives"]["findings"] == []
