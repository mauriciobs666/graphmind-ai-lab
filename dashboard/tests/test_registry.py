"""The registry builds the seven checks from config and refuses an invalid set (plan 4.1, D7)."""

from __future__ import annotations

import pytest
from fakes import FakeCheck, finding, result

from dashboard.compose import compose
from dashboard.config import load
from dashboard.registry import SEAMS_SOURCE, RegistryError, build_checks, validate

FIVE = ["falkordb-dev", "ccg-falkordb", "falkor-chat", "cypher-mcp", "coordination"]
SEVEN = [*FIVE, "shop-spend", "initiatives"]


def by_source(checks):
    return {c.source: c for c in checks}


def test_the_seven_checks_are_built_with_the_documented_attributes():
    cfg = load({})
    checks = by_source(build_checks(cfg))
    assert sorted(checks) == sorted(SEVEN)
    assert {s: c.areas for s, c in checks.items()} == {
        "falkordb-dev": ("health",),
        "ccg-falkordb": ("health",),
        "falkor-chat": ("health",),
        "cypher-mcp": ("health",),
        "coordination": ("waiting", "execution"),
        "shop-spend": ("waiting",),
        "initiatives": (),
    }
    assert {s: c.depends_on for s, c in checks.items()} == {
        "falkordb-dev": (),
        "ccg-falkordb": (),
        "falkor-chat": ("falkordb-dev",),
        "cypher-mcp": ("falkordb-dev",),
        "coordination": (),
        "shop-spend": (),
        "initiatives": (),
    }
    assert {c.timeout_s for c in checks.values()} == {cfg.check_timeout_s}


def test_spending_rows_come_after_the_owners_questions():
    """Even eight open steps leave a question among the visible rows (the page shows eight)."""
    checks = by_source(build_checks(load({})))
    assert list(checks) == SEVEN
    results = {
        "coordination": result(
            "coordination", 1.0, finding("coordination", "waiting", "question", title="which?")
        ),
        "shop-spend": result(
            "shop-spend",
            1.0,
            *(finding("shop-spend", "waiting", "spend-warning", key=str(n)) for n in range(8)),
        ),
    }
    waiting = compose(results, {s: checks[s] for s in checks if s in results}, 1.0)["areas"][0]
    assert [f["kind"] for f in waiting["findings"]] == ["question"] + ["spend-warning"] * 8


def test_configured_endpoints_reach_the_checks():
    cfg = load(
        {
            "DASHBOARD_FALKORDB_DEV_PORT": "16379",
            "DASHBOARD_CCG_PORT": "16390",
            "DASHBOARD_FALKOR_CHAT_URL": "http://127.0.0.1:18200",
            "DASHBOARD_COORD_PORT": "16380",
            "DASHBOARD_COORD_KEY": "scratch",
            "DASHBOARD_SHOP_SPEND_DB": "/x/spend.sqlite3",
            "DASHBOARD_CHECK_TIMEOUT_S": "9",
        }
    )
    checks = by_source(build_checks(cfg))
    assert checks["falkordb-dev"].port == 16379
    assert checks["ccg-falkordb"].port == 16390 and checks["ccg-falkordb"].accept_noauth
    assert checks["falkor-chat"].url == "http://127.0.0.1:18200"
    assert (checks["coordination"].port, checks["coordination"].key) == (16380, "scratch")
    assert checks["cypher-mcp"].path == cfg.path
    spend = checks["shop-spend"]
    assert (str(spend.path), spend.path_is_set) == ("/x/spend.sqlite3", True)
    assert {c.timeout_s for c in checks.values()} == {9.0}


def test_no_seams_check_unless_the_seams_are_on():
    assert SEAMS_SOURCE not in by_source(build_checks(load({})))


def test_seams_on_adds_a_permanent_health_finding():
    cfg = load({"DASHBOARD_TEST_SEAMS": "1"})
    checks = by_source(build_checks(cfg))
    assert sorted(checks) == sorted([*SEVEN, SEAMS_SOURCE])
    seams = checks[SEAMS_SOURCE]
    assert seams.areas == ("health",)
    for _ in range(2):  # every cycle, not once
        (finding,) = seams.run().findings
        assert (finding.area, finding.kind, finding.source) == (
            "health",
            "test-seams-enabled",
            SEAMS_SOURCE,
        )


def test_the_seams_finding_is_counted_in_the_composed_health_area():
    seams = by_source(build_checks(load({"DASHBOARD_TEST_SEAMS": "1"})))[SEAMS_SOURCE]
    result = seams.run()
    snap = compose({SEAMS_SOURCE: result}, {SEAMS_SOURCE: seams}, result.observed_at + 1.0)
    health = snap["areas"][2]
    assert (health["state"], health["count"]) == ("problems", 1)
    assert health["findings"][0]["kind"] == "test-seams-enabled"


# --- validate -----------------------------------------------------------------------------


def test_an_empty_areas_is_refused():
    with pytest.raises(RegistryError, match="no areas"):
        validate([FakeCheck("a", areas=())])


def test_an_empty_areas_is_accepted_only_for_the_initiatives_page():
    class _Paged(FakeCheck):
        page = "initiatives"

    validate([_Paged("initiatives", areas=())])
    for page in ("summary", "", "Initiatives", None):
        c = FakeCheck("initiatives", areas=())
        c.page = page  # type: ignore[attr-defined]
        with pytest.raises(RegistryError, match="no areas"):
            validate([c])


def test_a_paged_check_with_areas_is_still_valid_and_other_checks_stay_checked():
    class _Paged(FakeCheck):
        page = "initiatives"

    validate([_Paged("initiatives", areas=("health",))])
    with pytest.raises(RegistryError, match="no areas"):
        validate([_Paged("initiatives", areas=()), FakeCheck("b", areas=())])


def test_a_self_dependency_is_refused():
    with pytest.raises(RegistryError, match="depends on itself"):
        validate([FakeCheck("a", depends_on=("a",))])


@pytest.mark.parametrize(
    "edges",
    [
        {"a": ("b",), "b": ("a",)},
        {"a": ("b",), "b": ("c",), "c": ("a",)},
        {"x": (), "a": ("b",), "b": ("c",), "c": ("b",)},  # a cycle not through `a`
    ],
)
def test_a_dependency_cycle_is_refused(edges):
    with pytest.raises(RegistryError, match="depends on itself"):
        validate([FakeCheck(s, depends_on=d) for s, d in edges.items()])


def test_a_diamond_and_a_dependency_on_a_missing_source_are_accepted():
    validate(
        [
            FakeCheck("root"),
            FakeCheck("l", depends_on=("root",)),
            FakeCheck("r", depends_on=("root",)),
            FakeCheck("leaf", depends_on=("l", "r", "not-registered")),
        ]
    )


def test_a_duplicate_source_is_refused():
    with pytest.raises(RegistryError, match="duplicate"):
        validate([FakeCheck("a"), FakeCheck("a")])


def test_the_empty_areas_exception_needs_the_initiatives_source_too():
    class _Paged(FakeCheck):
        page = "initiatives"

    with pytest.raises(RegistryError, match="no areas"):
        validate([_Paged("other", areas=())])


def test_both_coordination_checks_share_one_registry_reader_and_the_git_path():
    cfg = load({})
    checks = by_source(build_checks(cfg))
    assert checks["coordination"]._identity is checks["initiatives"]._identity
    assert checks["initiatives"].page == "initiatives"
    assert checks["initiatives"]._path == cfg.path
    init = checks["initiatives"]
    assert (init.port, init.key) == (cfg.coord_port, cfg.coord_key)
