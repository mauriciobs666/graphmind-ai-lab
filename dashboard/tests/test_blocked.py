"""Blocked work (FR-7) and the coverage line, over a scripted graph and a stub registry
(plan 3.1: blocked unit, blocked item, drill-down coverage line; D4b)."""

from __future__ import annotations

import json

import pytest
from coordfakes import ScriptedGraph, StubRegistry, item, unit
from coordgraph.identity import Identity

from dashboard.checks.blocked import SourceUnreadable, collect_blocked

LEDGER = "a/docs/plans/x-coordination.md"
BACKLOG = "a/docs/BACKLOG.md"
OTHER = "b/docs/BACKLOG.md"


def identity(*known: str) -> Identity:
    return Identity(StubRegistry(set(known)))


def blocked(graph: ScriptedGraph, *known: str):
    return collect_blocked(graph, identity(*known))


def kinds(report) -> list[str]:
    return [f.kind for f in report.findings]


# --- blocked unit ----------------------------------------------------------------------------


def two_units(second_status: str, first_needs=None, **kw):
    return ScriptedGraph(
        units=[
            unit(LEDGER, "U1", second_status),
            unit(LEDGER, "U2", "in-flight", needs=first_needs or ["x:U1"], **kw),
        ]
    )


def test_a_unit_whose_need_is_not_accepted_is_blocked_and_says_by_what():
    report = blocked(two_units("queued"))
    (f,) = report.findings
    assert f.kind == "blocked-unit" and f.area == "execution" and f.source == "coordination"
    assert "U2" in f.title and "x:U1" in f.title
    assert f.detail["ledger"] == LEDGER and f.detail["unit"] == "U2"
    assert f.detail["needs"] == "x:U1" and "x:U1" in f.detail["waiting on"]


@pytest.mark.parametrize("status", ["queued", "paused", "in-flight"])
def test_queued_paused_and_in_flight_units_are_evaluated(status):
    g = ScriptedGraph(
        units=[unit(LEDGER, "U1", "queued"), unit(LEDGER, "U2", status, needs=["x:U1"])]
    )
    assert kinds(blocked(g)) == ["blocked-unit"]


def test_near_miss_a_need_that_is_accepted_does_not_block():
    assert blocked(two_units("accepted")).findings == ()


def test_near_miss_a_need_that_resolves_to_nothing_is_not_blocked_and_is_counted():
    g = ScriptedGraph(units=[unit(LEDGER, "U2", "queued", needs=["x:NOPE"])])
    report = blocked(g)
    assert report.findings == ()
    assert any("could not be resolved" in line for line in report.coverage)


def test_near_miss_a_unit_that_is_not_queued_paused_or_in_flight_is_not_evaluated():
    g = ScriptedGraph(
        units=[
            unit(LEDGER, "U1", "queued"),
            unit(LEDGER, "U2", "accepted", needs=["x:U1"]),
            unit(LEDGER, "U3", "gated", needs=["x:U1"]),
            unit(LEDGER, "U4", "delivered", needs=["x:U1"]),
        ]
    )
    assert blocked(g).findings == ()


def test_an_unmet_need_outranks_an_unresolvable_one():
    g = ScriptedGraph(
        units=[
            unit(LEDGER, "U1", "queued"),
            unit(LEDGER, "U2", "queued", needs=["x:NOPE", "x:U1"]),
        ]
    )
    (f,) = blocked(g).findings
    assert f.detail["waiting on"].startswith("x:U1")


def test_a_unit_with_no_needs_recorded_is_not_blocked():
    g = ScriptedGraph(units=[unit(LEDGER, "U1", "queued", needs=None)])
    assert blocked(g).findings == ()


def test_unit_status_text_is_masked_and_stripped_but_the_path_is_not():
    secret = "AKIA" + "ABCDEFGH12345678"
    long_ledger = "a/docs/plans/connected-code-graph-egress-spec3-indexer-security-coordination.md"
    g = ScriptedGraph(
        units=[
            unit(long_ledger, "U1", "queued"),
            unit(
                long_ledger,
                "U2",
                "queued",
                needs=["connected-code-graph-egress-spec3-indexer-security:U1"],
                text=f"key {secret} \x1b[31mred\x1b[0m\u202e",
            ),
        ]
    )
    (f,) = blocked(g).findings
    blob = json.dumps([f.title, dict(f.detail)], ensure_ascii=False)
    assert secret not in blob and "\x1b" not in blob and "\u202e" not in blob
    assert "[redacted]" in f.detail["status text"]
    assert f.detail["ledger"] == long_ledger


def test_a_degraded_registry_is_unreadable_never_nothing_blocked():
    g = two_units("queued")
    with pytest.raises(SourceUnreadable) as exc:
        collect_blocked(g, Identity(None, why="OSError: /home/x/.work-items/secret"))
    assert exc.value.reason == "registry-unreadable"
    assert "/home/x" not in str(exc.value)


# --- blocked item ----------------------------------------------------------------------------


def backlog(*items):
    return ScriptedGraph(items=list(items))


def test_an_item_whose_dependency_is_still_open_is_blocked():
    g = backlog(
        item(BACKLOG, "a:K-1", depends_on=["K-2"]),
        item(BACKLOG, "a:K-2", marker="🔵 proposed"),
    )
    (f,) = blocked(g, "a:K-1", "a:K-2").findings
    assert f.kind == "blocked-item" and f.area == "execution"
    assert f.detail["ref"] == "a:K-1" and "a:K-2" in f.detail["waiting on"]
    assert "K-2" in f.title


def test_an_in_progress_item_is_evaluated_too():
    g = backlog(
        item(BACKLOG, "a:K-1", marker="🟡 in-progress", depends_on=["K-2"]),
        item(BACKLOG, "a:K-2", marker="🟡 in-progress"),
    )
    assert kinds(blocked(g, "a:K-2")) == ["blocked-item"]


def test_a_deferred_dependency_still_blocks():
    g = backlog(
        item(BACKLOG, "a:K-1", depends_on=["K-2"]),
        item(BACKLOG, "a:K-2", marker="⚪ deferred"),
    )
    assert kinds(blocked(g, "a:K-2")) == ["blocked-item"]


def test_near_miss_a_rejected_dependency_does_not_block_though_it_is_open():
    g = backlog(
        item(BACKLOG, "a:K-1", depends_on=["K-2"]),
        item(BACKLOG, "a:K-2", marker="⚪ rejected", open_=True),
    )
    assert blocked(g, "a:K-2").findings == ()


def test_near_miss_a_delivered_dependency_does_not_block():
    g = backlog(
        item(BACKLOG, "a:K-1", depends_on=["K-2"]),
        item(BACKLOG, "a:K-2", marker="✅ delivered", open_=False),
    )
    assert blocked(g, "a:K-2").findings == ()


def test_near_miss_an_unknown_dependency_is_never_blocked_and_is_counted():
    g = backlog(item(BACKLOG, "a:K-1", depends_on=["K-99"]))
    report = blocked(g)
    assert report.findings == ()
    assert any("could not be resolved" in line for line in report.coverage)


def test_near_miss_a_dependency_none_is_recorded_and_blocks_nothing():
    g = backlog(item(BACKLOG, "a:K-1", depends_on=[]))
    report = blocked(g)
    assert report.findings == ()
    assert "Depends on recorded on 1 of 1 items" in report.coverage[0]


def test_near_miss_an_item_that_is_deferred_or_rejected_is_not_evaluated():
    g = backlog(
        item(BACKLOG, "a:K-1", marker="⚪ deferred", depends_on=["K-3"]),
        item(BACKLOG, "a:K-2", marker="⚪ rejected", depends_on=["K-3"]),
        item(BACKLOG, "a:K-3"),
    )
    assert blocked(g, "a:K-3").findings == ()


def test_a_dependency_in_another_backlog_blocks_by_its_qualified_name():
    g = backlog(
        item(BACKLOG, "a:K-1", depends_on=["b:K-7"]),
        item(OTHER, "b:K-7", scope="b"),
    )
    (f,) = blocked(g, "b:K-7").findings
    assert OTHER in f.detail["waiting on"]


def test_an_item_never_blocks_on_itself():
    g = backlog(item(BACKLOG, "a:K-1", depends_on=["K-1"]))
    assert blocked(g, "a:K-1").findings == ()


# --- the coverage line -----------------------------------------------------------------------


def five_units(with_needs: int):
    units = [unit(LEDGER, f"U{i}", "queued") for i in range(5)]
    for u in units[:with_needs]:
        u["needs"] = ["x:U4"]
    return units


def test_coverage_reads_two_of_five_units_and_counts_only_the_evaluated_set():
    extras = [
        unit(LEDGER, "A1", "accepted", needs=["x:U4"]),  # not evaluated: not in M, not in N
        unit(LEDGER, "G1", "gated", needs=["x:U4"]),
        unit(LEDGER, "D1", "delivered"),
    ]
    items = [
        item(BACKLOG, "a:K-1", depends_on=["K-9"]),
        item(BACKLOG, "a:K-2"),
        item(BACKLOG, "a:K-3", marker="🟡 in-progress", depends_on=[]),
        item(BACKLOG, "a:K-4", marker="⚪ deferred", depends_on=["K-9"]),  # not evaluated
        item(BACKLOG, "a:K-5", marker="✅ delivered", open_=False, depends_on=["K-9"]),
    ]
    report = blocked(ScriptedGraph(units=five_units(2) + extras, items=items))
    assert report.coverage[0] == (
        "Needs recorded on 2 of 5 units; Depends on recorded on 2 of 3 items"
    )


def test_an_all_zero_fixture_still_has_the_line_and_an_empty_blocked_list():
    report = blocked(ScriptedGraph(units=five_units(0), items=[item(BACKLOG, "a:K-1")]))
    assert report.findings == ()
    assert report.coverage[0] == (
        "Needs recorded on 0 of 5 units; Depends on recorded on 0 of 1 items"
    )


def test_an_empty_graph_says_zero_of_zero():
    report = blocked(ScriptedGraph())
    assert report.findings == ()
    assert report.coverage[0] == (
        "Needs recorded on 0 of 0 units; Depends on recorded on 0 of 0 items"
    )


def test_the_unresolved_line_is_absent_when_nothing_is_unresolved():
    report = blocked(ScriptedGraph(units=five_units(0)))
    assert len(report.coverage) == 1


def test_nothing_in_a_blocked_read_writes():
    g = two_units("queued")
    blocked(g)
    assert g.write_calls == [] and g.ro_calls


def test_only_the_first_open_blocker_of_a_token_is_listed():
    g = backlog(
        item(BACKLOG, "a:K-1", depends_on=["K-2"]),
        item(BACKLOG, "a:K-2"),
        item(OTHER, "a:K-2"),
    )
    (f,) = blocked(g, "a:K-2").findings
    assert f.detail["waiting on"].count("a:K-2") == 1


def test_a_blocked_item_title_is_masked_and_its_ref_is_not():
    secret = "AKIA" + "ABCDEFGH12345678"
    g = backlog(
        item(BACKLOG, "a:K-1", depends_on=["K-2"], title=f"rotate {secret} now"),
        item(BACKLOG, "a:K-2"),
    )
    (f,) = blocked(g, "a:K-2").findings
    assert secret not in json.dumps(dict(f.detail)) and secret not in f.title
    assert "[redacted]" in f.detail["title"] and f.detail["ref"] == "a:K-1"
