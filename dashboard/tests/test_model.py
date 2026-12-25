from __future__ import annotations

import dataclasses
import json
import time
import typing
from pathlib import Path

import pytest

from dashboard import model
from dashboard.model import AREA_ORDER, CheckResult, Finding, finding_id

GOLDEN = Path(__file__).parent / "fixtures" / "state_golden.json"

EXPECTED_REASONS = {
    "timeout", "refused", "bad-reply", "loading", "http-5xx", "image-not-built",
    "docker-unreachable", "command-changed", "invalid-config", "registry-unreadable",
    "graph-unreadable", "record-unreadable", "parse-error", "no-fresh-result", "unexpected",
}  # fmt: skip


def test_reason_class_is_the_closed_set_of_the_plan():
    assert set(typing.get_args(model.ReasonClass)) == EXPECTED_REASONS
    assert model.REASON_CLASSES == EXPECTED_REASONS


def test_area_order_is_priority_order():
    assert AREA_ORDER == ("waiting", "execution", "health")


def test_check_result_rejects_free_text_as_unreadable():
    with pytest.raises(ValueError, match="ReasonClass"):
        CheckResult("x", 0.0, (), unreadable="Connection refused: /home/x")  # type: ignore[arg-type]
    for reason in EXPECTED_REASONS:
        assert CheckResult("x", 0.0, (), unreadable=reason).unreadable == reason  # type: ignore[arg-type]
    assert CheckResult("x", 0.0, (), None).unreadable is None


def test_finding_id_is_stable_and_distinguishes_inputs():
    a = finding_id("question", "coordination", "ledger#u1")
    assert a == finding_id("question", "coordination", "ledger#u1")
    assert len(a) == 12
    int(a, 16)
    assert len({a, finding_id("needs-changes", "coordination", "ledger#u1"),
                finding_id("question", "other", "ledger#u1"),
                finding_id("question", "coordination", "ledger#u2")}) == 4  # fmt: skip


def test_finding_id_pins_the_documented_recipe():
    import hashlib

    assert finding_id("k", "s", "key") == hashlib.sha1(b"k|s|key").hexdigest()[:12]


def test_finding_create_derives_id_across_cycles():
    def make(title):
        return Finding.create(
            area="waiting", kind="question", key="l#u", title=title, source="coordination"
        )

    assert make("one").id == make("changed title").id


def test_detail_values_are_clipped_to_600():
    f = Finding.create(
        area="waiting", kind="question", key="k", title="t", source="s",
        detail={"question": "x" * 5000, "short": "ok"},
    )  # fmt: skip
    assert len(f.detail["question"]) == 600
    assert f.detail["short"] == "ok"


def test_title_is_one_line():
    f = Finding.create(area="health", kind="service-unhealthy", key="k", title="a\n b\t c",
                       source="s")  # fmt: skip
    assert f.title == "a b c"


def test_cause_only_on_health_findings():
    ok = Finding.create(area="health", kind="service-unhealthy", key="k", title="t",
                        source="falkor-chat", cause="falkordb-dev")  # fmt: skip
    assert ok.cause == "falkordb-dev"
    with pytest.raises(ValueError, match="cause"):
        Finding.create(area="waiting", kind="question", key="k", title="t", source="s",
                       cause="falkordb-dev")  # fmt: skip


def test_unknown_area_and_kind_refused():
    with pytest.raises(ValueError, match="area"):
        Finding("i", "nowhere", "question", "t", {}, "s")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="kind"):
        Finding("i", "waiting", "made-up", "t", {}, "s")


def test_dataclasses_are_frozen():
    f = Finding.create(area="waiting", kind="question", key="k", title="t", source="s")
    with pytest.raises(dataclasses.FrozenInstanceError):
        f.title = "x"  # type: ignore[misc]
    r = CheckResult("s", time.monotonic(), (f,), None)
    with pytest.raises(dataclasses.FrozenInstanceError):
        r.unreadable = "timeout"  # type: ignore[misc]


class _Probe:
    source = "falkor-chat"
    areas = ("health",)
    depends_on = ("falkordb-dev",)
    timeout_s = 12.0

    def run(self) -> CheckResult:
        return CheckResult(self.source, 1.0, (), None)


def test_check_and_result_store_protocols_are_satisfiable():
    check: model.Check = _Probe()
    assert check.run().source == "falkor-chat"

    class Store:
        def latest(self):
            return {"falkor-chat": check.run()}

        def sources(self):
            return {"falkor-chat": check}

    store: model.ResultStore = Store()
    assert set(store.latest()) == set(store.sources())


GOLDEN_NOW = 100.0


class _Source:
    def __init__(self, source, areas, depends_on=()):
        self.source, self.areas, self.depends_on, self.timeout_s = source, areas, depends_on, 12.0


def _golden_inputs():
    """What the real `compose` is fed to produce the golden; `_golden_snapshot` is its output."""
    now = GOLDEN_NOW
    waiting = Finding(
        id=finding_id("question", "coordination", "docs/plans/x-coordination.md#u1"),
        area="waiting", kind="question", title="Which database should u1 use?",
        detail={"ledger": "docs/plans/x-coordination.md", "unit": "u1", "askedOn": "2026-12-19"},
        source="coordination",
    )  # fmt: skip
    root = Finding.create(
        area="health", kind="service-unhealthy", key="falkordb-dev",
        title="falkordb-dev is unhealthy", source="falkordb-dev", detail={"reason": "refused"},
    )  # fmt: skip
    caused = Finding.create(
        area="health", kind="service-unhealthy", key="falkor-chat",
        title="falkor-chat is unhealthy", source="falkor-chat",
        detail={"reason": "http-5xx"},
    )  # fmt: skip
    checks = {
        "coordination": _Source("coordination", ("waiting",)),
        "work-items": _Source("work-items", ("execution",)),
        "falkordb-dev": _Source("falkordb-dev", ("health",)),
        "falkor-chat": _Source("falkor-chat", ("health",), ("falkordb-dev",)),
    }
    results = {
        "coordination": CheckResult(
            "coordination", now - 3.5, (waiting,), None, ("Needs recorded on 0 of 3 active units",)
        ),
        "work-items": CheckResult("work-items", now - 1.0, (), "registry-unreadable"),
        "falkordb-dev": CheckResult("falkordb-dev", now - 1.0, (root,), None),
        "falkor-chat": CheckResult("falkor-chat", now - 1.0, (caused,), None),
    }
    return results, checks, now


def _golden_snapshot() -> model.Snapshot:
    from dashboard.compose import compose

    return compose(*_golden_inputs())


def test_snapshot_json_matches_golden():
    # the golden is what the real `compose` emits for `_golden_inputs`: it cannot drift from it
    rendered = json.loads(json.dumps(_golden_snapshot()))
    assert rendered == json.loads(GOLDEN.read_text())


def test_golden_shape_matches_the_declared_snapshot_types():
    golden = json.loads(GOLDEN.read_text())
    # `initiatives` is optional: present only when the check is registered (the golden has none)
    area_keys = set(typing.get_type_hints(model.AreaJson))
    finding_keys = set(typing.get_type_hints(model.FindingJson))
    optional = {"paths"}  # emitted only when non-empty; the golden has no drift
    assert set(golden) | {"initiatives"} == set(typing.get_type_hints(model.Snapshot))
    assert [a["id"] for a in golden["areas"]] == list(AREA_ORDER)
    for area in golden["areas"]:
        assert set(area) == area_keys
        for finding in area["findings"]:
            assert set(finding) == finding_keys - optional
    assert finding_keys == {f.name for f in dataclasses.fields(Finding)}


def test_golden_pins_what_compose_decides_for_each_area():
    golden = {a["id"]: a for a in json.loads(GOLDEN.read_text())["areas"]}
    assert golden["execution"]["state"] == "unreadable"
    assert golden["execution"]["count"] == len(golden["execution"]["notices"]) == 1
    assert golden["health"]["count"] == 1  # the caused finding is shown, not counted
    assert [f["cause"] for f in golden["health"]["findings"]] == [None, "falkordb-dev"]
    assert golden["execution"]["coverage"] == ["Needs recorded on 0 of 3 active units"]


# ---------------------------------------------------------------- `paths` (guidance round, G1)


def _drift_finding(**over):
    kw = dict(
        area="execution", kind="graph-drift", key="k", title="t", source="coordination"
    ) | over
    return Finding.create(**kw)


def test_paths_default_empty_and_accepted_on_graph_drift():
    assert _drift_finding().paths == ()
    assert _drift_finding(paths=("a/b.md",)).paths == ("a/b.md",)
    assert _drift_finding(paths=["a/b.md"]).paths == ("a/b.md",)


def test_paths_limits_are_the_documented_numbers():
    assert (model.MAX_PATHS, model.PATH_MAX) == (20, 200)


def test_paths_on_another_kind_raises():
    with pytest.raises(ValueError, match="paths"):
        Finding.create(
            area="waiting", kind="question", key="k", title="t", source="s", paths=("a.md",)
        )


def test_paths_over_the_cap_raise_and_the_cap_itself_is_accepted():
    names = tuple(f"a/{i}.md" for i in range(model.MAX_PATHS))
    assert _drift_finding(paths=names).paths == names
    with pytest.raises(ValueError, match="paths"):
        _drift_finding(paths=(*names, "a/extra.md"))


@pytest.mark.parametrize(
    "bad",
    [
        "",
        7,
        None,
        b"a.md",
        "x" * 201,
        "a\nb.md",
        "a\tb.md",
        "a\u00adb.md",
        "a\ue000b.md",
        "a\ud800b",
    ],
    ids="empty int none bytes 201 newline tab soft-hyphen private surrogate".split(),
)
def test_a_path_entry_that_is_not_whole_raises(bad):
    with pytest.raises(ValueError, match="paths"):
        _drift_finding(paths=(bad,))


def test_is_whole_path_accepts_exactly_200_code_points_and_spaces_inside():
    assert model.is_whole_path("x" * 200)
    assert model.is_whole_path("a b (c); d'e.md")
    assert not model.is_whole_path("x" * 201)


def test_json_omits_paths_when_empty_and_carries_them_otherwise():
    assert "paths" not in model.finding_to_json(_drift_finding())
    assert model.finding_to_json(_drift_finding(paths=("a.md", "b.md")))["paths"] == [
        "a.md",
        "b.md",
    ]


def test_finding_json_declares_paths_as_not_required():
    hints = typing.get_type_hints(model.FindingJson, include_extras=True)
    assert typing.get_origin(hints["paths"]) is typing.NotRequired
    assert set(hints) - {"paths"} == {"id", "area", "kind", "title", "detail", "source", "cause"}


def test_a_finding_built_directly_holds_paths_as_a_tuple():
    f = Finding(
        id="i", area="execution", kind="graph-drift", title="t", detail={}, source="s",
        paths=["a.md"],  # type: ignore[arg-type]
    )
    assert f.paths == ("a.md",) and isinstance(f.paths, tuple)
    hash(f.paths)


def test_json_carries_twenty_paths_in_order():
    names = [f"a/{i:02d}.md" for i in range(model.MAX_PATHS)]
    assert model.finding_to_json(_drift_finding(paths=names))["paths"] == names


# ---------------------------------------------------------------- initiatives page (GAL-F0057, U1)


def _row(**over):
    kw = dict(
        id="GAL-F0057", title="Initiatives page", slug="dashboard", component="dashboard",
        state="open", stage="Building",
        progress={"done": 1, "inFlight": 1, "notStarted": 0, "other": 0},
        blocked={"by": ["GAL-F0056:U2"]}, waiting=["Which colour?"],
        changed="2026-12-20T10:00:00Z", ageDays=1, stale=False, flagged=True,
        docs=["docs/plans/dashboard4.md"], docsMore=0,
    )  # fmt: skip
    return model.InitiativeRow(**(kw | over))


def test_the_stages_are_the_six_in_order_and_the_stale_window_is_fourteen_days():
    assert model.STAGES == (
        "Requirements", "Design", "Building", "Testing", "Delivered", "Archived",
    )  # fmt: skip
    assert model.STALE_DAYS == 14


def test_a_valid_row_serialises_every_plan_field():
    out = model.row_to_json(_row())
    assert out == {
        "id": "GAL-F0057", "title": "Initiatives page", "slug": "dashboard",
        "component": "dashboard", "state": "open", "stage": "Building",
        "progress": {"done": 1, "inFlight": 1, "notStarted": 0, "other": 0},
        "blocked": {"by": ["GAL-F0056:U2"]}, "waiting": ["Which colour?"],
        "changed": "2026-12-20T10:00:00Z", "ageDays": 1, "stale": False, "flagged": True,
        "docs": ["docs/plans/dashboard4.md"], "docsMore": 0,
    }  # fmt: skip
    json.dumps(out)


def test_a_row_may_carry_nothing_recorded():
    out = model.row_to_json(
        _row(stage=None, progress=None, blocked=None, waiting=[], changed=None, ageDays=None,
             flagged=False, docs=[])
    )  # fmt: skip
    assert out["stage"] is None and out["progress"] is None and out["blocked"] is None
    assert out["changed"] is None and out["ageDays"] is None


@pytest.mark.parametrize("stage", ["Done", "building", "", "Delivered "])
def test_a_row_refuses_an_unknown_stage(stage):
    with pytest.raises(ValueError, match="stage"):
        _row(stage=stage, state="open")


@pytest.mark.parametrize(
    "stage,state",
    [("Delivered", "open"), ("Archived", "open"), ("Building", "delivered"), (None, "archived")],
)
def test_a_row_state_follows_its_stage(stage, state):
    with pytest.raises(ValueError, match="state"):
        _row(stage=stage, state=state, stale=False, flagged=False)


def test_delivered_and_archived_rows_are_valid_and_never_stale_or_flagged():
    for stage in ("Delivered", "Archived"):
        assert _row(stage=stage, state=stage.lower(), stale=False, flagged=False).state
        with pytest.raises(ValueError, match="open"):
            _row(stage=stage, state=stage.lower(), stale=True, flagged=False)
        with pytest.raises(ValueError, match="open"):
            _row(stage=stage, state=stage.lower(), stale=False, flagged=True)


@pytest.mark.parametrize("key", ["done", "inFlight", "notStarted", "other"])
def test_a_row_refuses_a_negative_progress_count(key):
    prog = {"done": 0, "inFlight": 0, "notStarted": 0, "other": 0} | {key: -1}
    with pytest.raises(ValueError, match="progress"):
        _row(progress=prog)


def test_a_row_refuses_malformed_progress_and_docs_more():
    with pytest.raises(ValueError, match="progress"):
        _row(progress={"done": 1})
    with pytest.raises(ValueError, match="progress"):
        _row(progress={"done": 1, "inFlight": True, "notStarted": 0, "other": 0})
    with pytest.raises(ValueError, match="docsMore"):
        _row(docsMore=-1)


@pytest.mark.parametrize("field,cap", [("waiting", 5), ("docs", 12)])
def test_a_row_list_holds_exactly_its_cap_and_no_more(field, cap):
    assert len(getattr(_row(**{field: ["x"] * cap}), field)) == cap
    with pytest.raises(ValueError, match=field):
        _row(**{field: ["x"] * (cap + 1)})


def test_blocked_by_is_capped_at_five():
    assert len(_row(blocked={"by": ["x"] * 5}).blocked["by"]) == 5
    with pytest.raises(ValueError, match="by"):
        _row(blocked={"by": ["x"] * 6})
    assert _row(blocked={"by": []}).blocked == {"by": []}


def test_row_strings_are_clipped_title_at_140_others_at_200():
    r = _row(title="t" * 500, waiting=["w" * 500], blocked={"by": ["b" * 500]})
    assert len(r.title) == 140
    assert len(r.waiting[0]) == 200 and len(r.blocked["by"][0]) == 200


def test_row_docs_are_whole_paths():
    with pytest.raises(ValueError, match="docs"):
        _row(docs=["a" * 201])
    with pytest.raises(ValueError, match="docs"):
        _row(docs=["bad\npath"])


@pytest.mark.parametrize("changed", ["2026-12-20", "2026-12-20T10:00:00", "2026-12-20 10:00:00Z",
                                     "not a date", "", "2026-12-20T10:00:00+00:00"])  # fmt: skip
def test_a_row_refuses_a_changed_that_is_not_utc_seconds(changed):
    with pytest.raises(ValueError, match="changed"):
        _row(changed=changed)


def test_age_days_is_present_iff_changed_is_and_never_negative():
    with pytest.raises(ValueError, match="ageDays"):
        _row(changed=None, ageDays=3)
    with pytest.raises(ValueError, match="ageDays"):
        _row(ageDays=None)
    with pytest.raises(ValueError, match="ageDays"):
        _row(ageDays=-1)


def test_a_stale_row_needs_a_known_change_date():
    with pytest.raises(ValueError, match="stale"):
        _row(changed=None, ageDays=None, stale=True)


def _coverage(**over):
    return model.InitiativeCoverage(**({"total": 5, "stage": 3, "progress": 2, "blocked": 1,
                                        "changed": 4} | over))  # fmt: skip


def test_coverage_serialises_five_counts_and_refuses_bad_ones():
    assert model.coverage_to_json(_coverage()) == {
        "total": 5, "stage": 3, "progress": 2, "blocked": 1, "changed": 4,
    }  # fmt: skip
    for key in ("total", "stage", "progress", "blocked", "changed"):
        with pytest.raises(ValueError, match="coverage"):
            _coverage(**{key: -1})
    for key in ("stage", "progress", "blocked", "changed"):
        with pytest.raises(ValueError, match="coverage"):
            _coverage(**{key: 6})


def test_a_report_holds_rows_coverage_and_notices():
    rep = model.InitiativesReport(rows=[_row()], coverage=_coverage())
    assert isinstance(rep.rows, tuple) and rep.notices == ()
    assert rep.coverage.total == 5


def test_a_report_refuses_a_non_row():
    with pytest.raises(ValueError, match="rows"):
        model.InitiativesReport(rows=[{"id": "x"}], coverage=_coverage())  # type: ignore[list-item]


def test_check_result_carries_an_optional_initiatives_report():
    assert CheckResult("x", 0.0, (), None).initiatives is None
    rep = model.InitiativesReport(rows=(), coverage=_coverage(total=0, stage=0, progress=0,
                                                              blocked=0, changed=0))  # fmt: skip
    assert CheckResult("x", 0.0, (), None, initiatives=rep).initiatives is rep


# ---------------------------------------------------------------- U1 gate fixes (M1, m1)


def _report(**over):
    kw = dict(rows=[], coverage=_coverage(total=0, stage=0, progress=0, blocked=0, changed=0))
    return model.InitiativesReport(**(kw | over))


@pytest.mark.parametrize(
    "bad",
    [{"source": "git"}, {"text": "x"}, {"source": 1, "text": "x"}, {"source": "git", "text": None},
     {"source": "git", "text": ["x"]}, "git unreadable", None, 5],
)  # fmt: skip
def test_a_report_refuses_a_malformed_notice(bad):
    with pytest.raises(ValueError, match="notice"):
        _report(notices=[bad])


def test_report_notice_text_and_source_are_clipped_and_extra_keys_dropped():
    rep = _report(notices=[{"source": "s" * 500, "text": "t" * 100001, "extra": "x"}])
    (n,) = rep.notices
    assert set(n) == {"source", "text"}
    assert len(n["text"]) == model.DETAIL_CLIP and len(n["source"]) == model.ROW_TEXT_MAX


@pytest.mark.parametrize("field", ["id", "component"])
@pytest.mark.parametrize("bad", ["", "a" * 201, "a\nb", "a\x00b", "a\x1bb", 5, None])
def test_id_and_component_are_bounded_printable_strings(field, bad):
    with pytest.raises(ValueError, match=field):
        _row(**{field: bad})


@pytest.mark.parametrize("bad", ["", "a" * 201, "a\nb", 5])
def test_slug_is_none_or_a_bounded_printable_string(bad):
    with pytest.raises(ValueError, match="slug"):
        _row(slug=bad)
    assert _row(slug=None).slug is None


@pytest.mark.parametrize("field", ["waiting", "docs"])
def test_a_string_is_not_a_list(field):
    with pytest.raises(ValueError, match=field):
        _row(**{field: "docs/a.md"})


def test_blocked_by_must_be_a_list_not_a_string():
    with pytest.raises(ValueError, match="by"):
        _row(blocked={"by": "GAL-F0001"})
    with pytest.raises(ValueError, match="by"):
        _row(blocked={})


@pytest.mark.parametrize("changed", ["2026-13-20T10:00:00Z", "2026-02-30T10:00:00Z",
                                     "2026-12-20T25:00:00Z", "2026-12-20T10:61:00Z",
                                     "2026-12-20T10:00:61Z", "0000-01-01T00:00:00Z"])  # fmt: skip
def test_changed_must_be_a_real_calendar_date_time(changed):
    with pytest.raises(ValueError, match="changed"):
        _row(changed=changed)


@pytest.mark.parametrize("age,stale", [(13, True), (14, False), (20, False), (0, True)])
def test_stale_is_tied_to_age_days_for_a_dated_open_row(age, stale):
    with pytest.raises(ValueError, match="stale"):
        _row(ageDays=age, stale=stale)


def test_a_flagged_row_must_carry_a_reason_the_page_can_show():
    with pytest.raises(ValueError, match="flagged"):
        _row(blocked=None, waiting=[], stale=False, flagged=True)
    with pytest.raises(ValueError, match="flagged"):
        _row(blocked={"by": []}, waiting=[], stale=False, flagged=True)  # empty `by`: no reason


@pytest.mark.parametrize(
    "over",
    [
        dict(blocked=None, waiting=["Which colour?"], ageDays=1, stale=False),
        dict(blocked={"by": ["GAL-F0056:U2"]}, waiting=[], ageDays=1, stale=False),
        dict(blocked=None, waiting=[], ageDays=20, stale=True),
    ],
)
def test_an_open_row_with_a_reason_must_be_flagged(over):
    with pytest.raises(ValueError, match="flagged"):
        _row(flagged=False, **over)
    assert _row(flagged=True, **over).flagged is True


def test_an_open_row_with_no_reason_is_not_flagged():
    assert _row(blocked={"by": []}, waiting=[], stale=False, flagged=False).flagged is False


def test_a_stale_delivered_row_is_refused_whether_flagged_or_not():
    for flagged in (True, False):
        with pytest.raises(ValueError):
            _row(stage="Delivered", state="delivered", ageDays=20, stale=True, flagged=flagged)


@pytest.mark.parametrize("age,stale", [(13, False), (14, True), (400, True), (0, False)])
def test_stale_matches_the_window_at_the_boundary(age, stale):
    assert _row(ageDays=age, stale=stale, flagged=True).stale is stale
