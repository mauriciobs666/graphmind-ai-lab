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
    "graph-unreadable", "parse-error", "no-fresh-result", "unexpected",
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
    assert set(golden) == set(typing.get_type_hints(model.Snapshot))
    area_keys = set(typing.get_type_hints(model.AreaJson))
    finding_keys = set(typing.get_type_hints(model.FindingJson))
    assert [a["id"] for a in golden["areas"]] == list(AREA_ORDER)
    for area in golden["areas"]:
        assert set(area) == area_keys
        for finding in area["findings"]:
            assert set(finding) == finding_keys
    assert finding_keys == {f.name for f in dataclasses.fields(Finding)}


def test_golden_pins_what_compose_decides_for_each_area():
    golden = {a["id"]: a for a in json.loads(GOLDEN.read_text())["areas"]}
    assert golden["execution"]["state"] == "unreadable"
    assert golden["execution"]["count"] == len(golden["execution"]["notices"]) == 1
    assert golden["health"]["count"] == 1  # the caused finding is shown, not counted
    assert [f["cause"] for f in golden["health"]["findings"]] == [None, "falkordb-dev"]
    assert golden["execution"]["coverage"] == ["Needs recorded on 0 of 3 active units"]
