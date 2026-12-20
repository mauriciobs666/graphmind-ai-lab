"""P3 D-9 S3c: the state-coupled count on the notice ``test-evidence-not-measured``
(``docs/plans/connected-code-graph-p3-tests-recall-state-coupled.md`` 2.3, 5.2). Oracles are written out here, apart from the code under test.

A run's three counts are written ``process / fixture / state``: ``0/0/3`` is processTests 10, unmeasuredProcessTests 0, unattributedFixtureTests 0, stateCoupledTests 3; ``absent`` omits the field.
The union Summary sentence prints iff some merged run has state above 0; the state line prints per merged run with state above 0; an absent state raises nothing.

    cd cpg && .venv/bin/python -m pytest tests/test_state_coupled_notice.py
"""
from __future__ import annotations

import pytest
from review_helpers import PlantedReview
from test_answer import run_entry
from test_unmeasured_notice import BUILDERS, NOTICE, built, refused, with_counts
from tests_map_helpers import world

from ccg import answer
from ccg.answer import validate
from ccg.engine import review
from ccg.render import common, render_markdown, render_text

TODAY = "Some tests run code that coverage cannot measure, so a function shown as untested may be exercised there; the runtime data section may say how many tests are affected."
UNION = ("Some tests run code that coverage cannot measure, or judge code without running it (they read what other tests recorded, or the source text), "
         "so a function shown as untested may be exercised or judged there; the runtime data section may say how many tests are affected.")
STATE_LINE = "{k} tests judge code by reading what other tests recorded or the source text, rather than by running it: a function only they judge shows as untested for them."
ABSENT = None


def run(tag="r1", *, process=(10, 0), fixtures=0, state=ABSENT, repo=None, status="merged", roots=("svc",)):
    r = run_entry(tag, status=status, roots=list(roots), commit="a" * 40 if status == "merged" else "c" * 40)
    if process is not ABSENT:
        r["processTests"], r["unmeasuredProcessTests"] = process
    if fixtures is not ABSENT:
        r["unattributedFixtureTests"] = fixtures
    if state is not ABSENT:
        r["stateCoupledTests"] = state
    if repo:
        r["repoId"] = repo
    return r


def doc_of(use_case, runs, notice):
    from test_unmeasured_notice import tmdoc, review_with
    if use_case == "review":
        return review_with(runs, notice=notice)
    return tmdoc(runs, notice=notice, use_case=use_case)


#: name -> (process, fixtures, state, notice rides, union sentence)
CASES = {
    "0/0/3": ((10, 0), 0, 3, True, True),
    "0/0/absent": ((10, 0), 0, ABSENT, False, False),
    "0/0/0": ((10, 0), 0, 0, False, False),
    "3/0/3": ((10, 3), 0, 3, True, True),
    "absent/absent/3": (ABSENT, ABSENT, 3, True, True),
    "3/0/0": ((10, 3), 0, 0, True, False),
    "0/2/absent": ((10, 0), 2, ABSENT, True, False),
}


@pytest.mark.parametrize("use_case", BUILDERS)
@pytest.mark.parametrize("name", CASES)
def test_v20_the_notice_rides_exactly_when_some_merged_run_leaves_tests_unmeasured_state_included(use_case, name):
    process, fixtures, state, rides, _ = CASES[name]
    runs = [run(process=process, fixtures=fixtures, state=state)]
    validate(doc_of(use_case, runs, rides))
    refused(doc_of(use_case, runs, not rides), r"V20.*\(e\)")


def test_the_shared_predicate_reads_the_state_field():
    assert answer.run_leaves_tests_unmeasured(run(state=3)) is True
    assert answer.run_leaves_tests_unmeasured(run(state=0)) is False
    assert answer.run_leaves_tests_unmeasured(run(state=ABSENT)) is False            # absent raises nothing, unlike the two older fields
    assert answer.run_leaves_tests_unmeasured(run(process=ABSENT, state=0)) is True  # an older field absent still raises
    assert answer.run_leaves_tests_unmeasured(run(state=3, status="stale")) is False


@pytest.mark.parametrize("how", ["text", "markdown"])
@pytest.mark.parametrize("use_case", BUILDERS)
@pytest.mark.parametrize("name", CASES)
def test_the_summary_sentence_and_the_state_line_follow_the_state_count(how, use_case, name):
    process, fixtures, state, rides, union = CASES[name]
    doc = doc_of(use_case, [run(process=process, fixtures=fixtures, state=state)], rides)
    validate(doc)
    out = render_text(doc) if how == "text" else render_markdown(doc)
    assert (UNION in out) is union
    assert (TODAY in out) is (rides and not union)
    assert (STATE_LINE.replace("{k}", str(state)) in out) is bool(state)
    assert ("judge code by reading" in out) is bool(state)


def test_a_case_without_state_prints_the_bytes_of_the_same_run_without_the_field():
    for use_case in BUILDERS:
        for render in (render_text, render_markdown):
            absent = doc_of(use_case, [run(process=(10, 0), fixtures=0, state=ABSENT)], False)
            older = doc_of(use_case, [run(process=(10, 3), fixtures=1, state=ABSENT)], True)
            zero = doc_of(use_case, [run(process=(10, 3), fixtures=1, state=0)], True)
            assert render(older) == render(zero)                                       # 0 adds no line and no sentence change in either renderer
            assert TODAY in render(older) and UNION not in render(older)
            assert "judge code by reading" not in render(absent)


def test_the_zero_state_run_differs_from_the_absent_one_only_by_the_key_in_the_json():
    a, z = doc_of("test-map", [run(state=ABSENT)], False), doc_of("test-map", [run(state=0)], False)
    validate(a), validate(z)
    assert "stateCoupledTests" not in a["testMap"]["runs"][0] and z["testMap"]["runs"][0]["stateCoupledTests"] == 0
    z["testMap"]["runs"][0].pop("stateCoupledTests")
    assert a == z


def test_the_state_line_is_per_merged_run_and_names_that_runs_count():
    runs = [run("r1", state=3, repo="repo-a"), run("r2", state=0, repo="repo-b", roots=("svc/b",)), run("r3", state=5, repo="repo-c", roots=("svc/c",)),
            run("r4", state=9, repo="repo-d", status="stale", roots=("svc/d",))]
    out = render_text(doc_of("tests-for-change", runs, True))
    assert out.count("judge code by reading") == 2
    assert STATE_LINE.replace("{k}", "3") in out and STATE_LINE.replace("{k}", "5") in out and "9 tests judge" not in out
    lines = out.splitlines()
    # each state line follows its own run's "Runtime data measured under" line
    def after(repo):
        i = next(i for i, ln in enumerate(lines) if f"in repository {repo}" in ln and "Runtime data measured" in ln)
        return [ln.strip() for ln in lines[i + 1:i + 3]]
    assert STATE_LINE.replace("{k}", "3") in after("repo-a")
    assert not any("judge code by reading" in ln for ln in after("repo-b")[:1])
    assert STATE_LINE.replace("{k}", "5") in after("repo-c")


def test_a_model_bench_only_style_answer_with_state_prints_the_union_sentence_and_one_line():
    # a store where only one component has state-coupled tests, the other two runs say 0 or nothing
    runs = [run("r1", state=9), run("r2", repo="llm", state=0, roots=("svc/b",)), run("r3", repo="bench", state=ABSENT, roots=("svc/c",))]
    doc = doc_of("tests-for-change", runs, True)
    validate(doc)
    out = render_markdown(doc)
    assert UNION in out and out.count("judge code by reading") == 1


def test_the_stale_run_alone_with_state_raises_nothing_and_prints_nothing():
    doc = doc_of("tests-for-change", [run(state=4, status="stale")], False)
    validate(doc)
    assert "judge code by reading" not in render_text(doc)


def test_a_stale_run_with_state_beside_a_merged_run_with_an_older_count_prints_today_s_sentence():
    runs = [run("r1", process=(10, 3), fixtures=0, state=ABSENT), run("r2", state=7, status="stale", roots=("svc/b",))]
    doc = doc_of("tests-for-change", runs, True)
    validate(doc)
    out = render_text(doc)
    assert TODAY in out and UNION not in out and "judge code by reading" not in out
    assert answer.run_states_state_coupled(runs[1]) is False


def test_the_union_sentence_is_chosen_from_the_doc_so_the_table_entry_stays_today_s_text():
    assert common.NOTICE_LINES["test-evidence-not-measured"](NOTICE) == TODAY
    assert common.flow_notice_lines(doc_of("test-map", [run(state=2)], True)) == [UNION]
    assert common.flow_notice_lines(doc_of("test-map", [run(state=0)], False)) == []


def test_impact_never_carries_it_even_with_a_state_run():
    from test_answer import SA, U1, anchor_of, mk_doc, simple_item
    doc = mk_doc([anchor_of(SA)], [simple_item("g1")], units=[U1])
    doc["answerSchemaVersion"] = "1.3"
    doc["depthBound"] = {"bound": 2, "unexplored": 0}
    doc["notices"] = [dict(NOTICE)]
    refused(doc, r"V20.*\(e\)")


# ------------------------------------------------------------------------------------------------------ the builders

@pytest.mark.parametrize("question", ["tests-for-change", "test-map"])
@pytest.mark.parametrize("state, expected", [(3, True), (0, False), (ABSENT, False)])
def test_the_builder_adds_the_notice_for_a_clean_run_only_when_state_is_above_zero(question, state, expected):
    g, ids_ = world()
    counts = {"processTests": 10, "unmeasuredProcessTests": 0, "unattributedFixtureTests": 0}
    if state is not ABSENT:
        counts["stateCoupledTests"] = state
    with_counts(g, **counts)
    doc = built(g, ids_, question)
    answer.validate(doc)
    assert ("notices" in doc and doc["notices"] == [NOTICE]) is expected
    assert (UNION in render_text(doc)) is expected


def test_the_review_builder_adds_the_notice_from_a_head_run_with_state():
    w = PlantedReview(base_ran=True, head_run="merged")
    for node in w.head_g.rows.nodes["CoverageRun"]:
        node.update(processTests=10, unmeasuredProcessTests=0, unattributedFixtureTests=0, stateCoupledTests=2)
    doc = review.build_review_answer(w.head_reader, w.base_reader, w.head_anchors("A", "N"), w.gone_anchors("H"))
    answer.validate(doc)
    assert NOTICE in doc["notices"] and UNION in render_text(doc) and STATE_LINE.replace("{k}", "2") in render_text(doc)
    for node in w.head_g.rows.nodes["CoverageRun"]:
        node["stateCoupledTests"] = 0
    clean = review.build_review_answer(w.head_reader, w.base_reader, w.head_anchors("A", "N"), w.gone_anchors("H"))
    answer.validate(clean)
    assert "notices" not in clean or NOTICE not in clean["notices"]
