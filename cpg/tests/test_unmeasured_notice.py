"""P3 D-9 U3: the notice ``test-evidence-not-measured`` (``docs/plans/connected-code-graph-p3-tests-recall.md`` 2.4).

It rides a resolved ``tests-for-change``, ``test-map`` or ``review`` answer iff some merged run states that tests were not measured (a count above 0, or a count the run does not carry), never an
``impact``/``depends-on`` answer and never a stale-only one. V20 rule (e) reads both run fields; the renderer prints one line per field, chosen per merged run. Oracles are written out here.

    cd cpg && .venv/bin/python -m pytest tests/test_unmeasured_notice.py
"""
from __future__ import annotations

import pytest
from review_helpers import PlantedReview
from test_answer import SA, U1, anchor_of, c_entry, mk_doc, run_entry, simple_item, tm_doc
from test_answer_review import review_doc
from tests_map_helpers import MapReader, sym_anchor, world

from ccg import answer
from ccg.answer import AnswerError, validate
from ccg.engine import review, tests_map as TM
from ccg.render import common, render_markdown, render_text, summary_input

CODE = "test-evidence-not-measured"
NOTICE = {"code": CODE}
PROCESS_N = "tests that started a process started one coverage could not measure"
PROCESS_UNKNOWN = "Whether tests start processes is unknown for this run"
FIXTURE = "package- or session-scoped fixture"
OLD_REVIEW_LINE = "Untested is unproven where tests run out of process"

#: (processTests, unmeasuredProcessTests) / unattributedFixtureTests -> (notice, process line, fixture line); ``None`` is a field the run does not carry
ABSENT = None
MATRIX = {
    "0/0": ((10, 0), 0, False, None, False),
    "3/0": ((10, 3), 0, True, "3 of 10", False),
    "0/2": ((10, 0), 2, True, None, True),
    "3/2": ((10, 3), 2, True, "3 of 10", True),
    "absent/0": (ABSENT, 0, True, "unknown", False),
    "0/absent": ((10, 0), ABSENT, True, None, False),
    "absent/absent": (ABSENT, ABSENT, True, "unknown", False),
    "only-unmeasured-present/0": ("no-total", 0, True, "unknown", False),
}
IDS = list(MATRIX)


def run(tag="r1", status="merged", process=ABSENT, fixtures=ABSENT, roots=("svc",)):
    r = run_entry(tag, status=status, roots=list(roots), commit="a" * 40 if status == "merged" else "c" * 40)
    if process == "no-total":
        r["unmeasuredProcessTests"] = 0
    elif process is not ABSENT:
        r["processTests"], r["unmeasuredProcessTests"] = process
    if fixtures is not ABSENT:
        r["unattributedFixtureTests"] = fixtures
    return r


def tm_of(use_case, runs):
    """The anchor's code entry has runtime data exactly when a merged run measures ``svc``."""
    measured = any(r["status"] == "merged" and "svc" in r.get("measuredRoots", ()) for r in runs)
    code = [c_entry("fa", "svc/a.py", 10, role="anchor", state="static", runtime_data=measured, disagreement="static-only" if measured else None)]
    return tm_doc(use_case, runs=runs, code=code if use_case == "test-map" else None, unmeasured=[] if measured else [SA["symbolId"]], notice=False)


def tmdoc(runs, *, notice=False, use_case="tests-for-change"):
    doc = tm_of(use_case, runs)
    if notice:
        doc["notices"] = [dict(NOTICE)]
    return doc


def review_with(runs, *, notice=False):
    doc = review_doc(tm=tm_of("test-map", runs)["testMap"])
    if notice:
        doc["notices"] = [dict(NOTICE)]
    return doc


BUILDERS = {"tests-for-change": lambda runs, **kw: tmdoc(runs, **kw), "test-map": lambda runs, **kw: tmdoc(runs, use_case="test-map", **kw), "review": review_with}


def refused(doc, pattern="V20.*"):
    with pytest.raises(AnswerError, match=pattern):
        validate(doc)


# ------------------------------------------------------------------------------------------------------ the constants, the enum and the render table are one set

def test_the_enum_the_constants_and_the_render_table_name_one_set_of_codes():
    enum = set(answer.load_schema()["$defs"]["Notice"]["properties"]["code"]["enum"])
    constants = {v for k, v in vars(answer).items() if k.endswith("_NOTICE") and isinstance(v, str)}
    assert answer.UNMEASURED_TESTS_NOTICE == CODE
    assert enum == constants == set(common.NOTICE_LINES) == {"flow-not-enumerated", "two-unreadable-queries-not-followed", CODE}


def test_the_schema_takes_the_new_notice_without_langs_and_refuses_langs_on_it():
    validate(tmdoc([run()], notice=True))
    doc = tmdoc([run()], notice=True)
    doc["notices"][0]["langs"] = ["python"]
    with pytest.raises(AnswerError):
        validate(doc)


def test_the_label_stays_1_3_for_a_test_answer_and_1_4_for_a_review():
    assert tmdoc([run()], notice=True)["answerSchemaVersion"] == "1.3" and review_with([run()], notice=True)["answerSchemaVersion"] == "1.4"
    validate(review_with([run()], notice=True))


# ------------------------------------------------------------------------------------------------------ V20 rule (e)

@pytest.mark.parametrize("use_case", BUILDERS)
@pytest.mark.parametrize("name", IDS)
def test_v20_the_notice_rides_exactly_the_merged_runs_that_state_unmeasured_tests(use_case, name):
    process, fixtures, expected, _, _ = MATRIX[name]
    build = BUILDERS[use_case]
    runs = [run(process=process, fixtures=fixtures)]
    validate(build(runs, notice=expected))
    refused(build(runs, notice=not expected), r"V20.*\(e\)")


@pytest.mark.parametrize("use_case", BUILDERS)
def test_v20_a_stale_only_answer_carries_no_notice_and_a_notice_on_it_is_refused(use_case):
    build = BUILDERS[use_case]
    stale = [run("r1", status="stale", roots=("svc",))]
    validate(build(stale))
    refused(build(stale, notice=True), r"V20.*\(e\)")


@pytest.mark.parametrize("use_case", BUILDERS)
def test_v20_a_stale_run_does_not_raise_the_notice_beside_a_clean_merged_one(use_case):
    build = BUILDERS[use_case]
    runs = [run("r1", process=(10, 0), fixtures=0), run("r2", status="stale", roots=("svc",))]        # the stale run carries no counts at all
    validate(build(runs))
    refused(build(runs, notice=True), r"V20.*\(e\)")


@pytest.mark.parametrize("use_case", BUILDERS)
def test_v20_one_unmeasuring_merged_run_among_clean_ones_raises_it(use_case):
    build = BUILDERS[use_case]
    runs = [run("r1", process=(10, 0), fixtures=0), run("r2", process=(10, 0), fixtures=1, roots=("svc/b",))]
    validate(build(runs, notice=True))
    refused(build(runs), r"V20.*\(e\)")


def test_v20_a_test_answer_with_no_runs_carries_no_notice():
    validate(tmdoc([]))
    refused(tmdoc([], notice=True), r"V20.*\(e\)")


def test_v20_an_impact_answer_never_carries_it():
    doc = mk_doc([anchor_of(SA)], [simple_item("g1")], units=[U1])
    validate(doc)
    doc["answerSchemaVersion"] = "1.3"
    doc["depthBound"] = {"bound": 2, "unexplored": 0}
    doc["notices"] = [dict(NOTICE)]
    refused(doc, r"V20.*\(e\)")
    doc["interpretation"]["request"]["direction"] = "depends-on"
    refused(doc, r"V20.*\(e\)")


def test_v20_reads_the_review_s_test_impact_runs_not_a_runs_list_elsewhere():
    doc = review_with([run(process=(10, 3), fixtures=0)], notice=False)
    refused(doc, r"V20.*\(e\)")


# ------------------------------------------------------------------------------------------------------ the renderers: one line per field, chosen per merged run

def rendered_lines(doc, how):
    return (render_text(doc) if how == "text" else render_markdown(doc)).splitlines()


@pytest.mark.parametrize("how", ["text", "markdown"])
@pytest.mark.parametrize("use_case", BUILDERS)
@pytest.mark.parametrize("name", IDS)
def test_the_lines_follow_the_field_combination(how, use_case, name):
    process, fixtures, notice, process_line, fixture_line = MATRIX[name]
    doc = BUILDERS[use_case]([run(process=process, fixtures=fixtures)], notice=notice)
    validate(doc)
    out = "\n".join(rendered_lines(doc, how))
    notice_text = common.NOTICE_LINES[CODE]({"code": CODE})
    assert (notice_text in out) is notice
    assert (PROCESS_N in out) is (process_line not in (None, "unknown"))
    assert (PROCESS_UNKNOWN in out) is (process_line == "unknown")
    if process_line not in (None, "unknown"):
        assert f"{process_line} {PROCESS_N}" in out
    assert (FIXTURE in out) is fixture_line
    if fixture_line:
        assert f"{fixtures} tests use a {FIXTURE}" in out
    assert OLD_REVIEW_LINE not in out


def test_the_fixture_line_names_the_count_of_the_run_that_has_it():
    doc = tmdoc([run(process=(10, 0), fixtures=7)], notice=True)
    assert "7 tests use a package- or session-scoped fixture whose setup coverage cannot attribute to them: a function only that setup runs shows as untested for them." in render_text(doc)


def test_the_process_line_text_is_the_planned_sentence():
    doc = tmdoc([run(process=(10, 3), fixtures=0)], notice=True)
    assert ("3 of 10 tests that started a process started one coverage could not measure (a shell script, another interpreter, a killed process): "
            "a function they exercise only there shows as untested.") in render_text(doc)
    unknown = tmdoc([run()], notice=True)
    assert "Whether tests start processes is unknown for this run (it predates the record): an untested function may be exercised out of process." in render_text(unknown)


def test_lines_are_chosen_per_merged_run_and_a_stale_run_prints_none():
    runs = [run("r1", process=(10, 3), fixtures=0), run("r2", process=(4, 0), fixtures=2, roots=("svc/b",)), run("r3", status="stale", process=(9, 9), fixtures=9, roots=("svc/c",))]
    doc = tmdoc(runs, notice=True)
    out = render_text(doc)
    assert out.count("tests that started a process started one coverage could not measure") == 1 and "3 of 10 tests" in out
    assert out.count(FIXTURE) == 1 and "2 tests use a" in out and "9 tests use" not in out and "9 of 9" not in out


def test_a_review_renders_the_run_lines_once_and_never_the_unconditional_out_of_process_sentence():
    doc = review_with([run(process=(10, 3), fixtures=0)], notice=True)
    for how in ("text", "markdown"):
        out = "\n".join(rendered_lines(doc, how))
        assert out.count(PROCESS_N) == 1 and OLD_REVIEW_LINE not in out
    assert not hasattr(common, "OUT_OF_PROCESS_TEXT")
    clean = review_with([run(process=(10, 0), fixtures=0)])
    assert PROCESS_N not in render_text(clean) and OLD_REVIEW_LINE not in render_text(clean)


# ------------------------------------------------------------------------------------------------------ the render table: no code falls through to another code's text

def test_every_code_has_its_own_text_and_a_third_code_is_not_the_unreadable_query_text():
    texts = {code: fn({"code": code, "langs": ["python"]}) for code, fn in common.NOTICE_LINES.items()}
    assert len(set(texts.values())) == 3 and texts["two-unreadable-queries-not-followed"] == common.UNREADABLE_NOTICE_TEXT
    assert not common.FLOW_NOTICE_BANNED.search(texts[CODE]) and not any(ch.isdigit() for ch in texts[CODE])


def test_a_planted_third_code_is_rendered_by_no_consumer_as_the_unreadable_query_text():
    doc = tmdoc([run(process=(10, 3), fixtures=0)], notice=True)
    doc["notices"] = [{"code": "a-code-from-the-future"}]
    with pytest.raises(ValueError):
        common.flow_notice_lines(doc)
    for consumer in (render_text, render_markdown):
        try:
            out = consumer(doc)
        except ValueError:
            continue
        assert common.UNREADABLE_NOTICE_TEXT not in out
    with pytest.raises(AnswerError):
        summary_input(doc)                                                       # the schema enum refuses it before a summary is built
    with pytest.raises(AnswerError):
        validate(doc)


# ------------------------------------------------------------------------------------------------------ the builders

def with_counts(g, **counts):
    node = next(r for r in g.rows.nodes["CoverageRun"] if r["status"] == "merged")
    node.update(counts)


def built(g, ids_, question="test-map"):
    return TM.build_test_answer(MapReader(g), [sym_anchor(g, ids_, "A")], question=question)


@pytest.mark.parametrize("question", ["tests-for-change", "test-map"])
@pytest.mark.parametrize("name", IDS)
def test_the_builder_adds_the_notice_exactly_when_a_merged_run_states_unmeasured_tests(question, name):
    process, fixtures, expected, _, _ = MATRIX[name]
    g, ids_ = world()
    counts = {} if process is ABSENT else {"unmeasuredProcessTests": 0} if process == "no-total" else {"processTests": process[0], "unmeasuredProcessTests": process[1]}
    if fixtures is not ABSENT:
        counts["unattributedFixtureTests"] = fixtures
    with_counts(g, **counts)
    doc = built(g, ids_, question)
    answer.validate(doc)
    assert ("notices" in doc and doc["notices"] == [NOTICE]) is expected


def test_the_builder_adds_no_notice_to_a_world_whose_only_run_is_stale():
    g, ids_ = world()
    g.rows.nodes["CoverageRun"][:] = [r for r in g.rows.nodes["CoverageRun"] if r["status"] == "stale"]
    doc = built(g, ids_)
    assert "notices" not in doc and not any(r["status"] == "merged" for r in doc["testMap"]["runs"])


def test_the_builder_keeps_the_flow_notice_beside_it_in_code_order():
    g, ids_ = world()
    doc = built(g, ids_)
    assert [n["code"] for n in doc["notices"]] == sorted(n["code"] for n in doc["notices"]) and NOTICE in doc["notices"]


def test_the_review_builder_adds_the_notice_from_the_head_runs():
    w = PlantedReview(base_ran=True, head_run="merged")
    doc = review.build_review_answer(w.head_reader, w.base_reader, w.head_anchors("A", "N"), w.gone_anchors("H"))
    answer.validate(doc)
    assert NOTICE in doc["notices"]                                                  # the planted head run carries no counts: unknown
    for node in w.head_g.rows.nodes["CoverageRun"]:
        node.update(processTests=10, unmeasuredProcessTests=0, unattributedFixtureTests=0)
    clean = review.build_review_answer(w.head_reader, w.base_reader, w.head_anchors("A", "N"), w.gone_anchors("H"))
    answer.validate(clean)
    assert "notices" not in clean or NOTICE not in clean["notices"]


def test_the_review_builder_adds_the_notice_when_the_change_only_deleted_symbols():
    w = PlantedReview(base_ran=True, head_run="merged")
    doc = review.build_review_answer(w.head_reader, w.base_reader, [], w.gone_anchors("H"))
    answer.validate(doc)
    assert NOTICE in doc["notices"]


def test_the_review_builder_adds_none_without_a_merged_head_run():
    w = PlantedReview(base_ran=True, head_run="stale")
    doc = review.build_review_answer(w.head_reader, w.base_reader, w.head_anchors("A", "N"), w.gone_anchors("H"))
    answer.validate(doc)
    assert "notices" not in doc or NOTICE not in doc["notices"]


def test_an_impact_answer_over_the_same_world_never_has_it():
    from ccg.engine import answer_build as AB
    g, ids_ = world()
    for question in ("impact", "depends-on"):
        doc = AB.build_answer(MapReader(g), sym_anchor(g, ids_, "A"), question=question)
        assert "notices" not in doc or NOTICE not in doc["notices"]


def test_the_notice_does_not_promise_a_count_that_may_not_print():
    # a run with 0 unmeasured process tests and no fixture count rides the notice and prints no line, so the text must say "may say", not "says"
    text = common.NOTICE_LINES[CODE]({"code": CODE})
    assert "section may say how many tests are affected" in text and "section says" not in text
