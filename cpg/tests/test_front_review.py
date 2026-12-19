"""P3 D3a: a plain-language review is the typed ``not-built`` error, never answered and never an impact answer (``ccg.front``, ``docs/plans/connected-code-graph-p3.md`` §3.4, row D3).

The review's only input is a preview of a change, which the plain-language front cannot name (the ``change`` anchor input for the front is P5); so free text, ``review``,
``review branch X``, ``range a..b`` and ``code-review`` all end in ``NotBuilt`` whose message points at ``ccg preview create`` and the structured request. ``security`` and
``root-cause`` stay not built (the control), and the word inside a symbol or a sentence is not a review request.

    cd cpg && .venv/bin/python -m pytest tests/test_front_review.py
"""
from __future__ import annotations

import pytest
from front_helpers import FrontReader
from front_model_helpers import FakeBroker, draft_reply
from test_front_documents import front_over, world
from test_front_interpret import ask, front_for
from tests_map_helpers import MapReader

from ccg import answer
from ccg.answer import normalize_question
from ccg.engine.answer_build import build_answer
from ccg.front import Front, NotBuiltAsk
from ccg.front import draft as D
from ccg.front import interpret as I
from ccg.front.parsers import Surface, parse
from ccg.front.resolve import Draft, refuse_unbuilt
from clients import common
from clients.common import Client, NotBuilt

REVIEW_QUESTIONS = ["review", "review m.py::A", "code review m.py::A", "code-review m.py::A", "Code Review", "review branch feature/x", "review branch main",
                    "range main..feature", "review range a1b2c3..d4e5f6"]


def parsed(q):
    return parse(normalize_question(q))


class FrontMapReader(FrontReader, MapReader):
    pass


def client_over(g, monkeypatch):
    monkeypatch.setattr(common, "system_repos", lambda system, manifest=None: ("repo-a", "repo-b"))
    return Client("shop", host="127.0.0.1", port=16399, reader_factory=lambda s, h, p, **kw: FrontMapReader(g))


def test_the_review_use_case_and_its_alias():
    assert D.REVIEW_USE_CASE == answer.REVIEW_USE_CASE == "review"
    assert D.USE_CASE_ALIASES["code-review"] == "review" and D.USE_CASE_ALIASES["test-coverage"] == "test-map"
    assert set(D.UNBUILT_USE_CASES) == {"root-cause", "security"}


@pytest.mark.parametrize("q", REVIEW_QUESTIONS)
def test_a_review_word_is_a_review_draft_never_an_impact_one(q):
    d = parsed(q)
    assert isinstance(d, Draft) and d.use_case == "review" and d.direction is None


@pytest.mark.parametrize("q", REVIEW_QUESTIONS)
def test_a_plain_language_review_is_not_built_before_any_read_and_points_at_the_preview(q):
    g, _ = world()
    reader = FrontReader(g)
    f = front_over(g)
    for call in (f.precheck, lambda x: f(x, reader=reader)):
        with pytest.raises(NotBuiltAsk) as e:
            call(q)
        assert "ccg preview create" in str(e.value) and "--overlay" in str(e.value) and e.value.detail["request"]["useCase"] == "review"
    assert reader.calls == []


@pytest.mark.parametrize("q", ["review m.py::A", "code-review m.py::A", "code review m.py::A", "review"])
def test_the_client_returns_the_typed_not_built_error_for_a_review_question(q, monkeypatch):
    g, _ = world()
    c = client_over(g, monkeypatch)
    with pytest.raises(NotBuilt) as e:
        c.ask(question=q)
    assert e.value.code == "not-built" and "ccg preview create" in str(e.value)


def test_a_pasted_diff_is_the_review_surface_with_the_same_pointer():
    g, _ = world()
    with pytest.raises(NotBuiltAsk) as e:
        front_over(g).precheck("diff --git a/m.py b/m.py\n@@ -1 +1 @@\n-a\n+b")
    assert e.value.detail == {"request": {"useCase": "review"}, "surface": "diff"} and "ccg preview create" in str(e.value)


def test_code_review_aliases_to_review_in_the_draft_check():
    q = normalize_question("m.py::A")
    anchors = parse(q).anchors
    for name in ("code-review", "review"):
        with pytest.raises(NotBuiltAsk, match="preview create") as e:
            refuse_unbuilt(Draft(name, None, anchors), q)
        assert e.value.detail["request"]["useCase"] == name


def test_a_review_reading_beside_a_built_use_case_refuses_the_whole_ask():
    q = normalize_question("m.py::A")
    with pytest.raises(NotBuiltAsk, match="preview create"):
        refuse_unbuilt(Draft("impact", "impact", parse(q).anchors, readings=(D.Reading("review", None),)), q)


@pytest.mark.parametrize("use_case", ["review", "code-review"])
def test_a_model_emitted_review_is_the_same_typed_not_built_never_an_answer(use_case):
    g, _ = world()
    broker = FakeBroker([draft_reply(use_case=use_case, direction=None)])
    with pytest.raises(NotBuiltAsk) as e:
        ask(g, broker, "please go over the changes in m.py::A for me")
    assert "ccg preview create" in str(e.value) and e.value.detail["request"]["useCase"] == use_case


@pytest.mark.parametrize("use_case,want", [("test-map", "test-map"), ("tests-for-change", "tests-for-change"), ("test-coverage", "test-map")])
def test_a_model_emitted_test_use_case_is_answered_as_that_question(use_case, want):
    g, _ = world()
    asked = []

    def build(anchor, question):
        asked.append((anchor.qname, question))
        return build_answer(FrontReader(g), anchor, question="impact")
    front = Front((g.repo,), build, interpreter=I.Interpreter(), run_factory=I.run_factory("shop", (g.repo,), FakeBroker([draft_reply(use_case=use_case, direction=None)])))
    front("what tests cover m.py::A in my opinion", reader=FrontReader(g))
    assert asked == [("m.py::A", want)]
    assert use_case in I.grammar()["properties"]["useCase"]["enum"]


@pytest.mark.parametrize("q,use_case", [("security", "security"), ("rca m.py::A", "root-cause"), ("security m.py::A", "security")])
def test_security_and_root_cause_stay_not_built_without_the_preview_pointer(q, use_case):
    g, _ = world()
    with pytest.raises(NotBuiltAsk) as e:
        front_over(g).precheck(q)
    assert "not built in this phase" in str(e.value) and "preview create" not in str(e.value) and e.value.detail["request"]["useCase"] == use_case


@pytest.mark.parametrize("use_case", ["security", "root-cause"])
def test_a_model_emitted_security_or_root_cause_stays_not_built(use_case):
    g, _ = world()
    with pytest.raises(NotBuiltAsk, match="not built in this phase"):
        ask(g, FakeBroker([draft_reply(use_case=use_case, direction=None)]), "run a security pass on m.py::A")


@pytest.mark.parametrize("q", ["impact review_handler()", "who uses review_handler() in m.py", "review_handler m.py::A"])
def test_the_word_inside_a_symbol_is_not_a_review_request(q):
    d = parsed(q)
    assert d is None or d.use_case == "impact"


def test_impact_of_a_symbol_named_review_is_answered_as_impact():
    d = parsed("impact review.handler()")
    assert d.use_case == "impact" and d.anchors[0].spans[0].text == "review.handler"


@pytest.mark.parametrize("q", ["the review of m.py::A", "who is affected by the review of m.py::A", "m.py::A review notes", "range of m.py::A", "reviewer m.py::A"])
def test_the_word_inside_a_sentence_is_not_a_review_request(q):
    d = parsed(q)
    assert d is None or d.use_case != "review"


def test_a_sentence_with_the_word_is_answered_as_impact_through_the_model():
    g, _ = world()
    doc = ask(g, FakeBroker([draft_reply()]), "if I touch m.py::A, who is affected by the review of it")
    assert doc["interpretation"]["request"]["useCase"] == "impact" and doc["interpretation"]["status"] == "resolved"


def test_a_diff_is_a_surface_of_the_review_use_case():
    assert parse("diff --git a/x.py b/x.py\n@@ -1 +1 @@\n-a\n+b") == Surface("diff", "review")


@pytest.mark.parametrize("q", ["Review Branch feature/x", "RANGE a..b", "Code-Review range a...b", "review branch main?", "range a..b?", "REVIEW RANGE a..b"])
def test_a_review_ref_question_is_a_review_draft_whatever_its_case_or_trailing_mark(q):
    d = parsed(q)
    assert isinstance(d, Draft) and d.use_case == "review" and d.anchors == ()


def test_the_prompt_names_the_built_test_and_review_use_cases_and_calls_only_root_cause_and_security_not_built():
    prompt = I.prompt_text()
    for name in (*D.TEST_USE_CASES, D.REVIEW_USE_CASE):
        assert f'"{name}"' in prompt
    assert '"code-review"' not in prompt and '"test-coverage"' not in prompt
    assert prompt.count("not built yet") == 1 and 'use "root-cause" or "security"; those two are not built yet' in prompt


def test_both_use_case_enums_of_the_grammar_are_equal_and_are_the_drafts_use_case_set():
    props = I.grammar()["properties"]
    top, reading = props["useCase"]["enum"], props["readings"]["items"]["properties"]["useCase"]["enum"]
    assert top == reading and sorted(top) == sorted(D.DRAFT_USE_CASES) and len(set(top)) == len(top)


def test_free_prose_review_with_no_model_wired_is_the_typed_not_built_error(monkeypatch):
    g, _ = world()
    f = Front((g.repo,), lambda anchor, question: {})
    with pytest.raises(NotBuiltAsk, match="not wired") as e:
        f.precheck("review my changes")
    assert e.value.detail == {"surface": "plain-language-question"}
    c = client_over(g, monkeypatch)
    c._front = f
    with pytest.raises(NotBuilt) as e2:
        c.ask(question="review my changes")
    assert e2.value.code == "not-built"
