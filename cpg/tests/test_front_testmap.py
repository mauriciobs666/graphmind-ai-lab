"""P3 C5b: the plain-language front reaches the two test use cases (``ccg.front``), through the parsers, the resolver and the clients.

"tests for X", "test map X", "untested X" and the earlier "test coverage" are the two built test use cases; the interpreter's ``test-coverage`` is a test map; an unbuilt use case is
still refused whole. A test question that names several symbols is asked back with the use case in each option, never a direction.
"""
from __future__ import annotations

import io
import json

import pytest
from front_helpers import FrontReader
from test_clients_testmap import Reader as _TestMapReads
from tests_map_helpers import MapReader, sym_anchor, world

from ccg import answer
from ccg.answer import normalize_question
from ccg.front import resolve as R
from ccg.front.parsers import parse
from ccg.front.resolve import Draft, NotBuiltAsk, refuse_unbuilt
from clients import common
from clients.cli import main as cli
from clients.common import Client


class FrontMapReader(FrontReader, MapReader):
    pass


def parsed(q):
    return parse(normalize_question(q))


@pytest.mark.parametrize("q,use_case", [("tests for m.py::A", "tests-for-change"), ("tests-for-change m.py::A", "tests-for-change"), ("test map m.py::A", "test-map"),
                                        ("untested m.py::A", "test-map"), ("test coverage m.py::A", "test-map"), ("coverage m.py::A", "test-map")])
def test_a_test_question_is_a_draft_of_its_use_case_with_no_direction(q, use_case):
    d = parsed(q)
    assert isinstance(d, Draft) and (d.use_case, d.direction) == (use_case, None) and len(d.anchors) == 1


def test_a_question_without_an_anchor_for_a_test_word_is_free_prose_and_impact_words_are_unchanged():
    assert parsed("test map") is None
    assert parsed("impact m.py::A").use_case == "impact" and parsed("m.py::A").use_case == "impact"


def test_a_test_draft_is_built_and_its_question_is_its_use_case_and_the_interpreters_test_coverage_is_a_test_map():
    q = normalize_question("test map m.py::A")
    for use_case, want in (("tests-for-change", ("tests-for-change",)), ("test-map", ("test-map",)), ("test-coverage", ("test-map",))):
        assert refuse_unbuilt(Draft(use_case, None, parsed(q).anchors), q) == want


def test_an_unbuilt_use_case_beside_a_test_use_case_is_refused_whole():
    q = normalize_question("test map m.py::A")
    d = Draft("test-map", None, parsed(q).anchors, readings=(R.Reading("security", None),))
    with pytest.raises(NotBuiltAsk, match="security"):
        refuse_unbuilt(d, q)


def test_two_readings_ask_each_question_in_a_fixed_order_and_a_test_option_carries_direction_impact():
    q = normalize_question("test map m.py::A")
    d = Draft("impact", "depends-on", parsed(q).anchors, readings=(R.Reading("test-map", None), R.Reading("tests-for-change", None), R.Reading("impact", "impact")))
    assert R.directions(d) == ("impact", "depends-on", "tests-for-change", "test-map")
    g, ids_ = world()
    opts = R.options([sym_anchor(g, ids_, "A")], R.directions(d))
    assert [(o["useCase"], o["direction"]) for o in opts] == [("impact", "impact"), ("impact", "depends-on"), ("tests-for-change", "impact"), ("test-map", "impact")]


def client_over(g, monkeypatch):
    monkeypatch.setattr(common, "system_repos", lambda system, manifest=None: ("repo-a", "repo-b"))
    return Client("shop", host="127.0.0.1", port=16399, reader_factory=lambda s, h, p, **kw: FrontMapReader(g))


@pytest.mark.parametrize("q,use_case", [("tests for m.py::A", "tests-for-change"), ("test map m.py::A", "test-map")])
def test_the_default_front_answers_a_test_question_as_the_structured_ask(q, use_case, monkeypatch):
    g, _ = world()
    c = client_over(g, monkeypatch)
    by_question = c.ask(question=q)
    by_request = c.ask({"useCase": use_case, "anchor": {"kind": "symbol", "repo": "repo-a", "qname": "m.py::A"}})
    answer.validate(by_question)
    assert answer.dumps(by_question) == answer.dumps(by_request) and by_question["interpretation"]["request"]["useCase"] == use_case


def test_the_cli_question_flag_answers_a_test_question(monkeypatch):
    g, _ = world()
    out, err = io.StringIO(), io.StringIO()
    code = cli.main(["ask", "--question", "test map m.py::A"], client_factory=lambda s: client_over(g, monkeypatch), stdout=out, stderr=err)
    assert (code, err.getvalue()) == (0, "") and json.loads(out.getvalue())["interpretation"]["request"]["useCase"] == "test-map"
