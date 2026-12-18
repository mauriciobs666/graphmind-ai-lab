"""C-1001 P3 step A5, plain language: ``label X``, ``relationship X``, ``table x`` and ``env X`` name a data point (``ccg.front.parsers``, ``ccg.front.resolve``).

Offline, invented names; the point is read through the same ``cp_by_key`` read as a route's."""
from __future__ import annotations

import pytest
from engine_answer_helpers import AnswerReader, hexify
from engine_walk_helpers import G

from ccg.answer import normalize_question
from ccg.front.draft import Draft
from ccg.front.parsers import parse
from ccg.front.resolve import resolve_draft


def p(q):
    return parse(normalize_question(q))


def groups(d):
    return [[(s.text, s.kind_hint) for s in g.spans] for g in d.anchors]


@pytest.mark.parametrize("q,want", [
    ("label Widget", [[("label Widget", "label")]]),
    ("Label Widget?", [[("Label Widget", "label")]]),
    ("relationship OWNS", [[("relationship OWNS", "relationship")]]),
    ("table orders", [[("table orders", "table")]]),
    ("table public.Orders", [[("table public.Orders", "table")]]),
    ("env DB_URL", [[("env DB_URL", "env")]]),
])
def test_a_data_word_and_its_name_are_one_group_of_one_verbatim_span(q, want):
    d = p(q)
    assert isinstance(d, Draft) and d.use_case == "impact" and d.direction is None and groups(d) == want
    assert all(s.text in normalize_question(q) for g in d.anchors for s in g.spans)


@pytest.mark.parametrize("q,direction", [("label Widget impact", "impact"), ("depends-on env DB_URL", "depends-on"), ("table orders depends-on", "depends-on")])
def test_the_use_case_word_still_states_the_direction(q, direction):
    assert p(q).direction == direction


@pytest.mark.parametrize("q", ["label", "the label Widget", "label a/b.py", "table", "env impact", "what is a label Widget"])
def test_a_data_word_without_a_plain_name_is_not_an_anchor(q):
    d = p(q)
    assert d is None or not any(s.kind_hint in ("label", "relationship", "table", "env") for g in d.anchors for s in g.spans)


def world():
    g = G()
    for cp, key, kind in (("cpW", "label:Widget", "data_entity"), ("cpO", "rel:OWNS", "data_entity"), ("cpT", "table:orders", "data_entity"), ("cpE", "env:DB_URL", "env_var")):
        g.cp(cp, key, kind=kind)
    return hexify(g)


@pytest.mark.parametrize("q,name", [("label Widget impact", "cpW"), ("relationship OWNS impact", "cpO"), ("table Orders impact", "cpT"), ("env DB_URL impact", "cpE")])
def test_the_name_resolves_to_its_point_with_the_key_of_its_kind(q, name):
    g, ids_ = world()
    q = normalize_question(q)
    got = resolve_draft(AnswerReader(g), parse(q), q, ("repo-a",))
    assert got.status == "resolved" and got.anchor.cp_id == ids_[name] and got.direction == "impact"


def test_an_unknown_name_is_an_unknown_name_not_an_empty_answer():
    g, _ = world()
    q = normalize_question("label Nope impact")
    got = resolve_draft(AnswerReader(g), parse(q), q, ("repo-a",))
    assert got.status == "ambiguous" and got.ambiguity_kind == "unknown-name"


def test_a_label_is_not_a_table_of_the_same_name():
    g, _ = world()
    q = normalize_question("table Widget impact")
    got = resolve_draft(AnswerReader(g), parse(q), q, ("repo-a",))
    assert got.status != "resolved"
