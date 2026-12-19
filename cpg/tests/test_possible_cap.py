"""T3 of ``docs/plans/connected-code-graph-p3-test-map-rework.md`` §2.2: ``possible`` tests are ranked and capped at ``answer.TESTS_POSSIBLE_MAX``; ``confirmed`` tests never are; three disclosure
fields; V21 reads the cap from the constant (never from the document it validates); the renderer sentence. The planted AC-14 cases (HUB1, HUB2, CAP200, CAP201) run in ``test_ac14_planted.py``."""
from __future__ import annotations

import copy
import json

import pytest
from engine_answer_helpers import hid
from test_answer import anchor_of, mk_sym, rejects, t_entry, tm_doc

from ccg import answer
from ccg.engine import config
from ccg.engine import tests_map as TM
from ccg.render import render_markdown


def _row(name, *, repo="r-anchor", path=None, distance=1, status="possible"):
    return {"symbolId": hid(name), "repoId": repo, "path": path or f"t/{name}.py", "distance": distance, "status": status}


def test_the_cap_is_200_and_the_engine_config_reexports_that_constant():
    assert answer.TESTS_POSSIBLE_MAX == 200
    assert config.TESTS_POSSIBLE_MAX is answer.TESTS_POSSIBLE_MAX


def test_the_plan_literal_1000_possible_lists_200_and_discloses_800_with_nearest_unlisted_distance_2():
    rows = [_row(f"a{n:04d}", distance=1) for n in range(100)] + [_row(f"b{n:04d}", distance=2) for n in range(120)] + [_row(f"c{n:04d}", distance=3) for n in range(780)]
    kept, not_listed, nearest = TM._cap_possible(rows, {"r-anchor"})
    assert (len(kept), not_listed, nearest) == (200, 800, 2)
    assert sorted(e["distance"] for e in kept) == [1] * 100 + [2] * 100


def test_the_nearest_distance_unlisted_is_the_nearest_of_the_cut_ones_not_the_farthest_kept():
    rows = [_row(f"a{n:03d}", distance=1) for n in range(200)] + [_row("z1", distance=4), _row("z2", distance=7)]
    assert TM._cap_possible(rows, {"r-anchor"})[1:] == (2, 4)


def test_below_and_at_the_cap_nothing_is_cut_and_one_over_cuts_one():
    for n, want in ((199, 0), (200, 0), (201, 1)):
        kept, not_listed, nearest = TM._cap_possible([_row(f"a{i:03d}") for i in range(n)], {"r-anchor"})
        assert (len(kept), not_listed) == (min(n, 200), want)
        assert (nearest is None) == (want == 0)


def test_confirmed_tests_are_never_capped_and_do_not_count_against_the_possible_cap():
    rows = [_row(f"c{n:03d}", status="confirmed", distance=9) for n in range(300)] + [_row(f"p{n:03d}", distance=1) for n in range(200)]
    kept, not_listed, _ = TM._cap_possible(rows, {"r-anchor"})
    assert sum(e["status"] == "confirmed" for e in kept) == 300 and sum(e["status"] == "possible" for e in kept) == 200 and not_listed == 0


def test_a_nearer_possible_does_not_displace_a_farther_confirmed_test():
    rows = [_row("far", status="confirmed", distance=30)] + [_row(f"p{n:03d}", distance=1) for n in range(250)]
    kept, _, _ = TM._cap_possible(rows, {"r-anchor"})
    assert hid("far") in {e["symbolId"] for e in kept}


def _kept(rows, anchor_repos, cap, monkeypatch):
    monkeypatch.setattr(answer, "TESTS_POSSIBLE_MAX", cap)
    return {e["symbolId"] for e in TM._cap_possible(rows, anchor_repos)[0]}


def test_distance_outranks_the_anchors_repository(monkeypatch):
    rows = [_row("near_other", repo="aaa", distance=1), _row("mid_own", repo="zzz-anchor", distance=2)]
    assert _kept(rows, {"zzz-anchor"}, 1, monkeypatch) == {hid("near_other")}


def test_at_one_distance_the_anchors_repository_comes_before_an_earlier_repo_id(monkeypatch):
    rows = [_row("other", repo="aaa", distance=2), _row("own", repo="zzz-anchor", distance=2)]
    assert _kept(rows, {"zzz-anchor"}, 1, monkeypatch) == {hid("own")}
    assert _kept(rows, set(), 1, monkeypatch) == {hid("other")}                            # no anchor repository: repoId decides


def test_then_path_then_symbol_id_decide(monkeypatch):
    rows = [_row("p_b", path="t/b.py"), _row("p_a", path="t/a.py")]
    assert _kept(rows, {"r-anchor"}, 1, monkeypatch) == {hid("p_a")}
    same_path = [_row("q1", path="t/a.py"), _row("q2", path="t/a.py")]
    assert _kept(same_path, {"r-anchor"}, 1, monkeypatch) == {min(hid("q1"), hid("q2"))}


def _possible_doc(n):
    return tm_doc("tests-for-change", tests=[t_entry(f"t{i:04d}", f"tests/t{i:04d}.py", 5, status="possible", evidence="static") for i in range(n)])


def test_v21_reads_the_cap_from_the_constant_not_from_the_document(monkeypatch):
    doc = tm_doc("tests-for-change")
    answer.validate(doc)
    rejects(doc, lambda d: d["testMap"].update(possibleTestsCap=201), "V21.*possibleTestsCap")
    rejects(doc, lambda d: d["testMap"].pop("possibleTestsCap"), "possibleTestsCap")                  # the schema now says so too (R5c)
    monkeypatch.setattr(answer, "TESTS_POSSIBLE_MAX", 5)
    with pytest.raises(answer.AnswerError, match="V21.*possibleTestsCap"):                # the document still says 200: it is the document that is wrong now
        answer.validate(doc)


def test_v21_rejects_more_than_the_cap_possible_tests_but_accepts_exactly_the_cap_and_any_number_of_confirmed():
    answer.validate(_possible_doc(200))
    with pytest.raises(answer.AnswerError, match="V21.*at most 200 possible"):
        answer.validate(_possible_doc(201))
    answer.validate(tm_doc("tests-for-change", tests=[t_entry(f"t{i:04d}", f"tests/t{i:04d}.py", 5) for i in range(268)]))


def test_v21_wants_the_two_cut_fields_together_or_not_at_all():
    doc = _possible_doc(200)
    rejects(doc, lambda d: d["testMap"].update(possibleTestsNotListed=3), "V21.*together")
    rejects(doc, lambda d: d["testMap"].update(nearestUnlistedDistance=5), "V21.*together")
    both = copy.deepcopy(doc)
    both["testMap"].update(possibleTestsNotListed=3, nearestUnlistedDistance=5)
    answer.validate(both)


def test_the_schema_keeps_label_1_3_and_the_cut_fields_at_least_one():
    doc = tm_doc("tests-for-change")
    assert doc["answerSchemaVersion"] == "1.3"
    for key in ("possibleTestsNotListed", "nearestUnlistedDistance"):
        bad = copy.deepcopy(doc)
        bad["testMap"].update(possibleTestsNotListed=1, nearestUnlistedDistance=1)
        bad["testMap"][key] = 0
        with pytest.raises(answer.AnswerError):
            answer.validate(bad)


def test_the_renderer_says_the_cut_with_the_count_and_the_nearest_distance_and_says_nothing_when_nothing_was_cut():
    doc = tm_doc("tests-for-change")
    assert "further possible tests not listed" not in render_markdown(doc)
    doc["testMap"].update(possibleTestsNotListed=800, nearestUnlistedDistance=2)
    assert "800 further possible tests not listed (nearest at distance 2)." in render_markdown(doc)


def test_a_planted_answer_of_268_confirmed_and_200_possible_tests_stays_within_0_6_mb():
    """Plan §2.2: 415 bytes an entry, at most 268 confirmed (``ConfigSource.get``) plus 200 possible. Entries are padded to the plan's figure so the bound is not met by short names."""
    pad = "x" * 260
    tests = [t_entry(f"t{i:04d}_{pad}", f"tests/{pad}/t{i:04d}.py", 5, status="confirmed" if i < 268 else "possible") for i in range(468)]
    doc = tm_doc("tests-for-change", tests=tests)
    size = len(answer.dumps(doc))
    assert size / 468 >= 415 and size <= 600_000, size


def test_the_answer_json_names_the_three_fields_exactly():
    doc = _cut_doc(not_listed=800)
    tm = json.loads(answer.dumps(doc))["testMap"]
    assert (tm["possibleTestsCap"], tm["possibleTestsNotListed"], tm["nearestUnlistedDistance"]) == (200, 800, 2)


# --- R5 (docs/reviews/connected-code-graph-p3-c-impl.md): V21 as tight as the answer's rules -------------------------------------------------------------------------------------------------

def _cut_doc(*, listed=200, not_listed=3, nearest=2, distance=2):
    doc = tm_doc("tests-for-change", tests=[t_entry(f"t{i:04d}", f"tests/t{i:04d}.py", 5, status="possible", evidence="static", distance=distance) for i in range(listed)])
    doc["testMap"].update(possibleTestsNotListed=not_listed, nearestUnlistedDistance=nearest)
    return doc


def test_v21_a_cut_answer_lists_exactly_the_cap_many_possible_tests():
    answer.validate(_cut_doc())                                                                       # control: the engine's shape
    with pytest.raises(answer.AnswerError, match="V21.*exactly 200 possible"):
        answer.validate(_cut_doc(listed=199))


def test_v21_the_nearest_unlisted_distance_is_not_below_the_farthest_listed_possible_test():
    answer.validate(_cut_doc(distance=2, nearest=2))                                                  # control: equal is the engine's tie case
    with pytest.raises(answer.AnswerError, match="V21.*nearestUnlistedDistance"):
        answer.validate(_cut_doc(distance=3, nearest=2))


def test_v21_a_runtime_test_that_names_an_anchor_forbids_listing_that_anchor_unmeasured():
    runtime = t_entry("test_rt", "tests/test_rt.py", 5, evidence="runtime")
    ok = tm_doc("tests-for-change", tests=[runtime], unmeasured=[])                                   # control: named by a runtime test, not listed
    answer.validate(ok)
    bad = copy.deepcopy(ok)
    bad["testMap"]["unmeasuredAnchors"] = runtime["anchors"]
    with pytest.raises(answer.AnswerError, match="V21.*unmeasuredAnchors"):
        answer.validate(bad)


def test_the_schema_requires_possible_tests_cap_so_an_external_validator_rejects_its_absence():
    schema = json.loads(answer.SCHEMA_PATH.read_text())
    assert "possibleTestsCap" in schema["$defs"]["TestMap"]["required"]


def test_v21_a_both_test_naming_two_anchors_does_not_forbid_listing_one_of_them_unmeasured():
    """A ``both`` test's anchors hold its static anchors too: the document cannot show which anchor its runtime edge reaches, so only a ``runtime`` test's anchors exclude an anchor from the list."""
    other = mk_sym("fb", "svc/other.py", 7)
    first = tm_doc("tests-for-change")["interpretation"]["request"]["anchors"][0]
    both = t_entry("test_both", "tests/test_both.py", 5, evidence="both", anchors=[first["symbolId"], other["symbolId"]])
    doc = tm_doc("tests-for-change", tests=[both], unmeasured=[first["symbolId"]])
    doc["interpretation"]["request"]["anchors"].append(anchor_of(other))
    answer.validate(doc)
