"""T3 of ``docs/plans/connected-code-graph-p3-test-map-rework.md`` §2.2: ``possible`` tests are ranked and capped at ``answer.TESTS_POSSIBLE_MAX``; ``confirmed`` tests never are; three disclosure
fields; V21 reads the cap from the constant (never from the document it validates); the renderer sentence. The planted AC-14 cases (HUB1, HUB2, CAP200, CAP201) run in ``test_ac14_planted.py``."""
from __future__ import annotations

import copy
import json

import pytest
from engine_answer_helpers import hid
from test_answer import rejects, t_entry, tm_doc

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
    rejects(doc, lambda d: d["testMap"].pop("possibleTestsCap"), "V21.*possibleTestsCap")
    monkeypatch.setattr(answer, "TESTS_POSSIBLE_MAX", 5)
    with pytest.raises(answer.AnswerError, match="V21.*possibleTestsCap"):                # the document still says 200: it is the document that is wrong now
        answer.validate(doc)


def test_v21_rejects_more_than_the_cap_possible_tests_but_accepts_exactly_the_cap_and_any_number_of_confirmed():
    answer.validate(_possible_doc(200))
    with pytest.raises(answer.AnswerError, match="V21.*at most 200 possible"):
        answer.validate(_possible_doc(201))
    answer.validate(tm_doc("tests-for-change", tests=[t_entry(f"t{i:04d}", f"tests/t{i:04d}.py", 5) for i in range(268)]))


def test_v21_wants_the_two_cut_fields_together_or_not_at_all():
    doc = tm_doc("tests-for-change")
    rejects(doc, lambda d: d["testMap"].update(possibleTestsNotListed=3), "V21.*together")
    rejects(doc, lambda d: d["testMap"].update(nearestUnlistedDistance=2), "V21.*together")
    both = copy.deepcopy(doc)
    both["testMap"].update(possibleTestsNotListed=3, nearestUnlistedDistance=2)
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
    assert "800 further possible tests not listed (nearest at distance 2); the recipe lists them." in render_markdown(doc)


def test_a_planted_answer_of_268_confirmed_and_200_possible_tests_stays_within_0_6_mb():
    """Plan §2.2: 415 bytes an entry, at most 268 confirmed (``ConfigSource.get``) plus 200 possible. Entries are padded to the plan's figure so the bound is not met by short names."""
    pad = "x" * 260
    tests = [t_entry(f"t{i:04d}_{pad}", f"tests/{pad}/t{i:04d}.py", 5, status="confirmed" if i < 268 else "possible") for i in range(468)]
    doc = tm_doc("tests-for-change", tests=tests)
    size = len(answer.dumps(doc))
    assert size / 468 >= 415 and size <= 600_000, size


def test_the_answer_json_names_the_three_fields_exactly():
    doc = tm_doc("tests-for-change")
    doc["testMap"].update(possibleTestsNotListed=800, nearestUnlistedDistance=2)
    tm = json.loads(answer.dumps(doc))["testMap"]
    assert (tm["possibleTestsCap"], tm["possibleTestsNotListed"], tm["nearestUnlistedDistance"]) == (200, 800, 2)
