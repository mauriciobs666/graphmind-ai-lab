"""The committed v2 sample (`cpg/tests/data/ac14_recall/v2/`, plan `docs/plans/connected-code-graph-p3-tests-recall-state-coupled.md` S0b).

Offline: the data loads with the instrument (`score.load_sample`) and its recorded pair counts are the Q1 report's
(U 5, C 11, N 0 over 2,426 truth tests, as the rule before the state-coupled class classified them).
"""
from __future__ import annotations

import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
AC14 = HERE.parent / "eval" / "ac14_recall"
sys.path.insert(0, str(AC14))

import draw as D  # noqa: E402
import score as S  # noqa: E402

V2 = HERE / "data" / "ac14_recall" / "v2"
SEED = "ccg-p3-tests-v2|a20268f6274d72d2a792174282a5c430cec16521"
STOREFRONT_TEST_FILE = "falkor-chat/server/tests/test_storefront_api.py"


def recorded() -> dict:
    return json.loads((V2 / "q1_score_recorded.json").read_text(encoding="utf-8"))


def test_v2_loads_with_the_instrument_as_30_functions_and_2426_truth_tests():
    fns, removed = S.load_sample(str(V2))
    per = {c: sum(len(f["truth"]) for f in fns if f["comp"] == c) for c in S.COMPONENT_DIR}
    assert len(fns) == 30 and removed == {"llm-gateway": 0, "model-bench": 0, "falkor-chat": 0}
    assert per == {"llm-gateway": 1200, "model-bench": 855, "falkor-chat": 371}
    assert sum(per.values()) == 2426


def test_v2_has_the_six_baseline_runs_and_no_truth_test_failed_in_any():
    runs = sorted(p.name for p in V2.glob("base_*.json"))
    assert runs == [f"base_{c}_{n}.json" for c in sorted(S.COMPONENT_DIR) for n in (1, 2)]
    failed = {c: set() for c in S.COMPONENT_DIR}
    for c in S.COMPONENT_DIR:
        for n in (1, 2):
            run = set(json.loads((V2 / f"base_{c}_{n}.json").read_text())["failed"])
            assert len(run) == (56 if c == "falkor-chat" else 0)  # each run, not only their union
            failed[c] |= run
    assert len(failed["falkor-chat"]) == 56 and not failed["llm-gateway"] and not failed["model-bench"]
    for r in json.loads((V2 / "inj_results.json").read_text()):
        assert not set(r["truth"]) & failed[r["comp"]]


def test_v2_recorded_classes_are_the_q1_report_U5_C11_N0_over_2426():
    rec = recorded()
    assert rec["classes"] == {"U": 5, "C": 11, "N": 0}
    assert rec["truthTests"] == 2426 and rec["listed"] == 2410 and rec["missing"] == 16
    assert rec["M1"]["undisclosed"] == 5 and rec["M1"]["pass"] is False
    assert len(rec["misses"]) == 16
    by_class = {c: sum(1 for m in rec["misses"] if m["class"] == c) for c in "UCN"}
    assert by_class == {"U": 5, "C": 11, "N": 0}


def test_v2_recorded_truth_count_equals_what_the_instrument_loads_from_the_data():
    fns, _ = S.load_sample(str(V2))
    assert recorded()["truthTests"] == sum(len(f["truth"]) for f in fns)


def test_the_five_recorded_U_pairs_are_the_three_storefront_tests_of_one_file():
    u = [m["test"].split("::")[0] + "::" + m["test"].split("::")[-1] for m in recorded()["misses"] if m["class"] == "U"]
    assert sorted(u) == sorted([
        STOREFRONT_TEST_FILE + "::test_every_row_of_the_table_was_produced_by_execution",
        STOREFRONT_TEST_FILE + "::test_every_row_of_the_table_was_produced_by_execution",
        STOREFRONT_TEST_FILE + "::test_every_row_of_the_table_was_produced_by_execution",
        STOREFRONT_TEST_FILE + "::test_no_response_this_file_observed_is_missing_from_the_table",
        STOREFRONT_TEST_FILE + "::test_the_raises_a_route_can_reach_are_exactly_what_the_exemptions_assume",
    ])


def test_the_stored_draw_is_the_ranking_of_the_v2_seed():
    stored = json.loads((V2 / "draw.json").read_text(encoding="utf-8"))
    assert all(D.rank(rows, SEED) == rows for rows in stored.values())
