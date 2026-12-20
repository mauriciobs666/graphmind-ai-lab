"""The committed v3 sample and the Q1b closing records (`cpg/tests/data/ac14_recall/v3/`, report `docs/test-reports/connected-code-graph-p3-tests-recall-q1b-report.md`).

Offline: the data loads with the instrument (`score.load_sample`), its recorded classes are the report's, and the stored draw is the ranking of
the v3 seed over the population read from the freeze commit `F` with the committed extractor (`git show`, no checkout; skipped when `F` is not
in the clone).
"""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
AC14 = HERE.parent / "eval" / "ac14_recall"
REPO = HERE.parent.parent
sys.path.insert(0, str(AC14))

import draw as D  # noqa: E402
import q1b_analyze as A  # noqa: E402
import q1b_population as POP  # noqa: E402
import score as S  # noqa: E402

DATA = HERE / "data" / "ac14_recall"
V3 = DATA / "v3"
FREEZE = "4a0b2dc585c600ba95f044a5a7872262bafad9aa"
SEED = f"ccg-p3-tests-v3|{FREEZE}"


def rec(name: str) -> dict:
    return json.loads((V3 / name).read_text(encoding="utf-8"))


def sidecar_runs() -> list[dict]:
    """The three merged coverage runs a `tests-for-change` answer reported (`readback.txt`: one JSON line per run)."""
    return [json.loads(line) for line in (V3 / "readback.txt").read_text().splitlines() if line.startswith("{")]


def test_v3_loads_with_the_instrument_as_30_functions_and_2404_truth_pairs():
    fns, removed = S.load_sample(str(V3))
    per = {c: sum(len(f["truth"]) for f in fns if f["comp"] == c) for c in S.COMPONENT_DIR}
    assert len(fns) == 30 and removed == {"llm-gateway": 0, "model-bench": 0, "falkor-chat": 0}
    assert per == {"llm-gateway": 1282, "model-bench": 872, "falkor-chat": 250}
    assert sum(per.values()) == 2404
    assert len({(f["comp"], k) for f in fns for k in f["truth"]}) == 1139


def test_v3_has_the_six_baseline_runs_and_no_truth_test_failed_in_any():
    runs = sorted(p.name for p in V3.glob("base_*.json"))
    assert runs == [f"base_{c}_{n}.json" for c in sorted(S.COMPONENT_DIR) for n in (1, 2)]
    failed = {c: set() for c in S.COMPONENT_DIR}
    for c in S.COMPONENT_DIR:
        for n in (1, 2):
            run = set(json.loads((V3 / f"base_{c}_{n}.json").read_text())["failed"])
            assert len(run) == (56 if c == "falkor-chat" else 0)
            failed[c] |= run
    for r in json.loads((V3 / "inj_results.json").read_text()):
        assert not set(r["truth"]) & failed[r["comp"]]


def test_the_sample_log_has_31_tries_30_truth_and_the_one_recorded_skip():
    last = json.loads((V3 / "sample.log").read_text().splitlines()[-1])
    assert last == {"shortfall": {}, "skips": [["falkor-chat/server/falkorchat/api.py::get_context", "skip-no-failing-test"]], "tries": 31, "truth": 30}


def test_v3_recorded_classes_are_U0_C0_N4_with_the_1282_872_250_split():
    r = rec("v3_score_recorded.json")
    assert r["classes"] == {"U": 0, "C": 0, "N": 4} and r["truthTests"] == 2404
    assert r["listed"] == 2400 and r["missing"] == 4 and r["M1"]["undisclosed"] == 0 and r["M1"]["pass"] is True
    assert r["unattributedChildren"] == {"falkor-chat": 0, "llm-gateway": 0, "model-bench": 0}
    assert {c: s["truthTests"] for c, s in r["bySuite"].items()} == {"llm-gateway": 1282, "model-bench": 872, "falkor-chat": 250}
    assert len(r["misses"]) == 4 and {m["class"] for m in r["misses"]} == {"N"}
    assert r["nByStateCoupledAlone"] == 1


def test_v1_at_F_recorded_classes_are_U0_C1_N15_over_the_frozen_sample():
    r = rec("v1_at_F_score_recorded.json")
    assert r["classes"] == {"U": 0, "C": 1, "N": 15} and r["truthTests"] == 1024
    assert r["listed"] == 1008 and r["missing"] == 16
    fns, _ = S.load_sample(str(DATA))
    assert sum(len(f["truth"]) for f in fns) == 1024
    assert len({m["qname"] for m in r["misses"]}) == 1 and r["misses"][0]["qname"].endswith("keyholder.py::check_deployment")


def test_the_positive_control_recorded_N7_U0_over_219_pairs():
    r = rec("pc3_score_recorded.json")
    assert r["classes"] == {"U": 0, "C": 0, "N": 7} and r["truthTests"] == 219 and r["listed"] == 212 and r["missing"] == 7
    assert r["M1"]["undisclosed"] == 0 and r["nByStateCoupledAlone"] == 7


def test_the_scan_of_P_at_F_is_11_4_5_and_equals_the_sidecar_state_coupled_counts():
    scan = rec("scan_P_at_F.json")
    assert {c: v["count"] for c, v in scan.items()} == {"falkor-chat": 11, "llm-gateway": 4, "model-bench": 5}
    assert all(len(v["tests"]) == v["count"] and v["unparsable"] == 0 for v in scan.values())
    by_root = {f["measuredRoots"][0]: f for f in sidecar_runs()}
    assert {r: f["stateCoupledTests"] for r, f in by_root.items()} == {
        "falkor-chat/server/falkorchat": 11, "llm-gateway/src/llmgateway": 4, "model-bench/modelbench": 5}


def test_the_sidecars_carry_the_run_commit_f1e3b670_not_the_freeze_commit():
    facts = sidecar_runs()
    assert len(facts) == 3
    assert {f["commit"] for f in facts} == {f["builtCommit"] for f in facts} == {"f1e3b670c719f456af0783f0ca9a24710b9e25a1"}
    assert (V3 / "readback.txt").read_text().startswith("rc 0 stamp")
    assert "llm-gateway rc=0" in (V3 / "coverage_summary.txt").read_text()


def test_the_six_anchor_answers_are_under_the_bound():
    out = (V3 / "anchors_out.txt").read_text()
    m5 = json.loads(out[out.index("{"):])
    assert m5["pass"] is True and m5["boundBytes"] == 600000 and len(m5["anchors"]) == 6
    assert max(a["bytes"] for a in m5["anchors"].values()) == 209234 and not any(a["overBound"] for a in m5["anchors"].values())
    assert set(json.loads((V3 / "anchor_qnames.json").read_text())) == set(m5["anchors"])


def test_the_analyzer_reproduces_the_report_denominators_from_the_recorded_score():
    a = A.analyze(str(V3), rec("v3_score_recorded.json"))
    assert (a["truthPairs"], a["distinctTruthTests"], a["classes"]) == (2404, 1139, {"C": 0, "N": 4, "U": 0})
    assert a["distinctMissingTests"] == {"C": 0, "N": 2, "U": 0}
    assert round(100 * a["CN_over_pairs"], 4) == 0.1664 and round(100 * a["CN_over_distinctTests"], 4) == 0.1756
    assert (a["W_any"], a["W_only"]) == (2, 0)
    v1 = A.analyze(str(DATA), rec("v1_at_F_score_recorded.json"))
    assert v1["classes"] == {"C": 1, "N": 15, "U": 0} and round(100 * v1["CN_over_pairs"], 4) == 1.5625


def _has(commit: str) -> bool:
    return subprocess.run(["git", "cat-file", "-e", f"{commit}^{{commit}}"], cwd=REPO, capture_output=True).returncode == 0


def test_the_stored_draw_is_the_ranking_of_the_v3_seed_over_the_population_at_F():
    if not _has(FREEZE):
        pytest.skip("the freeze commit 4a0b2dc5 is not in this clone (a shallow clone)")
    pop = POP.population(FREEZE)
    assert {c: len(v) for c, v in pop.items()} == {"llm-gateway": 273, "model-bench": 514, "falkor-chat": 697}
    stored = json.loads((V3 / "draw.json").read_text())
    assert D.draw(pop, SEED, 40) == stored


def test_the_stored_draw_reranks_to_itself_under_the_v3_seed_and_not_under_the_v2_seed():
    stored = json.loads((V3 / "draw.json").read_text())
    assert all(D.rank(rows, SEED) == rows for rows in stored.values())
    assert any(D.rank(rows, "ccg-p3-tests-v2|" + FREEZE) != rows for rows in stored.values())
