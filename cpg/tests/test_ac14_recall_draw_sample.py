"""AC-14 recall: the fresh draw (F1), the sample driver (F1), the facts freshness refusal (F3) and the key-merge report (m10).

Plan `docs/plans/connected-code-graph-p3-tests-recall.md` 2.5; review `docs/reviews/connected-code-graph-p3-tests-recall.md` Pass 7. Offline: the
raise-injection itself needs the component venvs and is Q1's, so the driver runs here over a fake runner.
"""
from __future__ import annotations

import json
import os
import pathlib
import random
import subprocess
import sys
from typing import Any

import pytest

HERE = pathlib.Path(__file__).resolve().parent
AC14 = HERE.parent / "eval" / "ac14_recall"
sys.path.insert(0, str(AC14))

import draw as D  # noqa: E402
import sample as SM  # noqa: E402
import score as S  # noqa: E402

DATA = HERE / "data" / "ac14_recall"
OLD_SEED = "ccg-p3-tests-v1|8d1767cc3e02d9c60aae8d3909cfc91d398f81b9"
Q0 = DATA / "q0"


def stored() -> dict[str, list[dict[str, Any]]]:
    return json.loads((DATA / "draw.json").read_text(encoding="utf-8"))


# --- F1: the draw ------------------------------------------------------------------------------------------------------------------------

def test_the_seed_is_the_plan_string_with_the_pipe_and_the_full_commit():
    assert D.seed_for("8d1767cc3e02d9c60aae8d3909cfc91d398f81b9", "v1") == OLD_SEED
    assert D.seed_for("abc") == "ccg-p3-tests-v2|abc"


@pytest.mark.parametrize("comp", ["llm-gateway", "model-bench", "falkor-chat"])
def test_the_ranker_reproduces_the_stored_v1_order_from_its_own_shuffled_candidates(comp):
    """Positive control: the sort key, the seed concatenation and the direction are all pinned by the stored order."""
    want = stored()[comp]
    assert len(want) == 40
    shuffled = list(want)
    random.Random(7).shuffle(shuffled)
    assert D.rank(shuffled, OLD_SEED) == want


def test_a_different_seed_gives_a_different_order():
    want = stored()["model-bench"]
    assert D.rank(want, "ccg-p3-tests-v2|8d1767cc3e02d9c60aae8d3909cfc91d398f81b9") != want


def test_the_draw_takes_the_first_n_of_the_ranking_per_component():
    pop = {c: stored()[c] for c in stored()}
    out = D.draw(pop, OLD_SEED, n=5)
    assert {c: [r["qname"] for r in v] for c, v in out.items()} == {c: [r["qname"] for r in stored()[c][:5]] for c in stored()}


def test_a_population_with_a_repeated_qname_is_refused():
    row = stored()["llm-gateway"][0]
    with pytest.raises(D.DrawError, match="repeated"):
        D.rank([row, dict(row)], OLD_SEED)


def test_a_candidate_without_its_fields_is_refused():
    with pytest.raises(D.DrawError, match="path"):
        D.rank([{"id": "i", "qname": "q", "l0": 1, "l1": 2}], OLD_SEED)


def test_draw_cli_writes_draw_json_for_a_commit(tmp_path):
    pop = tmp_path / "pop.json"
    pop.write_text(json.dumps(stored()), encoding="utf-8")
    out = tmp_path / "draw.json"
    p = subprocess.run([sys.executable, str(AC14 / "draw.py"), "--population", str(pop), "--seed", OLD_SEED, "--n", "40", "--out", str(out)],
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    assert json.loads(out.read_text(encoding="utf-8")) == stored()
    p = subprocess.run([sys.executable, str(AC14 / "draw.py"), "--help"], capture_output=True, text=True)
    assert p.returncode == 0 and "--population" in p.stdout


# --- F1: the sample driver ---------------------------------------------------------------------------------------------------------------

def cand(i: int, comp: str = "llm-gateway") -> dict[str, Any]:
    return {"id": f"id{i}", "qname": f"{comp}/src/m.py::f{i}", "path": f"{comp}/src/m.py", "l0": 10 * i, "l1": 10 * i + 5}


def truth_out(*ids: str) -> dict[str, Any]:
    return {"failed": list(ids), "tail": "x failed", "rc": 1}


def runner(table: dict[str, dict[str, Any]], calls: list[Any] | None = None):
    def run(comp: str, cd: dict[str, Any]) -> dict[str, Any]:
        if calls is not None:
            calls.append((comp, cd["qname"]))
        return table[cd["qname"].split("::")[1]]
    return run


BASE = {"llm-gateway": {"tests/t.py::test_base"}}


def drive(draw: dict, quota: dict, table: dict, base: dict | None = None, calls: list | None = None):
    return SM.build(draw, quota, runner(table, calls), base if base is not None else BASE)


def test_candidates_are_taken_in_order_until_the_quota_has_a_failing_test_each():
    draw = {"llm-gateway": [cand(i) for i in range(5)]}
    table = {f"f{i}": truth_out(f"tests/t.py::test_{i}") for i in range(5)}
    calls: list[Any] = []
    rows, short = drive(draw, {"llm-gateway": 2}, table, calls=calls)
    assert [r["qname"].split("::")[1] for r in rows] == ["f0", "f1"] and all(r["status"] == "truth" for r in rows) and short == {}
    assert [q.split("::")[1] for _, q in calls] == ["f0", "f1"]


def test_a_try_with_no_failing_test_is_a_reported_skip_and_the_next_candidate_replaces_it():
    draw = {"llm-gateway": [cand(i) for i in range(4)]}
    table = {"f0": truth_out(), "f1": truth_out("tests/t.py::test_1"), "f2": {"failed": [], "tail": "TIMEOUT", "rc": -1},
             "f3": truth_out("tests/t.py::test_3")}
    rows, short = drive(draw, {"llm-gateway": 2}, table)
    assert [(r["qname"].split("::")[1], r["status"]) for r in rows] == [("f0", "skip-no-failing-test"), ("f1", "truth"), ("f2", "skip-hang-timeout"), ("f3", "truth")]
    assert short == {}


def test_a_function_not_found_and_a_collection_break_are_their_own_skips():
    draw = {"llm-gateway": [cand(i) for i in range(3)]}
    table = {"f0": {"skip": "function not found by ast"}, "f1": {"failed": ["tests/t.py::test_x"], "tail": "1 error in 0.1s", "rc": 2},
             "f2": truth_out("tests/t.py::test_2")}
    rows, _ = drive(draw, {"llm-gateway": 1}, table)
    assert [r["status"] for r in rows] == ["skip-function-not-found", "skip-collection", "truth"]


def test_truth_is_net_of_the_baseline_failures_and_a_try_with_only_baseline_failures_is_a_skip():
    draw = {"llm-gateway": [cand(0), cand(1)]}
    table = {"f0": truth_out("tests/t.py::test_base"), "f1": truth_out("tests/t.py::test_base", "tests/t.py::test_1")}
    rows, _ = drive(draw, {"llm-gateway": 1}, table)
    assert rows[0]["status"] == "skip-no-failing-test" and rows[1]["truth"] == ["tests/t.py::test_1"]


def test_an_exhausted_ranking_reports_the_shortfall_instead_of_passing():
    draw = {"llm-gateway": [cand(0), cand(1)]}
    rows, short = drive(draw, {"llm-gateway": 3}, {"f0": truth_out("a::t"), "f1": truth_out()})
    assert short == {"llm-gateway": 2} and len(rows) == 2


def test_rows_have_the_shape_score_py_reads_and_the_driver_output_loads_there(tmp_path):
    draw = {"llm-gateway": [cand(0)]}
    rows, _ = drive(draw, {"llm-gateway": 1}, {"f0": truth_out("tests/t.py::test_a[1]", "tests/t.py::test_a[2]")})
    assert set(rows[0]) >= {"comp", "qname", "id", "status", "truth", "tail"}
    (tmp_path / "inj_results.json").write_text(json.dumps(rows), encoding="utf-8")
    for comp in S.COMPONENT_DIR:
        for n in (1, 2):
            (tmp_path / f"base_{comp}_{n}.json").write_text(json.dumps({"failed": [], "tail": ""}), encoding="utf-8")
    fns, removed = S.load_sample(str(tmp_path))
    assert len(fns) == 1 and len(fns[0]["truth"]) == 1 and sum(removed.values()) == 0


def test_the_injector_is_called_with_the_files_relative_path_the_qualified_part_and_the_start_line():
    cd = {"id": "i", "qname": "falkor-chat/server/falkorchat/tools.py::McpToolClient.start", "path": "falkor-chat/server/falkorchat/tools.py", "l0": 1441, "l1": 1468}
    argv = SM.inject_argv("falkor-chat", cd, "/o/x.json")
    assert argv[1:] == ["falkor-chat", "falkor-chat/server/falkorchat/tools.py", "McpToolClient.start", "1441", "/o/x.json"]
    assert argv[0].endswith("inject.py")


def test_the_baselines_are_read_from_the_two_runs_per_component(tmp_path):
    for comp in S.COMPONENT_DIR:
        for n, failed in ((1, ["a::t1"]), (2, ["a::t2"])):
            (tmp_path / f"base_{comp}_{n}.json").write_text(json.dumps({"failed": failed, "tail": ""}), encoding="utf-8")
    assert SM.read_baselines(str(tmp_path))["model-bench"] == {"a::t1", "a::t2"}
    (tmp_path / "base_model-bench_2.json").unlink()
    with pytest.raises(SM.SampleError, match="model-bench"):
        SM.read_baselines(str(tmp_path))


def test_sample_dry_prints_the_candidate_order_and_counts_and_help_works(tmp_path):
    draw = tmp_path / "draw.json"
    draw.write_text(json.dumps({"llm-gateway": [cand(i) for i in range(3)], "model-bench": [cand(0, "model-bench")]}), encoding="utf-8")
    p = subprocess.run([sys.executable, str(AC14 / "sample.py"), "--draw", str(draw), "--dry", "--quota", "llm-gateway=2", "--quota", "model-bench=1"],
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    lines = p.stdout.splitlines()
    assert [l.split()[1] for l in lines[1:4]] == [f"llm-gateway/src/m.py::f{i}" for i in range(3)]
    assert "llm-gateway/src/m.py::f0" in lines[1] and "candidates 3" in p.stdout and "quota 2" in p.stdout
    assert subprocess.run([sys.executable, str(AC14 / "sample.py"), "--help"], capture_output=True, text=True).returncode == 0


# --- F3: facts freshness -----------------------------------------------------------------------------------------------------------------

FULL = "b9b23ff259d402cbe4ada853dbfd100ee15d0055"


def facts_doc(commit: str) -> dict[str, Any]:
    return {"commit": commit, "component": "c", "tests": {}}


def test_facts_at_the_runs_commit_pass_and_an_abbreviation_of_it_does_too():
    S.check_facts({"a": facts_doc(FULL), "b": facts_doc(FULL[:12])}, FULL)


def test_a_facts_record_of_another_commit_is_refused_with_a_typed_message_naming_both():
    with pytest.raises(S.FactsStale) as ei:
        S.check_facts({"llm-gateway": facts_doc("1" * 40)}, FULL)
    assert ei.value.code == "facts-commit-mismatch" and "llm-gateway" in str(ei.value) and "1" * 12 in str(ei.value) and FULL[:12] in str(ei.value)


def test_a_commit_that_only_shares_a_short_prefix_is_still_a_mismatch():
    with pytest.raises(S.FactsStale):
        S.check_facts({"a": facts_doc(FULL[:3] + "0" * 37)}, FULL)


def test_a_facts_file_older_than_the_run_is_refused_and_one_written_at_the_start_is_not(tmp_path):
    f = tmp_path / "facts.json"
    f.write_text("{}", encoding="utf-8")
    os.utime(f, (1000, 1000))
    with pytest.raises(S.FactsStale) as ei:
        S.check_facts({"a": facts_doc(FULL)}, FULL, paths={"a": str(f)}, run_started=1000.5)
    assert ei.value.code == "facts-older-than-run"
    S.check_facts({"a": facts_doc(FULL)}, FULL, paths={"a": str(f)}, run_started=1000.0)


def q0_copy(tmp_path: pathlib.Path, commit_of: dict[str, str]) -> pathlib.Path:
    d = tmp_path / "q0"
    d.mkdir()
    for f in Q0.iterdir():
        (d / f.name).write_text(f.read_text(encoding="utf-8"), encoding="utf-8")
    for comp, c in commit_of.items():
        p = d / f"facts_{comp}.json"
        doc = json.loads(p.read_text(encoding="utf-8"))
        doc["commit"] = c
        p.write_text(json.dumps(doc), encoding="utf-8")
    return d


def test_offline_refuses_a_facts_file_whose_commit_differs_from_the_answers(tmp_path):
    d = q0_copy(tmp_path, {"model-bench": "2" * 40})
    p = subprocess.run([sys.executable, str(AC14 / "score.py"), "--offline", str(d)], capture_output=True, text=True, cwd=str(HERE.parent))
    assert p.returncode == 3 and "facts-commit-mismatch" in p.stderr and "model-bench" in p.stderr and p.stdout == ""


def run_main(tmp_path: pathlib.Path, facts_commit: str, extra: list[str] | None = None, monkeypatch=None):
    args = ["--run", "--commit", FULL]
    for comp in S.COMPONENT_DIR:
        f = tmp_path / f"facts_{comp}.json"
        f.write_text(json.dumps({"commit": facts_commit, "component": comp, "tests": {}}), encoding="utf-8")
        args += ["--facts", f"{comp}={f}"]
    monkeypatch.setattr(S, "cli_ask", lambda repo: (_ for _ in ()).throw(AssertionError("asked the store")))
    return S.main(args + (extra or []))


def test_run_refuses_stale_facts_before_it_asks_anything(tmp_path, monkeypatch, capsys):
    assert run_main(tmp_path, "3" * 40, monkeypatch=monkeypatch) == 3
    assert "facts-commit-mismatch" in capsys.readouterr().err


def test_run_refuses_a_facts_file_older_than_the_marker(tmp_path, monkeypatch, capsys):
    marker = tmp_path / "sidecar.json"
    marker.write_text("{}", encoding="utf-8")
    os.utime(marker, (4_000_000_000, 4_000_000_000))  # a run "started" after the facts files were written
    assert run_main(tmp_path, FULL, ["--run-marker", str(marker)], monkeypatch) == 3
    assert "facts-older-than-run" in capsys.readouterr().err


# --- m10: keys that merge more than one class-qualified name -----------------------------------------------------------------------------

def fn(truth: dict[tuple[str, str], list[str]], comp: str = "llm-gateway", q: str = "q") -> dict[str, Any]:
    return {"comp": comp, "qname": q, "truth": truth}


def test_a_key_with_two_class_qualified_names_is_reported_with_its_names():
    k = ("llm-gateway/tests/t.py", "test_x")
    out = S.key_merges([fn({k: ["tests/t.py::TestA::test_x", "tests/t.py::TestB::test_x[1]"]})])
    assert out["count"] == 1 and out["keys"] == [{"comp": "llm-gateway", "file": k[0], "function": "test_x", "names": ["TestA::test_x", "TestB::test_x"]}]


def test_parameters_and_repeats_of_one_qualified_name_are_not_a_merge():
    k = ("llm-gateway/tests/t.py", "test_x")
    out = S.key_merges([fn({k: ["tests/t.py::TestA::test_x[a]", "tests/t.py::TestA::test_x[b::c]"]})])
    assert out == {"count": 0, "keys": []}


def test_the_two_names_may_come_from_two_functions_of_the_sample():
    k = ("llm-gateway/tests/t.py", "test_x")
    out = S.key_merges([fn({k: ["tests/t.py::TestA::test_x"]}, q="a"), fn({k: ["tests/t.py::test_x"]}, q="b")])
    assert out["count"] == 1 and out["keys"][0]["names"] == ["TestA::test_x", "test_x"]


def test_the_same_key_in_two_components_is_not_a_merge():
    k = ("t.py", "test_x")
    out = S.key_merges([fn({k: ["t.py::A::test_x"]}, comp="llm-gateway"), fn({k: ["t.py::B::test_x"]}, comp="model-bench")])
    assert out["count"] == 0


def test_score_offline_output_and_dry_carry_the_merge_report():
    p = subprocess.run([sys.executable, str(AC14 / "score.py"), "--offline", str(Q0)], capture_output=True, text=True, cwd=str(HERE.parent))
    assert p.returncode == 0, p.stderr
    assert "keyMerges" in json.loads(p.stdout)
    p = subprocess.run([sys.executable, str(AC14 / "score.py"), "--dry"], capture_output=True, text=True, cwd=str(HERE.parent))
    assert p.returncode == 0 and '"keyMerges"' in p.stdout


def test_run_with_fresh_matching_facts_gets_past_the_refusal_to_the_store(tmp_path, monkeypatch):
    """Control for the two refusals above: the only thing that stopped them is the freshness check."""
    marker = tmp_path / "sidecar.json"
    marker.write_text("{}", encoding="utf-8")
    os.utime(marker, (1000, 1000))
    with pytest.raises(AssertionError, match="asked the store"):
        run_main(tmp_path, FULL, ["--run-marker", str(marker)], monkeypatch)


def test_a_very_short_commit_prefix_is_not_an_abbreviation_of_the_runs_commit():
    with pytest.raises(S.FactsStale):
        S.check_facts({"a": facts_doc(FULL[:3])}, FULL)


def test_run_resolves_a_symbolic_commit_through_git_before_comparing(tmp_path, monkeypatch):
    seen: list[Any] = []

    def fake(cmd, **kw):
        seen.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout=FULL + "\n", stderr="")
    monkeypatch.setattr(S.subprocess, "run", fake)
    for comp in S.COMPONENT_DIR:
        f = tmp_path / f"facts_{comp}.json"
        f.write_text(json.dumps({"commit": FULL, "component": comp, "tests": {}}), encoding="utf-8")
    monkeypatch.setattr(S, "cli_ask", lambda repo: (_ for _ in ()).throw(AssertionError("asked the store")))
    args = ["--run", "--commit", "HEAD"] + [x for c in S.COMPONENT_DIR for x in ("--facts", f"{c}={tmp_path / f'facts_{c}.json'}")]
    with pytest.raises(AssertionError, match="asked the store"):
        S.main(args)
    assert seen == [["git", "rev-parse", "HEAD"]]


def test_each_component_is_netted_against_its_own_baseline_failures():
    draw = {"llm-gateway": [cand(0)], "model-bench": [cand(0, "model-bench")]}
    table = {"f0": truth_out("tests/t.py::test_only_mb_fails")}
    rows, _ = SM.build(draw, {"llm-gateway": 1, "model-bench": 1}, runner(table), {"llm-gateway": {"tests/t.py::test_only_mb_fails"}, "model-bench": set()})
    assert [(r["comp"], r["status"]) for r in rows] == [("llm-gateway", "skip-no-failing-test"), ("model-bench", "truth")]


def test_sample_main_exits_nonzero_on_a_shortfall_and_writes_every_try(tmp_path, monkeypatch):
    draw = tmp_path / "draw.json"
    draw.write_text(json.dumps({"llm-gateway": [cand(0)]}), encoding="utf-8")
    for comp in S.COMPONENT_DIR:
        for n in (1, 2):
            (tmp_path / f"base_{comp}_{n}.json").write_text(json.dumps({"failed": [], "tail": ""}), encoding="utf-8")
    monkeypatch.setattr(SM, "inject", lambda comp, c: truth_out())
    out = tmp_path / "inj_results.json"
    rc = SM.main(["--draw", str(draw), "--baselines", str(tmp_path), "--out", str(out), "--quota", "llm-gateway=1", "--quota", "model-bench=0", "--quota", "falkor-chat=0"])
    assert rc == 1 and [r["status"] for r in json.loads(out.read_text(encoding="utf-8"))] == ["skip-no-failing-test"]
