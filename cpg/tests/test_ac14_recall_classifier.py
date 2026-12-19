"""The AC-14 recall instrument (`cpg/eval/ac14_recall/`, plan `docs/plans/connected-code-graph-p3-tests-recall.md` step U0).

Planted truths: each case is a fixture facts record plus a fixture answer, and asserts the labels, the disclosure and M1 to M5 the plan's
2.2/2.5 rules give. They are written so that the instrument's named mutants (order-based precedence, PU widened to any ``Popen``, the notice
ignored, PM counted as disclosed, W disclosing a W+F test, F over builtin fixtures) turn a case red; the mutant table is in the U0 hand-off.
"""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys
from typing import Any

import pytest

HERE = pathlib.Path(__file__).resolve().parent
AC14 = HERE.parent / "eval" / "ac14_recall"
sys.path.insert(0, str(AC14))

import classify as C  # noqa: E402
import facts as FX  # noqa: E402
import lister as L  # noqa: E402
import score as S  # noqa: E402
import validity as V  # noqa: E402

COMP = "llm-gateway"
PATH = "llm-gateway/tests/test_x.py"


def nid(name: str) -> str:
    return f"tests/test_x.py::{name}"


def key(name: str) -> C.Key:
    return (PATH, name)


def launch(argv0: str = "python", kind: str = "popen", py: bool = True, data: Any = "absent", attributed: Any = "absent") -> dict[str, Any]:
    ln: dict[str, Any] = {"argv0": argv0, "kind": kind, "pid": 4242, "pythonCapable": py}
    if data != "absent":
        ln["dataFile"] = data
    if attributed != "absent":
        ln["attributed"] = attributed
    return ln


def fixture(name: str, scope: str, repo: bool = True) -> dict[str, Any]:
    return {"name": name, "scope": scope, "repoDefined": repo}


# a tmp_path-only test's real closure (review Pass 2 probe): a builtin session fixture, tmp_path, request
TMP_PATH_CLOSURE = [fixture("tmp_path_factory", "session", False), fixture("tmp_path", "function", False), fixture("request", "function", False)]


def facts_of(**tests: dict[str, Any]) -> dict[str, Any]:
    return {nid(n): {"fixtures": r.get("fixtures", []), "launches": r.get("launches", [])} for n, r in tests.items()}


def doc(cap: bool = False, notice: bool = False, runs: list[dict[str, Any]] | None = None, tests: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    tm: dict[str, Any] = {"tests": tests or [], "runs": runs if runs is not None else [{"status": "merged"}]}
    if cap:
        tm["possibleTestsNotListed"] = 5
    d: dict[str, Any] = {"testMap": tm, "stamp": "s0"}
    if notice:
        d["notices"] = [{"code": C.NOTICE_CODE}]
    return d


def run(unmeasured: Any = None, unattr: Any = None, process: Any = None) -> dict[str, Any]:
    r: dict[str, Any] = {"status": "merged"}
    for k, v in (("unmeasuredProcessTests", unmeasured), ("unattributedFixtureTests", unattr), ("processTests", process)):
        if v is not None:
            r[k] = v
    return r


def function(missing: list[str], listed: list[str] = (), window: list[str] = (), answer: dict[str, Any] | None = None, comp: str = COMP) -> dict[str, Any]:
    truth = {key(n): [nid(n)] for n in [*missing, *listed]}
    return {"comp": comp, "qname": f"{comp}/src/m.py::f", "truth": truth,
            "listed": {key(n): [("confirmed", "both")] for n in listed}, "windowKeys": {key(n) for n in window},
            "answer": C.answer_info(answer or doc())}


def one(name: str, facts: dict[str, Any], window: bool = False, answer: dict[str, Any] | None = None) -> dict[str, Any]:
    """The single miss ``name`` of a function, classified."""
    res = C.classify_function(function([name], window=[name] if window else [], answer=answer), facts)
    assert len(res["misses"]) == 1
    return res["misses"][0]


# --- one case per label -------------------------------------------------------------------------------------------------------------

def test_w_only_is_disclosed_by_the_cap_sentence():
    m = one("test_a", facts_of(test_a={}), window=True, answer=doc(cap=True))
    assert (m["labels"], m["disclosed"]) == (["W"], True)


def test_w_only_without_the_cap_sentence_is_undisclosed():
    m = one("test_a", facts_of(test_a={}), window=True, answer=doc(cap=False))
    assert (m["labels"], m["disclosed"], m["undisclosedLabels"]) == (["W"], False, ["W"])


def test_pu_with_the_notice_and_the_process_line_is_disclosed():
    f = facts_of(test_a={"launches": [launch(data=False)]})
    m = one("test_a", f, answer=doc(notice=True, runs=[run(unmeasured=3, process=9)]))
    assert (m["labels"], m["disclosed"]) == (["PU"], True)


def test_pu_with_an_unknown_run_is_disclosed_by_the_unknown_line():
    f = facts_of(test_a={"launches": [launch(data=False)]})
    assert one("test_a", f, answer=doc(notice=True, runs=[run()]))["disclosed"] is True  # a run that predates the record: the "unknown" line is printed


def test_pu_without_the_notice_is_undisclosed():
    f = facts_of(test_a={"launches": [launch(data=False)]})
    m = one("test_a", f, answer=doc(notice=False, runs=[run(unmeasured=3, process=9)]))
    assert (m["labels"], m["disclosed"]) == (["PU"], False)


def test_pu_with_the_notice_but_no_process_line_is_undisclosed():
    f = facts_of(test_a={"launches": [launch(data=False)]})
    # the notice rides only for a fixture reason: the run says 0 of 9 unmeasured, so no process line is printed for this test
    assert one("test_a", f, answer=doc(notice=True, runs=[run(unmeasured=0, process=9, unattr=2)]))["disclosed"] is False


def test_pm_is_undisclosed_even_with_the_notice():
    f = facts_of(test_a={"launches": [launch(data=True, attributed=False)]})
    m = one("test_a", f, answer=doc(notice=True, runs=[run(unmeasured=3, process=9, unattr=2)]))
    assert (m["labels"], m["disclosed"]) == (["PM"], False)


def test_an_attributed_measured_launch_carries_no_process_label():
    f = facts_of(test_a={"launches": [launch(data=True, attributed=True)]})
    assert one("test_a", f)["labels"] == ["X"]


def test_p_unresolved_in_plain_facts_mode_is_its_own_label_and_never_disclosed():
    f = facts_of(test_a={"launches": [launch()]})  # Q0: no dataFile information
    m = one("test_a", f, answer=doc(notice=True, runs=[run(unmeasured=3, process=9)]))
    assert (m["labels"], m["disclosed"]) == (["P?"], False)


def test_f_at_module_scope_is_undisclosed_even_with_the_notice_and_the_run_field():
    f = facts_of(test_a={"fixtures": [fixture("stored", "module")]})
    m = one("test_a", f, answer=doc(notice=True, runs=[run(unmeasured=0, process=1, unattr=2)]))
    assert (m["labels"], m["fixtureScopes"], m["disclosed"]) == (["F"], ["module"], False)


def test_f_at_session_scope_with_the_run_field_and_the_notice_is_disclosed():
    f = facts_of(test_a={"fixtures": [fixture("schema", "session")]})
    m = one("test_a", f, answer=doc(notice=True, runs=[run(unmeasured=0, process=1, unattr=2)]))
    assert (m["labels"], m["disclosed"]) == (["F"], True)


def test_f_at_session_scope_without_the_run_field_is_undisclosed():
    f = facts_of(test_a={"fixtures": [fixture("schema", "session")]})
    m = one("test_a", f, answer=doc(notice=True, runs=[run(unmeasured=0, process=1)]))  # the notice rides (rule e), but no count above 0
    assert (m["labels"], m["disclosed"]) == (["F"], False)


def test_f_at_session_scope_with_the_field_but_no_notice_is_undisclosed():
    f = facts_of(test_a={"fixtures": [fixture("schema", "session")]})
    assert one("test_a", f, answer=doc(notice=False, runs=[run(unattr=2)]))["disclosed"] is False


def test_f_at_session_and_module_scope_together_is_undisclosed():
    f = facts_of(test_a={"fixtures": [fixture("schema", "session"), fixture("stored", "module")]})
    assert one("test_a", f, answer=doc(notice=True, runs=[run(unattr=2)]))["disclosed"] is False


def test_a_tmp_path_only_test_missing_in_process_is_x_and_undisclosed():
    f = facts_of(test_a={"fixtures": TMP_PATH_CLOSURE})
    m = one("test_a", f, answer=doc(notice=True, runs=[run(unmeasured=3, process=9, unattr=2)]))
    assert (m["labels"], m["fixtureScopes"], m["disclosed"]) == (["X"], [], False)


def test_a_launch_of_git_is_neither_pm_nor_pu_so_an_in_process_miss_stays_x():
    f = facts_of(test_a={"launches": [launch("git", py=False, data=False)]})
    m = one("test_a", f, answer=doc(notice=True, runs=[run(unmeasured=3, process=9)]))
    assert (m["labels"], m["disclosed"]) == (["X"], False)


def test_a_shell_launch_without_data_is_pu():
    f = facts_of(test_a={"launches": [launch("bash", py=True, data=False)]})
    assert one("test_a", f)["labels"] == ["PU"]


@pytest.mark.parametrize("kind", ["system", "fork"])
def test_an_opaque_launch_is_pu(kind):
    f = facts_of(test_a={"launches": [launch(None, kind=kind, py=False, data=False)]})
    assert one("test_a", f)["labels"] == ["PU"]


# --- label sets, not precedence --------------------------------------------------------------------------------------------------

def test_w_plus_f_at_module_scope_is_undisclosed_and_carries_both_labels():
    f = facts_of(test_a={"fixtures": [fixture("stored", "module")]})
    m = one("test_a", f, window=True, answer=doc(cap=True, notice=True, runs=[run(unattr=2)]))
    assert (m["labels"], m["disclosed"], m["undisclosedLabels"]) == (["F", "W"], False, ["F"])


def test_w_plus_f_at_session_scope_needs_both_the_cap_sentence_and_the_notice():
    f = facts_of(test_a={"fixtures": [fixture("schema", "session")]})
    both = one("test_a", f, window=True, answer=doc(cap=True, notice=True, runs=[run(unattr=2)]))
    only_cap = one("test_a", f, window=True, answer=doc(cap=True, notice=False, runs=[run(unattr=2)]))
    only_notice = one("test_a", f, window=True, answer=doc(cap=False, notice=True, runs=[run(unattr=2)]))
    assert (both["disclosed"], only_cap["disclosed"], only_notice["disclosed"]) == (True, False, False)


def test_pu_plus_pm_carries_both_and_is_undisclosed():
    f = facts_of(test_a={"launches": [launch(data=False), launch(data=True, attributed=False)]})
    m = one("test_a", f, answer=doc(notice=True, runs=[run(unmeasured=3, process=9)]))
    assert (m["labels"], m["disclosed"], m["undisclosedLabels"]) == (["PM", "PU"], False, ["PM"])


def test_a_w_miss_that_also_launches_pu_is_disclosed_only_with_both_mechanisms():
    f = facts_of(test_a={"launches": [launch(data=False)]})
    ok = one("test_a", f, window=True, answer=doc(cap=True, notice=True, runs=[run(unmeasured=3, process=9)]))
    no_notice = one("test_a", f, window=True, answer=doc(cap=True, notice=False, runs=[run(unmeasured=3, process=9)]))
    assert (ok["labels"], ok["disclosed"], no_notice["disclosed"]) == (["PU", "W"], True, False)


# --- the positive control and the metrics -----------------------------------------------------------------------------------------

def test_positive_control_an_in_process_miss_in_a_test_that_spawns_git_gives_m1_above_zero():
    """The classifier must be able to fail: this miss has no cap, no notice-covered launch and no fixture, so nothing discloses it."""
    f = facts_of(test_a={"launches": [launch("git", py=False, data=False)]}, test_b={"launches": [launch(data=False)]})
    ans = doc(cap=True, notice=True, runs=[run(unmeasured=1, process=2, unattr=1)])  # every disclosure mechanism is on
    res = C.classify_function(function(["test_a", "test_b"], answer=ans), f)
    out = C.summarize([res])
    assert out["M1"]["undisclosed"] == 1 and out["M1"]["pass"] is False
    assert out["M1"]["undisclosedTests"] == [f"{PATH}::test_a"]


def test_a_run_of_disclosed_f_session_misses_over_the_ceiling_gives_m1_zero_m3_over_and_m2_without_them():
    names = [f"test_s{i}" for i in range(5)]
    listed = [f"test_l{i}" for i in range(95)]
    f = facts_of(**{n: {"fixtures": [fixture("schema", "session")]} for n in names})
    ans = doc(notice=True, runs=[run(unmeasured=0, process=1, unattr=5)])
    res = C.classify_function(function(names, listed=listed, answer=ans), f)
    out = C.summarize([res], ceiling=0.03, w_ceiling=0.01)
    assert out["missing"] == 5 and out["truthTests"] == 100
    assert out["M1"]["undisclosed"] == 0 and out["M1"]["pass"] is True
    assert out["M3"]["disclosed"] == 5 and out["M3"]["share"] == 0.05 and out["M3"]["overCeiling"] is True
    assert out["M3"]["wAny"] == 0 and out["M3"]["wOverCeiling"] is False
    assert out["M2"]["denominator"] == 95 and out["M2"]["numerator"] == 95 and out["M2"]["recall"] == 1.0  # the five are not in M2's denominator


def test_m2_denominator_excludes_pu_but_keeps_pm_x_and_f_at_module():
    f = facts_of(test_pu={"launches": [launch(data=False)]}, test_pm={"launches": [launch(data=True, attributed=False)]},
                 test_x={}, test_fm={"fixtures": [fixture("stored", "module")]})
    res = C.classify_function(function(["test_pu", "test_pm", "test_x", "test_fm"], listed=["test_ok"]), f)
    out = C.summarize([res])
    assert out["truthTests"] == 5 and out["M2"]["excludedUnmeasurable"] == 1 and out["M2"]["denominator"] == 4
    assert out["M2"]["recall"] == 0.25 and out["M1"]["undisclosed"] == 4 and out["labelSets"] == {"F": 1, "PM": 1, "PU": 1, "X": 1}


def test_m3_w_ceiling_counts_any_miss_carrying_w_and_reports_w_only_apart():
    f = facts_of(test_w={}, test_wf={"fixtures": [fixture("schema", "session")]})
    ans = doc(cap=True, notice=True, runs=[run(unattr=1)])
    res = C.classify_function(function(["test_w", "test_wf"], listed=[f"t{i}" for i in range(198)], window=["test_w", "test_wf"], answer=ans), f)
    m3 = C.summarize([res], ceiling=0.03, w_ceiling=0.005)["M3"]
    assert (m3["wAny"], m3["wOnly"], m3["disclosed"]) == (2, 1, 2)
    assert m3["wOverCeiling"] is True and m3["overCeiling"] is False  # 2 of 200 is 1 %: over 0.5 %, under 3 %


def test_m1_counts_p_unresolved_but_reports_the_ones_only_unresolved_apart():
    f = facts_of(test_p={"launches": [launch()]}, test_x={})
    out = C.summarize([C.classify_function(function(["test_p", "test_x"]), f)])
    assert out["M1"]["undisclosed"] == 2 and out["M1"]["ofWhichOnlyPUnresolved"] == 1


def test_m4_counts_truth_tests_found_by_the_static_half():
    fn = function([], listed=["a", "b", "c"])
    fn["listed"][key("a")] = [("confirmed", "runtime")]
    fn["listed"][key("b")] = [("confirmed", "static")]
    fn["listed"][key("c")] = [("confirmed", "both")]
    out = C.summarize([C.classify_function(fn, {})])
    assert out["M4"] == {"staticFound": 2, "notFoundByStatic": 1, "truthTests": 3}


def test_m2_numerator_is_confirmed_only_so_a_listed_possible_test_is_not_recalled():
    fn = function([], listed=["a", "b"])
    fn["listed"][key("b")] = [("possible", "static")]
    out = C.summarize([C.classify_function(fn, {})])
    assert (out["M2"]["numerator"], out["M2"]["denominator"]) == (1, 2)


def test_m5_reports_bytes_confirmed_and_the_bound():
    big = {"testMap": {"tests": [{"status": "confirmed"}, {"status": "possible"}], "pad": "x" * C.M5_BYTES_BOUND}}
    small = {"testMap": {"tests": [{"status": "confirmed"}]}}
    out = C.m5({"big": big, "small": small}, {"small": 7})
    assert out["anchors"]["small"]["ran"] == 7 and out["anchors"]["small"]["confirmed"] == 1 and out["anchors"]["big"]["overBound"] is True
    assert out["pass"] is False and C.m5({"small": small})["pass"] is True


def test_a_node_id_with_no_facts_is_x_and_counted_never_silently_dropped():
    res = C.classify_function(function(["test_a"]), {})
    assert res["misses"][0]["labels"] == ["X"] and res["nodeidsWithoutFacts"] == 1


def test_a_parametrized_key_unions_the_labels_of_all_its_node_ids():
    fn = {"comp": COMP, "qname": "q", "truth": {key("test_a"): [nid("test_a[1]"), nid("test_a[2]")]}, "listed": {}, "windowKeys": set(),
          "answer": C.answer_info(doc())}
    f = {nid("test_a[1]"): {"fixtures": [], "launches": []}, nid("test_a[2]"): {"fixtures": [fixture("stored", "module")], "launches": []}}
    assert C.classify_function(fn, f)["misses"][0]["labels"] == ["F"]


def test_truth_key_strips_parameters_before_splitting_on_dots_and_colons():
    assert C.truth_key("p.py", "TestC::test_a[1.5]") == ("p.py", "test_a")
    assert C.truth_key("p.py", "tests/p.py::TestC::test_b[a::b.c]") == ("p.py", "test_b")
    assert C.truth_key("p.py", "tests/p.py::TestC.test_m") == ("p.py", "test_m")


def test_answer_info_reads_the_cap_sentence_the_notice_and_only_merged_runs():
    d = doc(cap=True, notice=True, runs=[{"status": "stale", "unattributedFixtureTests": 9}, run(unmeasured=0, process=4, unattr=2)])
    info = C.answer_info(d)
    assert info["capSentence"] is True and info["notice"] is True
    assert info["runs"] == [{"processTests": 4, "unmeasuredProcessTests": 0, "unattributedFixtureTests": 2}]
    assert C.answer_info({"testMap": {"tests": []}}) == {"capSentence": False, "notice": False, "runs": []}


# --- the facts reader (U2a feeds its real output through it) ------------------------------------------------------------------------

GOOD = {"commit": "c" * 40, "component": COMP, "unattributedChildren": 0,
        "tests": {nid("test_a"): {"fixtures": [fixture("stored", "module")], "launches": [launch(data=True, attributed=True)]}}}


def test_facts_reader_round_trips_a_good_record(tmp_path):
    p = tmp_path / "facts.json"
    p.write_text(json.dumps(GOOD, sort_keys=True))
    assert FX.read_facts(str(p)) == GOOD


@pytest.mark.parametrize("break_it", [
    lambda d: d.pop("tests"),
    lambda d: d.pop("commit"),
    lambda d: d.update(unattributedChildren=-1),
    lambda d: d["tests"][nid("test_a")]["fixtures"][0].update(scope="forever"),
    lambda d: d["tests"][nid("test_a")]["fixtures"][0].pop("repoDefined"),
    lambda d: d["tests"][nid("test_a")]["launches"][0].update(kind="spawn"),
    lambda d: d["tests"][nid("test_a")]["launches"][0].update(dataFile="yes"),
    lambda d: d["tests"][nid("test_a")].pop("launches"),
])
def test_facts_reader_refuses_a_malformed_record(break_it):
    d = json.loads(json.dumps(GOOD))
    break_it(d)
    with pytest.raises(FX.FactsError):
        FX.validate(d)


# --- the lister ----------------------------------------------------------------------------------------------------------------------

def hub(n_possible: int, n_confirmed: int = 2, stamps: list[str] | None = None):
    """A fake ``ask`` serving ``possibleTestsWindow`` pages of one ordering by the plan's 2.1 semantics (confirmed only at offset 0)."""
    confirmed = [{"qname": f"t.py::c{i}", "path": "t.py", "status": "confirmed", "evidence": "both"} for i in range(n_confirmed)]
    possible = [{"qname": f"t.py::p{i:04d}", "path": "t.py", "status": "possible", "evidence": "static"} for i in range(n_possible)]
    calls: list[dict[str, Any]] = []

    def ask(req: dict[str, Any]) -> dict[str, Any]:
        w = req["possibleTestsWindow"]
        calls.append(w)
        page = possible[w["offset"]:w["offset"] + w["limit"]]
        tm: dict[str, Any] = {"tests": (confirmed if w["offset"] == 0 else []) + page, "possibleTestsTotal": n_possible}
        after = n_possible - w["offset"] - len(page)
        if after > 0:
            tm["possibleTestsNotListed"] = after
        stamp = (stamps[len(calls) - 1] if stamps else "s0")
        return {"stamp": stamp, "testMap": tm}
    ask.calls = calls  # type: ignore[attr-defined]
    return ask


def test_lister_pages_concatenate_with_no_duplicate_and_the_last_page_has_no_after_count():
    ask = hub(1000)
    out = L.list_all(ask, {"useCase": "tests-for-change"}, limit=200)
    names = [t["qname"] for t in out["tests"]]
    assert out["pages"] == 5 and len(names) == 1002 and len(set(names)) == 1002
    assert [t["qname"] for t in out["tests"] if t["status"] == "possible"] == [f"t.py::p{i:04d}" for i in range(1000)]
    assert [c["offset"] for c in ask.calls] == [0, 200, 400, 600, 800] and out["possibleTotal"] == 1000


def test_lister_reads_one_page_when_nothing_is_cut():
    out = L.list_all(hub(150), {}, limit=200)
    assert out["pages"] == 1 and len(out["tests"]) == 152


def test_lister_aborts_when_the_stamp_changes_between_pages():
    with pytest.raises(L.ListerError, match="stamp changed"):
        L.list_all(hub(1000, stamps=["s0", "s0", "s1", "s1", "s1"]), {}, limit=200)


def test_lister_refuses_a_page_with_no_progress():
    def ask(req):
        return {"stamp": "s", "testMap": {"tests": [], "possibleTestsNotListed": 3}}
    with pytest.raises(L.ListerError, match="refusing to loop"):
        L.list_all(ask, {})


def test_lister_does_not_alter_the_callers_request():
    req = {"useCase": "tests-for-change", "anchor": {"kind": "symbol"}}
    L.list_all(hub(10), req)
    assert req == {"useCase": "tests-for-change", "anchor": {"kind": "symbol"}}


def test_score_orchestrates_default_answer_lister_and_classifier_on_one_snapshot():
    pages = hub(300, n_confirmed=0)

    def ask(req):
        if "possibleTestsWindow" in req:
            d = pages(req)
        else:  # the default answer: the first possible test only, the rest cut
            d = {"stamp": "s0", "testMap": {"tests": [{"qname": "t.py::p0000", "path": "t.py", "status": "possible", "evidence": "static"}],
                                            "possibleTestsNotListed": 299, "runs": [{"status": "merged"}]}}
        for t in d["testMap"]["tests"]:
            t["path"] = PATH
        return d
    fn = {"comp": COMP, "qname": "q", "truth": {(PATH, "p0000"): ["tests/t.py::p0000"], (PATH, "p0100"): ["tests/t.py::p0100"]}}
    out = S.score([fn], ask, {COMP: {"tests": {}}}, "repo")
    assert out["missing"] == 1 and out["misses"][0]["test"] == f"{PATH}::p0100"
    assert out["misses"][0]["labels"] == ["W"] and out["M1"]["undisclosed"] == 0


def test_score_refuses_a_listing_on_another_snapshot_than_the_default_answer():
    ask_hub = hub(10, n_confirmed=0)

    def ask(req):
        if "possibleTestsWindow" in req:
            return ask_hub(req)
        return {"stamp": "other", "testMap": {"tests": []}}
    with pytest.raises(L.ListerError, match="different snapshots"):
        S.score([{"comp": COMP, "qname": "q", "truth": {}}], ask, {COMP: {"tests": {}}}, "repo")


# --- validity over whole components -------------------------------------------------------------------------------------------------

def _git(repo: pathlib.Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), "-c", "user.email=q@x", "-c", "user.name=q", *args], check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture()
def repo(tmp_path):
    for d in ("llm-gateway/src", "llm-gateway/tests", "model-bench/modelbench", "falkor-chat/server/falkorchat", "cpg"):
        (tmp_path / d).mkdir(parents=True)
        (tmp_path / d / "a.py").write_text("x = 1\n")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-qm", "build")
    return tmp_path


def test_validity_passes_on_an_unchanged_tree_and_ignores_other_components(repo):
    build = _git(repo, "rev-parse", "HEAD")
    (repo / "cpg" / "a.py").write_text("x = 2\n")
    _git(repo, "commit", "-qam", "cpg only")
    assert V.check(str(repo), "HEAD", build) == {"valid": True, "build": build, "commit": "HEAD", "changed": []}


@pytest.mark.parametrize("rel", ["llm-gateway/tests/a.py", "model-bench/modelbench/a.py", "falkor-chat/server/falkorchat/a.py", "llm-gateway/src/a.py"])
def test_validity_names_a_change_anywhere_in_the_whole_components(repo, rel):
    build = _git(repo, "rev-parse", "HEAD")
    (repo / rel).write_text("x = 3\n")
    _git(repo, "commit", "-qam", "touch")
    res = V.check(str(repo), "HEAD", build)
    assert res["valid"] is False and res["changed"] == [rel]


def test_validity_at_head_of_this_repository_is_a_defined_answer():
    res = V.check(str(HERE.parents[1]), "HEAD")
    assert set(res) == {"valid", "build", "commit", "changed"} and res["build"].startswith("8d1767cc")


# --- the frozen sample ----------------------------------------------------------------------------------------------------------------

def test_the_frozen_sample_is_20_functions_and_1024_truth_tests_split_286_702_36():
    fns, removed = S.load_sample()
    per: dict[str, int] = {}
    for f in fns:
        per[f["comp"]] = per.get(f["comp"], 0) + len(f["truth"])
    assert len(fns) == 20 and sum(per.values()) == 1024
    assert per == {"llm-gateway": 286, "model-bench": 702, "falkor-chat": 36} and removed == {"llm-gateway": 0, "model-bench": 0, "falkor-chat": 0}


def test_score_dry_prints_20_functions_and_1024_truth_tests():
    p = subprocess.run([sys.executable, str(AC14 / "score.py"), "--dry"], capture_output=True, text=True, cwd=str(HERE.parent))
    assert p.returncode == 0 and "functions 20  truth tests 1024" in p.stdout


def test_a_baseline_failure_is_never_truth(tmp_path):
    import shutil
    for f in S_files():
        shutil.copy(f, tmp_path / f.name)
    data = json.loads((tmp_path / "inj_results.json").read_text())
    victim = next(r for r in data if r["status"] == "truth" and r["comp"] == "llm-gateway")
    (tmp_path / "base_llm-gateway_2.json").write_text(json.dumps({"failed": [victim["truth"][0]], "tail": "x"}))
    fns, removed = S.load_sample(str(tmp_path))
    hits = sum(1 for r in data if r["status"] == "truth" and r["comp"] == "llm-gateway" and victim["truth"][0] in r["truth"])  # one test can fail under several injections
    assert removed["llm-gateway"] == hits >= 1 and sum(len(f["truth"]) for f in fns) == 1024 - hits


def S_files():
    return sorted(pathlib.Path(S.SAMPLE).glob("*.json"))


def test_nothing_in_the_instrument_or_the_sample_names_the_qa_scratch():
    bad = []
    for p in [*AC14.glob("*.py"), *pathlib.Path(S.SAMPLE).glob("*.md")]:
        text = p.read_text()
        if any(s in text for s in ("scratchpad", "claude-1000", "/mnt/wslg")):
            bad.append(p.name)
    assert bad == []


# --- boundaries and the per-suite view (added after the mutation pass) ----------------------------------------------------------------

def test_f_at_session_scope_with_a_run_count_of_zero_is_undisclosed():
    f = facts_of(test_a={"fixtures": [fixture("schema", "session")]})
    assert one("test_a", f, answer=doc(notice=True, runs=[run(unmeasured=1, process=2, unattr=0)]))["disclosed"] is False


def test_m3_exactly_at_the_ceiling_is_not_over():
    f = facts_of(test_a={})
    res = C.classify_function(function(["test_a"], listed=["test_b"], window=["test_a"], answer=doc(cap=True)), f)
    m3 = C.summarize([res], ceiling=0.5, w_ceiling=0.5)["M3"]
    assert m3["share"] == 0.5 and m3["overCeiling"] is False and m3["wOverCeiling"] is False


def test_the_per_suite_view_carries_the_same_ceilings_and_its_own_counts():
    f = facts_of(test_a={})
    a = C.classify_function(function(["test_a"], listed=["test_b"], window=["test_a"], answer=doc(cap=True), comp="llm-gateway"), f)
    b = C.classify_function(function([], listed=["test_c"], comp="model-bench"), {})
    out = C.summarize([a, b], ceiling=0.03, w_ceiling=0.01)
    assert sorted(out["bySuite"]) == ["llm-gateway", "model-bench"]
    assert (out["bySuite"]["llm-gateway"]["M3"]["ceiling"], out["bySuite"]["llm-gateway"]["M3"]["wCeiling"]) == (0.03, 0.01)
    assert out["bySuite"]["llm-gateway"]["missing"] == 1 and out["bySuite"]["model-bench"]["missing"] == 0 and out["missing"] == 1


def test_a_w_miss_in_a_tmp_path_only_test_stays_w_only_and_disclosed():
    f = facts_of(test_a={"fixtures": TMP_PATH_CLOSURE})
    m = one("test_a", f, window=True, answer=doc(cap=True))
    assert (m["labels"], m["disclosed"]) == (["W"], True)  # a builtin session fixture must not turn this into W+F
