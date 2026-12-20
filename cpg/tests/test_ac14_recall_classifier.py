"""The AC-14 recall instrument (`cpg/eval/ac14_recall/`, plan `docs/plans/connected-code-graph-p3-tests-recall.md` step U0).

Planted truths: each case is a fixture facts record plus a fixture answer, and asserts the labels, the disclosure class (N, C, U) and M1 to M5
the plan's 2.2/2.5 rules give (U0b: the label-disclosure rules of U0 are replaced by the classes; G1 and G2 of review Pass 6 have their own cases).
The named mutants of the plan row (N on one qualifying label, PU trusted over unattributed children, N without the notice, N before the checks, W as N,
U counted as C, the 1 % ceiling over C + N) each turn a case red; the mutant table is in the U0b hand-off.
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
    return {nid(n): {"fixtures": r.get("fixtures", []), "launches": r.get("launches", []), **({"stateCoupled": r["stateCoupled"]} if "stateCoupled" in r else {})}
            for n, r in tests.items()}


def doc(cap: bool = False, notice: bool = False, runs: list[dict[str, Any]] | None = None, tests: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    tm: dict[str, Any] = {"tests": tests or [], "runs": runs if runs is not None else [{"status": "merged"}]}
    if cap:
        tm["possibleTestsNotListed"] = 5
    d: dict[str, Any] = {"testMap": tm, "stamp": "s0"}
    if notice:
        d["notices"] = [{"code": C.NOTICE_CODE}]
    return d


def run(unmeasured: Any = None, unattr: Any = None, process: Any = None, sc: Any = None) -> dict[str, Any]:
    r: dict[str, Any] = {"status": "merged"}
    for k, v in (("unmeasuredProcessTests", unmeasured), ("unattributedFixtureTests", unattr), ("processTests", process), ("stateCoupledTests", sc)):
        if v is not None:
            r[k] = v
    return r


def function(missing: list[str], listed: list[str] = (), window: list[str] = (), answer: dict[str, Any] | None = None, comp: str = COMP) -> dict[str, Any]:
    truth = {key(n): [nid(n)] for n in [*missing, *listed]}
    return {"comp": comp, "qname": f"{comp}/src/m.py::f", "truth": truth,
            "listed": {key(n): [("confirmed", "both")] for n in listed}, "windowKeys": {key(n) for n in window},
            "answer": C.answer_info(answer or doc())}


def one(name: str, facts: dict[str, Any], window: bool = False, answer: dict[str, Any] | None = None, uc: Any = 0, unmeasured: Any = None,
        sc_list: Any = None) -> dict[str, Any]:
    """The single miss ``name`` of a function, classified (``uc``: the component's ``unattributedChildren``; ``unmeasured``: the record's set, None derives it;
    ``sc_list``: the record's ``stateCoupledTests`` node ids, None = not stated)."""
    res = C.classify_function(function([name], window=[name] if window else [], answer=answer), facts, uc, unmeasured, sc_list)
    assert len(res["misses"]) == 1
    return res["misses"][0]


# --- labels (reported attributes) -----------------------------------------------------------------------------------------------------

def labels(name: str, f: dict[str, Any], window: bool = False) -> list[str]:
    return one(name, f, window=window)["labels"]


def test_w_label_is_the_window_listing():
    assert labels("test_a", facts_of(test_a={}), window=True) == ["W"]
    assert labels("test_a", facts_of(test_a={})) == ["X"]


def test_a_launch_without_data_file_information_is_p_unresolved_not_pu_or_pm():
    assert labels("test_a", facts_of(test_a={"launches": [launch()]})) == ["P?"]


def test_a_measured_unattributed_launch_is_pm_and_an_attributed_one_carries_no_process_label():
    assert labels("test_a", facts_of(test_a={"launches": [launch(data=True, attributed=False)]})) == ["PM"]
    assert labels("test_a", facts_of(test_a={"launches": [launch(data=True, attributed=True)]})) == ["X"]


def test_a_shell_launch_without_data_is_pu():
    assert labels("test_a", facts_of(test_a={"launches": [launch("bash", py=True, data=False)]})) == ["PU"]


@pytest.mark.parametrize("kind", ["system", "fork"])
def test_an_opaque_launch_is_pu(kind):
    assert labels("test_a", facts_of(test_a={"launches": [launch(None, kind=kind, py=False, data=False)]})) == ["PU"]


def test_a_launch_of_git_is_neither_pm_nor_pu_so_the_test_stays_x():
    assert labels("test_a", facts_of(test_a={"launches": [launch("git", py=False, data=False)]})) == ["X"]


def test_f_carries_its_scopes_and_builtin_fixtures_do_not_count():
    m = one("test_a", facts_of(test_a={"fixtures": [fixture("stored", "module"), fixture("schema", "session")]}))
    assert (m["labels"], m["fixtureScopes"]) == (["F"], ["module", "session"])
    assert one("test_a", facts_of(test_a={"fixtures": TMP_PATH_CLOSURE}))["labels"] == ["X"]


def test_a_parametrized_key_unions_the_labels_of_all_its_node_ids():
    fn = {"comp": COMP, "qname": "q", "truth": {key("test_a"): [nid("test_a[1]"), nid("test_a[2]")]}, "listed": {}, "windowKeys": set(),
          "answer": C.answer_info(doc())}
    f = {nid("test_a[1]"): {"fixtures": [], "launches": []}, nid("test_a[2]"): {"fixtures": [fixture("stored", "module")], "launches": []}}
    assert C.classify_function(fn, f)["misses"][0]["labels"] == ["F"]


def test_a_node_id_with_no_facts_is_x_and_counted_never_silently_dropped():
    res = C.classify_function(function(["test_a"]), {})
    assert res["misses"][0]["labels"] == ["X"] and res["nodeidsWithoutFacts"] == 1


# --- the disclosure class: N, C, U ------------------------------------------------------------------------------------------------------

PU_F = facts_of(test_a={"launches": [launch(data=False)]})
NOTICED = doc(cap=True, notice=True, runs=[run(unmeasured=3, process=9)])
F_SESSION = facts_of(test_a={"fixtures": [fixture("schema", "session")]})
FIXTURE_NOTICED = doc(cap=True, notice=True, runs=[run(unattr=2)])


def klass(name: str, f: dict[str, Any], window: bool, answer: dict[str, Any], uc: Any = 0, unmeasured: Any = None) -> dict[str, Any]:
    return one(name, f, window=window, answer=answer, uc=uc, unmeasured=unmeasured)


def test_a_w_only_test_is_c_with_or_without_the_notice():
    for ans in (doc(cap=True), doc(cap=True, notice=True, runs=[run(unmeasured=3, process=9, unattr=2)])):
        assert klass("test_a", facts_of(test_a={}), True, ans)["class"] == "C"


def test_a_pu_test_in_the_unmeasured_set_with_the_notice_is_n():
    m = klass("test_a", PU_F, True, NOTICED)
    assert (m["labels"], m["class"], m["notNBecause"]) == (["PU", "W"], "N", [])


def test_a_pu_test_not_in_the_listing_is_n_too_when_the_notice_discloses_it():
    assert klass("test_a", PU_F, False, doc(notice=True, runs=[run(unmeasured=3, process=9)]))["class"] == "N"


def test_the_same_pu_test_without_the_notice_is_c_in_the_listing_and_u_outside_it():
    ans = doc(cap=True, notice=False, runs=[run(unmeasured=3, process=9)])
    assert klass("test_a", PU_F, True, ans)["class"] == "C"
    assert klass("test_a", PU_F, False, ans)["class"] == "U"


def test_the_same_pu_test_with_the_notice_but_outside_the_unmeasured_set_is_c():
    m = klass("test_a", PU_F, True, NOTICED, unmeasured=set())
    assert (m["class"], "not in the facts record's unmeasured set" in m["notNBecause"]) == ("C", True)


def test_a_pu_test_in_the_record_s_own_unmeasured_set_is_n_and_one_outside_it_is_not():
    assert klass("test_a", PU_F, True, NOTICED, unmeasured={nid("test_a")})["class"] == "N"
    assert klass("test_a", PU_F, True, NOTICED, unmeasured={nid("test_b")})["class"] == "C"


def test_the_notice_with_the_process_field_at_zero_or_unknown_does_not_make_a_pu_test_n():
    # the notice rides for a fixture reason (or the run predates the record): the run field does not say this test is unmeasured
    for runs in ([run(unmeasured=0, process=9, unattr=2)], [run()], [{"status": "stale", "unmeasuredProcessTests": 5}]):
        assert klass("test_a", PU_F, True, doc(cap=True, notice=True, runs=runs))["class"] == "C"


def test_an_f_session_test_in_the_unattributed_set_with_the_notice_is_n():
    m = klass("test_a", F_SESSION, True, FIXTURE_NOTICED)
    assert (m["labels"], m["class"]) == (["F", "W"], "N")
    assert klass("test_a", facts_of(test_a={"fixtures": [fixture("pkg", "package")]}), True, FIXTURE_NOTICED)["class"] == "N"


def test_an_f_session_test_is_c_without_the_notice_or_with_the_fixture_field_at_zero_or_absent():
    for ans in (doc(cap=True, notice=False, runs=[run(unattr=2)]), doc(cap=True, notice=True, runs=[run(unattr=0)]), doc(cap=True, notice=True, runs=[run(process=1)])):
        assert klass("test_a", F_SESSION, True, ans)["class"] == "C"


def test_f_at_module_or_class_scope_is_c_even_with_the_notice_and_every_run_field():
    full = doc(cap=True, notice=True, runs=[run(unmeasured=3, process=9, unattr=2)])
    for scope in ("module", "class"):
        assert klass("test_a", facts_of(test_a={"fixtures": [fixture("stored", scope)]}), True, full)["class"] == "C"


def test_f_at_session_and_module_together_is_c():
    f = facts_of(test_a={"fixtures": [fixture("schema", "session"), fixture("stored", "module")]})
    assert klass("test_a", f, True, FIXTURE_NOTICED)["class"] == "C"


def test_a_pm_test_is_c_even_with_the_notice_and_every_run_field():
    f = facts_of(test_a={"launches": [launch(data=True, attributed=False)]})
    assert klass("test_a", f, True, doc(cap=True, notice=True, runs=[run(unmeasured=3, process=9, unattr=2)]))["class"] == "C"


def test_p_unresolved_is_never_n_even_with_the_notice():
    assert klass("test_a", facts_of(test_a={"launches": [launch()]}), True, NOTICED)["class"] == "C"


# G1: N needs every label other than W to qualify
def test_pu_beside_pm_is_c_not_n():
    f = facts_of(test_a={"launches": [launch(data=False), launch(data=True, attributed=False)]})
    m = klass("test_a", f, True, NOTICED, unmeasured={nid("test_a")})
    assert (m["labels"], m["class"]) == (["PM", "PU", "W"], "C")


def test_pu_beside_f_at_module_scope_is_c_not_n():
    f = facts_of(test_a={"launches": [launch(data=False)], "fixtures": [fixture("stored", "module")]})
    m = klass("test_a", f, True, doc(cap=True, notice=True, runs=[run(unmeasured=3, process=9, unattr=2)]))
    assert (m["labels"], m["class"]) == (["F", "PU", "W"], "C")


def test_pu_beside_a_launch_of_git_is_c_not_n():
    f = facts_of(test_a={"launches": [launch("bash", data=False), launch("git", py=False, data=False)]})
    m = klass("test_a", f, True, NOTICED)
    assert (m["labels"], m["class"]) == (["PU", "W"], "C") and "also launches another binary" in m["notNBecause"][0]


def test_f_session_beside_a_launch_of_git_is_c_not_n():
    f = facts_of(test_a={"fixtures": [fixture("schema", "session")], "launches": [launch("git", py=False)]})
    assert klass("test_a", f, True, FIXTURE_NOTICED)["class"] == "C"


def test_pu_beside_f_session_is_n_only_when_both_run_fields_are_above_zero():
    f = facts_of(test_a={"launches": [launch(data=False)], "fixtures": [fixture("schema", "session")]})
    assert klass("test_a", f, True, doc(cap=True, notice=True, runs=[run(unmeasured=3, process=9, unattr=2)]))["class"] == "N"
    assert klass("test_a", f, True, doc(cap=True, notice=True, runs=[run(unmeasured=3, process=9, unattr=0)]))["class"] == "C"
    assert klass("test_a", f, True, doc(cap=True, notice=True, runs=[run(unmeasured=0, process=9, unattr=2)]))["class"] == "C"


# G2: PU is trusted only when the component's unattributedChildren is 0
@pytest.mark.parametrize("uc,expected", [(0, "N"), (1, "C"), (3, "C"), (None, "C")])
def test_a_pu_test_is_n_only_when_unattributed_children_is_zero(uc, expected):
    m = klass("test_a", PU_F, True, NOTICED, uc=uc)
    assert m["class"] == expected
    if expected == "C":
        assert any("PU not trusted" in b for b in m["notNBecause"])


def test_unattributed_children_does_not_touch_f_session_n():
    assert klass("test_a", F_SESSION, True, FIXTURE_NOTICED, uc=5)["class"] == "N"


def test_a_pu_miss_outside_the_listing_in_a_component_with_unattributed_children_is_u():
    assert klass("test_a", PU_F, False, doc(notice=True, runs=[run(unmeasured=3, process=9)]), uc=2)["class"] == "U"


# U: the positive control
def test_a_tmp_path_only_test_missing_in_process_and_absent_from_the_listing_is_u_and_fails_m1():
    """The classifier must be able to fail: every disclosure mechanism is on and this test still has none."""
    f = facts_of(test_a={"fixtures": TMP_PATH_CLOSURE})
    ans = doc(cap=True, notice=True, runs=[run(unmeasured=3, process=9, unattr=2)])
    res = C.classify_function(function(["test_a"], answer=ans), f, 0)
    out = C.summarize([res])
    assert res["misses"][0]["class"] == "U" and out["classes"] == {"N": 0, "C": 0, "U": 1}
    assert out["M1"]["undisclosed"] == 1 and out["M1"]["pass"] is False and out["M1"]["undisclosedTests"] == [f"{PATH}::test_a"]


def test_a_w_test_with_a_builtin_fixture_stays_w_only_and_is_c():
    m = klass("test_a", facts_of(test_a={"fixtures": TMP_PATH_CLOSURE}), True, doc(cap=True))
    assert (m["labels"], m["class"]) == (["W"], "C")


# --- M1 to M5 ---------------------------------------------------------------------------------------------------------------------------

def _mixed(n_n: int, n_c: int, n_listed: int, **ceil: float) -> dict[str, Any]:
    pu = [f"test_n{i}" for i in range(n_n)]
    cs = [f"test_c{i}" for i in range(n_c)]
    f = facts_of(**{n: {"launches": [launch(data=False)]} for n in pu}, **{n: {} for n in cs})
    res = C.classify_function(function([*pu, *cs], listed=[f"test_l{i}" for i in range(n_listed)], window=[*pu, *cs], answer=NOTICED), f, 0)
    return C.summarize([res], **ceil)


def test_an_n_share_over_3_percent_fails_m3_with_c_zero():
    out = _mixed(4, 0, 96)
    assert out["classes"] == {"N": 4, "C": 0, "U": 0}
    assert (out["M3"]["cOverCeiling"], out["M3"]["totalOverCeiling"], out["M3"]["pass"]) == (False, True, False)


def test_a_c_share_over_1_percent_fails_m3_with_n_zero():
    out = _mixed(0, 2, 98)
    assert out["classes"] == {"N": 0, "C": 2, "U": 0}
    assert (out["M3"]["cOverCeiling"], out["M3"]["totalOverCeiling"], out["M3"]["pass"]) == (True, False, False)


def test_the_one_percent_ceiling_reads_c_alone_not_c_plus_n():
    out = _mixed(2, 1, 97)  # C 1 %, N 2 %, C + N 3 %: every ceiling holds, none is over
    assert (out["M3"]["cShare"], out["M3"]["cPlusNShare"]) == (0.01, 0.03)
    assert (out["M3"]["cOverCeiling"], out["M3"]["totalOverCeiling"], out["M3"]["pass"]) == (False, False, True)


def test_the_three_percent_ceiling_reads_c_plus_n():
    out = _mixed(3, 1, 96)  # C 1 %, N 3 %: C + N 4 %
    assert (out["M3"]["cOverCeiling"], out["M3"]["totalOverCeiling"]) == (False, True)


def test_m3_exactly_at_a_ceiling_is_not_over():
    out = _mixed(1, 0, 1, c_ceiling=0.5, total_ceiling=0.5)
    assert out["M3"]["cPlusNShare"] == 0.5 and out["M3"]["totalOverCeiling"] is False


def test_m3_reports_w_any_and_w_only_beside_c():
    f = facts_of(test_w={}, test_wp={"launches": [launch(data=False)]})
    res = C.classify_function(function(["test_w", "test_wp"], listed=[f"t{i}" for i in range(198)], window=["test_w", "test_wp"], answer=NOTICED), f, 0)
    m3 = C.summarize([res])["M3"]
    assert (m3["C"], m3["N"], m3["wAny"], m3["wOnly"], m3["wAnyShare"], m3["wOnlyShare"]) == (1, 1, 2, 1, 0.01, 0.005)


def test_m1_is_the_u_count_and_a_run_of_only_c_and_n_passes_it():
    out = _mixed(2, 5, 93)
    assert out["M1"]["undisclosed"] == 0 and out["M1"]["pass"] is True


def test_m2_denominator_excludes_class_n_only():
    f = facts_of(test_pu={"launches": [launch(data=False)]}, test_pm={"launches": [launch(data=True, attributed=False)]}, test_x={},
                 test_fm={"fixtures": [fixture("stored", "module")]})
    res = C.classify_function(function(["test_pu", "test_pm", "test_x", "test_fm"], listed=["test_ok"], answer=NOTICED), f, 0)
    out = C.summarize([res])
    assert out["classes"] == {"N": 1, "C": 0, "U": 3}
    assert out["truthTests"] == 5 and out["M2"]["excludedClassN"] == 1 and out["M2"]["denominator"] == 4
    assert out["M2"]["recall"] == 0.25 and out["labelSets"] == {"F": 1, "PM": 1, "PU": 1, "X": 1}


def test_the_per_suite_view_carries_the_same_ceilings_and_its_own_counts_and_the_counts_are_reported():
    f = facts_of(test_a={})
    a = C.classify_function(function(["test_a"], listed=["test_b"], window=["test_a"], answer=doc(cap=True), comp="llm-gateway"), f, 0)
    b = C.classify_function(function([], listed=["test_c"], comp="model-bench"), {}, 0)
    out = C.summarize([a, b], c_ceiling=0.01, total_ceiling=0.03, unattributed_children={"model-bench": 0, "llm-gateway": 4})
    assert sorted(out["bySuite"]) == ["llm-gateway", "model-bench"]
    assert (out["bySuite"]["llm-gateway"]["M3"]["cCeiling"], out["bySuite"]["llm-gateway"]["M3"]["totalCeiling"]) == (0.01, 0.03)
    assert out["bySuite"]["llm-gateway"]["classes"]["C"] == 1 and out["bySuite"]["model-bench"]["missing"] == 0 and out["missing"] == 1
    assert out["unattributedChildren"] == {"llm-gateway": 4, "model-bench": 0}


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


def test_truth_key_strips_parameters_before_splitting_on_dots_and_colons():
    assert C.truth_key("p.py", "TestC::test_a[1.5]") == ("p.py", "test_a")
    assert C.truth_key("p.py", "tests/p.py::TestC::test_b[a::b.c]") == ("p.py", "test_b")
    assert C.truth_key("p.py", "tests/p.py::TestC.test_m") == ("p.py", "test_m")


def test_answer_info_reads_the_cap_sentence_the_notice_and_only_merged_runs():
    d = doc(cap=True, notice=True, runs=[{"status": "stale", "unattributedFixtureTests": 9}, run(unmeasured=0, process=4, unattr=2)])
    info = C.answer_info(d)
    assert info["capSentence"] is True and info["notice"] is True
    assert info["runs"] == [{"processTests": 4, "unmeasuredProcessTests": 0, "unattributedFixtureTests": 2, "stateCoupledTests": None}]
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


# --- U0b: the unmeasured set, unattributedChildren and the Q0 re-run from the tree ------------------------------------------------------

def test_facts_unattributed_children_is_none_when_not_stated_and_the_count_when_it_is():
    assert FX.unattributed_children({"tests": {}}) is None
    assert FX.unattributed_children({"unattributedChildren": 0}) == 0 and FX.unattributed_children({"unattributedChildren": 3}) == 3


def test_facts_unmeasured_set_is_derived_unless_the_record_writes_its_own():
    tests = facts_of(test_pu={"launches": [launch(data=False)]}, test_fs={"fixtures": [fixture("schema", "session")]},
                     test_fm={"fixtures": [fixture("stored", "module")]}, test_pq={"launches": [launch()]}, test_pm={"launches": [launch(data=True, attributed=False)]})
    assert FX.unmeasured_set({"tests": tests}) == {nid("test_pu"), nid("test_fs")}
    assert FX.unmeasured_set({"tests": tests, "unmeasuredTests": [nid("test_pm")]}) == {nid("test_pm")}


def test_facts_reader_refuses_a_malformed_unmeasured_set():
    d = json.loads(json.dumps(GOOD))
    d["unmeasuredTests"] = "tests/x.py::t"
    with pytest.raises(FX.FactsError):
        FX.validate(d)
    d["unmeasuredTests"] = [nid("test_a")]
    assert FX.validate(d) is d


def test_facts_unmeasured_set_derived_includes_a_state_coupled_test():
    tests = facts_of(test_sc={"stateCoupled": True}, test_plain={})
    assert FX.derive_unmeasured(tests) == {nid("test_sc")}
    assert FX.unmeasured_set({"tests": tests}) == {nid("test_sc")}


def test_facts_reader_accepts_the_state_coupled_keys_and_an_old_record_without_them():
    d = json.loads(json.dumps(GOOD))
    assert FX.validate(d) is d and "stateCoupledTests" not in d
    d["stateCoupledTests"] = []
    assert FX.validate(d) is d
    d["stateCoupledTests"] = [nid("test_a")]
    d["tests"][nid("test_a")]["stateCoupled"] = True
    assert FX.validate(d) is d


@pytest.mark.parametrize("bad", ["tests/x.py::t", [1], None])
def test_facts_reader_refuses_a_malformed_state_coupled_list(bad):
    d = json.loads(json.dumps(GOOD))
    d["stateCoupledTests"] = bad
    with pytest.raises(FX.FactsError):
        FX.validate(d)


@pytest.mark.parametrize("bad", ["yes", 1, None])
def test_facts_reader_refuses_a_state_coupled_flag_that_is_not_a_boolean(bad):
    d = json.loads(json.dumps(GOOD))
    d["tests"][nid("test_a")]["stateCoupled"] = bad
    with pytest.raises(FX.FactsError):
        FX.validate(d)


def test_score_offline_reads_the_recorded_digest_and_each_components_unattributed_children():
    fn = {"comp": COMP, "qname": "q", "truth": {key("test_a"): [nid("test_a")], key("test_b"): [nid("test_b")]}}
    digest = {"functions": [{"comp": COMP, "qname": "q", "listed": [[PATH, "test_b", "confirmed", "runtime"]], "windowKeys": [[PATH, "test_a"]],
                             "answer": C.answer_info(NOTICED)}]}
    for uc, cls in ((0, "N"), (2, "C")):
        rec = {"commit": "c", "component": COMP, "unattributedChildren": uc, "tests": PU_F}
        out = S.score_offline([fn], digest, {COMP: rec})
        assert out["misses"][0]["class"] == cls and out["unattributedChildren"] == {COMP: uc}
    with pytest.raises(KeyError):
        S.score_offline([dict(fn, qname="other")], digest, {COMP: {"tests": {}}})


Q0 = pathlib.Path(S.SAMPLE) / "q0"


def test_q0_rerun_from_the_tree_gives_u0_n0_c87_and_fails_the_gate_as_the_plan_predicts():
    """U0b: the recorded Q0 inputs, no store, no refresh: 87 of 1,024 are C (8.5 %), W-any 87, W-only 0."""
    p = subprocess.run([sys.executable, str(AC14 / "score.py"), "--offline", str(Q0)], capture_output=True, text=True, cwd=str(HERE.parent))
    assert p.returncode == 0, p.stderr
    out = json.loads(p.stdout)
    assert out["classes"] == {"N": 0, "C": 87, "U": 0} and (out["truthTests"], out["listed"], out["missing"]) == (1024, 937, 87)
    assert out["M1"]["pass"] is True and out["M1"]["undisclosed"] == 0
    m3 = out["M3"]
    assert (m3["C"], m3["N"], m3["cShare"], m3["wAny"], m3["wOnly"]) == (87, 0, 0.084961, 87, 0)
    assert (m3["cOverCeiling"], m3["totalOverCeiling"], m3["pass"]) == (True, True, False)
    assert out["labelSets"] == {"F+W": 28, "P?+W": 59} and out["M2"]["recall"] == 0.915039
    assert {c: v["classes"]["C"] for c, v in out["bySuite"].items()} == {"falkor-chat": 0, "llm-gateway": 59, "model-bench": 28}
    assert out["unattributedChildren"] == {"falkor-chat": 0, "llm-gateway": 0, "model-bench": 0}


def test_the_q0_inputs_are_in_the_tree_and_name_no_scratch_path():
    names = sorted(f.name for f in Q0.iterdir())
    assert {"answers.json", "facts_falkor-chat.json", "facts_llm-gateway.json", "facts_model-bench.json", "frozen_commit.txt", "README.md"} <= set(names)
    assert (Q0 / "frozen_commit.txt").read_text().strip().startswith("b9b23ff2")
    # the facts records keep their recorded launch argv0 verbatim (a venv path of the Q0 run); the digest and the README must not depend on the scratch
    for f in (Q0 / "answers.json", Q0 / "README.md"):
        assert not any(s in f.read_text() for s in ("scratchpad", "claude-1000", "/mnt/wslg")), f.name


def test_score_offline_honours_the_records_own_unmeasured_set_and_an_unstated_count():
    fn = {"comp": COMP, "qname": "q", "truth": {key("test_a"): [nid("test_a")]}}
    digest = {"functions": [{"comp": COMP, "qname": "q", "listed": [], "windowKeys": [[PATH, "test_a"]], "answer": C.answer_info(NOTICED)}]}
    base = {"commit": "c", "component": COMP, "unattributedChildren": 0, "tests": PU_F}
    assert S.score_offline([fn], digest, {COMP: base})["misses"][0]["class"] == "N"
    outside = dict(base, unmeasuredTests=[nid("test_other")])  # the record says this test is not in its unmeasured set
    assert S.score_offline([fn], digest, {COMP: outside})["misses"][0]["class"] == "C"
    unstated = {k: v for k, v in base.items() if k != "unattributedChildren"}  # unknown is not zero
    out = S.score_offline([fn], digest, {COMP: unstated})
    assert out["misses"][0]["class"] == "C" and out["unattributedChildren"] == {COMP: None}


# --- the declared state-coupled class: label S (plan docs/plans/connected-code-graph-p3-tests-recall-state-coupled.md 2.4, S4) -----------------

SC = {nid("test_s")}
S_NOTICED = doc(cap=True, notice=True, runs=[run(sc=3)])


def s_one(f: dict[str, Any], answer: dict[str, Any] = S_NOTICED, window: bool = True, sc_list: Any = SC, name: str = "test_s", **kw: Any) -> dict[str, Any]:
    return one(name, f, window=window, answer=answer, sc_list=sc_list, **kw)


S_FACTS = facts_of(test_s={"stateCoupled": True})


def test_answer_info_projects_the_state_coupled_run_field_and_none_when_absent():
    info = C.answer_info(doc(notice=True, runs=[run(sc=4), run()]))
    assert [r["stateCoupledTests"] for r in info["runs"]] == [4, None]


def test_a_state_coupled_flag_adds_label_s_and_the_test_is_not_x():
    m = s_one(S_FACTS)
    assert m["labels"] == ["S", "W"]
    assert "X" not in one("test_s", S_FACTS, sc_list=SC)["labels"]


def test_a_state_coupled_test_in_the_list_with_the_notice_and_the_run_field_is_n_in_or_out_of_the_window():
    assert s_one(S_FACTS)["class"] == "N"
    assert s_one(S_FACTS, window=False)["class"] == "N"


def test_s_without_the_notice_is_c_in_the_window_and_u_outside_it():
    ans = doc(cap=True, runs=[run(sc=3)])
    assert s_one(S_FACTS, answer=ans)["class"] == "C"
    assert s_one(S_FACTS, answer=ans, window=False)["class"] == "U"


@pytest.mark.parametrize("sc", [0, None])
def test_s_with_the_run_field_zero_or_absent_in_the_answer_stays_u_outside_the_window(sc):
    ans = doc(cap=True, notice=True, runs=[run(sc=sc, unmeasured=5, unattr=5)])
    m = s_one(S_FACTS, answer=ans, window=False)
    assert m["class"] == "U"
    assert any("stateCoupledTests" in b for b in m["notNBecause"])
    assert s_one(S_FACTS, answer=ans)["class"] == "C"


def test_s_is_not_trusted_when_the_own_components_list_lacks_the_node_id_or_the_list_is_not_stated():
    # another component's run carries the count (answer-wide), but this component's facts do not list the test
    assert s_one(S_FACTS, sc_list=set(), window=False)["class"] == "U"
    assert s_one(S_FACTS, sc_list={"tests/other.py::test_s"}, window=False)["class"] == "U"
    assert s_one(S_FACTS, sc_list=None, window=False)["class"] == "U"
    assert s_one(S_FACTS, sc_list=None)["class"] == "C"


def test_s_not_in_the_unmeasured_set_is_c():
    assert s_one(S_FACTS, unmeasured=set())["class"] == "C"


def test_s_beside_pm_or_f_at_module_or_a_foreign_launch_is_c_not_n():
    full = doc(cap=True, notice=True, runs=[run(sc=3, unmeasured=2, unattr=2)])
    for extra in ({"launches": [launch(data=True, attributed=False)]},
                  {"fixtures": [fixture("m", "module")]},
                  {"fixtures": [fixture("c", "class")]},
                  {"launches": [launch(argv0="git", py=False)]}):
        f = facts_of(test_s={"stateCoupled": True, **extra})
        assert s_one(f, answer=full)["class"] == "C", extra


def test_s_beside_pu_needs_both_run_fields_and_unattributed_children_zero():
    f = facts_of(test_s={"stateCoupled": True, "launches": [launch(data=False)]})
    both = doc(cap=True, notice=True, runs=[run(sc=3, unmeasured=2)])
    assert s_one(f, answer=both)["class"] == "N"
    assert s_one(f, answer=doc(cap=True, notice=True, runs=[run(sc=3)]))["class"] == "C"
    assert s_one(f, answer=doc(cap=True, notice=True, runs=[run(unmeasured=2)]))["class"] == "C"
    assert s_one(f, answer=both, uc=1)["class"] == "C"
    assert s_one(f, answer=both, uc=None)["class"] == "C"


def test_s_beside_f_session_needs_the_fixture_run_field():
    f = facts_of(test_s={"stateCoupled": True, "fixtures": [fixture("db", "session")]})
    assert s_one(f, answer=doc(cap=True, notice=True, runs=[run(sc=3, unattr=1)]))["class"] == "N"
    assert s_one(f, answer=doc(cap=True, notice=True, runs=[run(sc=3)]))["class"] == "C"


def test_an_unflagged_test_with_the_list_naming_it_is_not_s():
    # the label comes from the record's flag; the list only qualifies it
    m = s_one(facts_of(test_s={}), window=True)
    assert "S" not in m["labels"] and m["class"] == "C"


def test_s_alone_in_a_listed_test_is_irrelevant_and_a_non_s_test_is_unchanged_by_the_new_argument():
    f = facts_of(test_a={"launches": [launch(data=False)]})
    assert one("test_a", f, answer=NOTICED, sc_list=SC)["class"] == "N"
    assert one("test_a", f, answer=NOTICED)["class"] == one("test_a", f, answer=NOTICED, sc_list=SC)["class"]


def test_n_by_s_counts_toward_c_plus_n_three_percent_and_never_toward_c_one_percent():
    names = [f"test_s{i}" for i in range(4)]
    f = facts_of(**{n: {"stateCoupled": True} for n in names})
    sc = {nid(n) for n in names}
    res = C.classify_function(function(names, listed=[f"test_l{i}" for i in range(96)], window=names, answer=S_NOTICED), f, 0, None, sc)
    out = C.summarize([res])
    assert out["classes"] == {"N": 4, "C": 0, "U": 0}
    assert (out["M3"]["cOverCeiling"], out["M3"]["totalOverCeiling"], out["M3"]["pass"]) == (False, True, False)
    assert out["M3"]["cShare"] == 0.0
    assert out["nByStateCoupledAlone"] == 4


def test_facts_reader_exposes_the_state_coupled_list_and_none_when_absent():
    assert FX.state_coupled_set({"tests": {}, "stateCoupledTests": ["a", "b"]}) == {"a", "b"}
    assert FX.state_coupled_set({"tests": {}, "stateCoupledTests": []}) == set()
    assert FX.state_coupled_set({"tests": {}}) is None
    assert FX.validate({**GOOD, "stateCoupledTests": [nid("test_a")]})
    with pytest.raises(FX.FactsError):
        FX.validate({**GOOD, "stateCoupledTests": "x"})


def test_score_offline_passes_each_components_own_state_coupled_list(tmp_path):
    f = {"commit": "c" * 40, "component": COMP, "unattributedChildren": 0, "stateCoupledTests": [nid("test_s")],
         "tests": {nid("test_s"): {"fixtures": [], "launches": [], "stateCoupled": True}}}
    fn = {"comp": COMP, "qname": "q", "truth": {key("test_s"): [nid("test_s")]}}
    ans = {"functions": [{"comp": COMP, "qname": "q", "listed": [], "windowKeys": [], "answer": C.answer_info(S_NOTICED)}]}
    assert S.score_offline([fn], ans, {COMP: f})["classes"]["N"] == 1
    g = {k: v for k, v in f.items() if k != "stateCoupledTests"}
    assert S.score_offline([fn], ans, {COMP: g})["classes"] == {"N": 0, "C": 0, "U": 1}
