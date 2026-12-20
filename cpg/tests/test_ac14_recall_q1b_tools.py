"""Offline tests of the two QA-side Q1b tools: `q1b_reports.report` (planted sample + a tmp git repo) and `q1b_population` (planted source,
plus the real corpus at the v1 commit, read with `git show`, never a checkout)."""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import textwrap

import pytest

HERE = pathlib.Path(__file__).resolve().parent
AC14 = HERE.parent / "eval" / "ac14_recall"
REPO = HERE.parent.parent
sys.path.insert(0, str(AC14))

import q1b_population as POP  # noqa: E402
import q1b_reports as Q  # noqa: E402

V1_COMMIT = "8d1767cc3e02d9c60aae8d3909cfc91d398f81b9"
FN = "llm-gateway/src/llmgateway/a.py::f"
TESTFILE = "llm-gateway/tests/test_p.py"

TEST_SOURCE = textwrap.dedent('''\
    import inspect

    class TestX:
        def test_listed(self):
            return inspect.getsource(mod)

    def test_missing():
        return inspect.getsource(mod)

    def test_sw():
        return inspect.getsource(mod)

    def test_ran():
        return inspect.getsource(mod)

    def test_plain():
        assert 1
    ''')


def _git(cwd, *a):
    return subprocess.run(["git", *a], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()


@pytest.fixture()
def planted(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    (repo / "llm-gateway" / "tests").mkdir(parents=True)
    (repo / TESTFILE).write_text(TEST_SOURCE)
    _git(repo, "init", "-q")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "add", ".")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "x")
    ref = _git(repo, "rev-parse", "HEAD")
    monkeypatch.setattr(Q, "REPO", str(repo))
    sample = tmp_path / "sample"
    sample.mkdir()
    truth = ["tests/test_p.py::TestX::test_listed", "tests/test_p.py::test_missing", "tests/test_p.py::test_sw",
             "tests/test_p.py::test_ran", "tests/test_p.py::test_plain[a]", "tests/test_p.py::test_plain[b]"]
    (sample / "inj_results.json").write_text(json.dumps([{"comp": "llm-gateway", "qname": FN, "status": "truth", "truth": truth}]))
    for c in ("llm-gateway", "model-bench", "falkor-chat"):
        for n in (1, 2):
            (sample / f"base_{c}_{n}.json").write_text(json.dumps({"failed": []}))

    def miss(name, cls, labels):
        return {"class": cls, "comp": "llm-gateway", "qname": FN, "test": f"{TESTFILE}::{name}", "labels": labels}
    score = {"misses": [miss("test_missing", "N", ["S"]), miss("test_sw", "N", ["S", "W"]), miss("test_ran", "N", ["S"]),
                        miss("test_plain", "C", ["W"])]}
    return str(sample), score, ref


def test_report_counts_listed_missing_and_s_plus_w_pairs(planted):
    sample, score, ref = planted
    r = Q.report(sample, score, ref, None)
    assert r["truthPairs"] == 5  # the two parametrised test_plain ids are one (file, function) pair
    assert r["pPairs"] == 4 and r["pPairsDistinctTests"] == 4
    assert (r["pPairsListed"], r["pPairsMissing"]) == (1, 3)
    by_test = {p["test"].split("::", 1)[1]: p for p in r["pPairsPerSample"]}
    assert set(by_test) == {"TestX.test_listed", "test_missing", "test_sw", "test_ran"}
    assert by_test["TestX.test_listed"]["status"] == "listed" and by_test["TestX.test_listed"]["class"] is None
    assert by_test["test_missing"]["status"] == "missing" and by_test["test_missing"]["clause"] == "SR"
    assert {p["test"].split("::", 1)[1] for p in r["nByStateCoupledAlone"]} == {"test_missing", "test_sw", "test_ran"}
    assert r["pPairShare"] == round(4 / 5, 6)
    assert r["pTestsPerComponent"] == {"llm-gateway": 4, "model-bench": 0, "falkor-chat": 0}
    assert r["ranToInjectedCount"] == 0 and all("ranEdges" not in p for p in r["nByStateCoupledAlone"])


def test_a_ran_edge_to_the_injected_function_is_counted_as_a_defect(planted, monkeypatch):
    sample, score, ref = planted
    asked = []

    def fake(cli, qnames):
        asked.append(qnames)
        return {q: ([FN] if q.endswith("::test_ran") else []) for q in qnames}
    monkeypatch.setattr(Q, "ran_edges", fake)
    r = Q.report(sample, score, ref, ["ccg"])
    assert r["ranToInjectedCount"] == 1
    flagged = {p["test"].split("::", 1)[1]: (p["ranEdges"], p["ranToInjected"]) for p in r["nByStateCoupledAlone"]}
    assert flagged == {"test_missing": (0, False), "test_sw": (0, False), "test_ran": (1, True)}
    assert asked == [sorted(f"{TESTFILE}::{n}" for n in ("test_missing", "test_ran", "test_sw"))]


def test_a_class_scored_c_is_not_listed_among_the_n_by_s_pairs(planted):
    sample, score, ref = planted
    score["misses"][0]["class"] = "C"
    r = Q.report(sample, score, ref, None)
    assert {p["test"].split("::", 1)[1] for p in r["nByStateCoupledAlone"]} == {"test_sw", "test_ran"}


def test_the_scan_lists_the_p_tests_with_their_clause(planted):
    _, _, ref = planted
    scan = Q.scan_tree(ref)
    assert scan["llm-gateway"]["count"] == 4 and scan["llm-gateway"]["unparsable"] == 0
    assert scan["llm-gateway"]["tests"][f"{TESTFILE}::TestX.test_listed"] == "SR"
    assert scan["model-bench"] == {"tests": {}, "unparsable": 0, "count": 0}


def test_main_scan_prints_the_p_list(planted, capsys):
    _, _, ref = planted
    assert Q.main(["--scan", "--ref", ref]) == 0
    assert json.loads(capsys.readouterr().out)["llm-gateway"]["count"] == 4


def test_repo_is_derived_from_the_file_location():
    assert pathlib.Path(Q.REPO).resolve() == REPO
    assert pathlib.Path(POP.REPO).resolve() == REPO


# ---- q1b_population ---------------------------------------------------------------------------------------------------------------------

POP_SOURCE = textwrap.dedent('''\
    import contextlib

    def top():
        def inner():
            pass

    class K:
        @property
        def prop(self): return 1

        @prop.setter
        def prop(self, v): pass

        @functools.cached_property
        def cp(self): return 1

        @abc.abstractmethod
        def meth(self): pass

        async def amethod(self):
            if True:
                def in_if(): pass

    with contextlib.suppress(Exception):
        def in_with(): pass

    if True:
        class InIf:
            def m(self): pass
    ''')


def test_population_skips_accessors_and_recurses_into_with_if_and_nested_defs(tmp_path):
    repo = tmp_path / "r"
    root = repo / POP.ROOTS["llm-gateway"]
    root.mkdir(parents=True)
    (root / "m.py").write_text(POP_SOURCE)
    (root / "notpython.txt").write_text("def nope(): pass")
    _git(repo, "init", "-q")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "add", ".")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "x")
    pop = POP.population("HEAD", str(repo))
    f = POP.ROOTS["llm-gateway"] + "/m.py"
    assert [r["qname"] for r in pop["llm-gateway"]] == [f"{f}::{q}" for q in (
        "top", "top.inner", "K.meth", "K.amethod", "K.amethod.in_if", "in_with", "InIf.m")]
    assert pop["model-bench"] == [] and pop["falkor-chat"] == []
    first = pop["llm-gateway"][0]
    assert (first["path"], first["l0"], first["l1"]) == (f, 3, 5) and first["id"] == "src:" + first["qname"]


def _has(commit):
    return subprocess.run(["git", "cat-file", "-e", f"{commit}^{{commit}}"], cwd=REPO, capture_output=True).returncode == 0


def test_main_writes_the_population_json(tmp_path):
    if not _has(V1_COMMIT):
        pytest.skip("the v1 commit is not in this clone")
    out = tmp_path / "pop.json"
    assert POP.main([V1_COMMIT, str(out)]) == 0
    assert set(json.loads(out.read_text())) == {"llm-gateway", "model-bench", "falkor-chat"}


def test_the_v1_commit_population_is_273_514_697_and_reproduces_the_stored_v1_draw():
    if not _has(V1_COMMIT):
        pytest.skip("the v1 commit 8d1767cc is not in this clone (a shallow clone); the sizes were read from it in Q1b")
    import draw as D
    pop = POP.population(V1_COMMIT)
    assert {c: len(v) for c, v in pop.items()} == {"llm-gateway": 273, "model-bench": 514, "falkor-chat": 697}
    stored = json.loads((HERE / "data" / "ac14_recall" / "draw.json").read_text())
    seed = f"ccg-p3-tests-v1|{V1_COMMIT}"
    for comp, rows in stored.items():
        assert [c["qname"] for c in D.rank(pop[comp], seed)[:len(rows)]] == [c["qname"] for c in rows]
