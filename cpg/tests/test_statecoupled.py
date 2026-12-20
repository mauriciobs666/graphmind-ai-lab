"""C-1001 P3 D-9 S1: the pure state-coupled predicate P (`docs/plans/connected-code-graph-p3-tests-recall-state-coupled.md`
2.1, test list 5.1). Planted sources are strings; the real scan reads the three measured components' test files and must
equal the committed Appendix (`fixtures/statecoupled/appendix.txt`, SHA-256 pinned below)."""
from __future__ import annotations

import hashlib
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
CPG = HERE.parent
ROOT = CPG.parent
sys.path.insert(0, str(CPG / "importers" / "coveragepy"))

import ccg_statecoupled as S  # noqa: E402

APPENDIX = HERE / "fixtures" / "statecoupled" / "appendix.txt"
APPENDIX_SHA256 = "b63891cf7bda811041751ad034a45842df03f714b23d90bacecb47c86c3cdb0e"
COMPONENT_TEST_DIRS = ("falkor-chat/server/tests", "llm-gateway/tests", "model-bench/tests")


def P(src: str) -> set:
    return S.state_coupled(src)


def names(src: str) -> set[str]:
    return {n for _c, n in P(src)}


# ---- SM -------------------------------------------------------------------------------------------------------------

STOREFRONT = '''
OBSERVED = set()

class Rec:
    def request(self, x):
        OBSERVED.add(x)

def test_reads():
    assert len(OBSERVED) > 0
'''


def test_a_module_with_no_tests_is_empty():
    assert P("X = 1\ndef helper():\n    return X\n") == set()


def test_the_storefront_shape_reader_is_in():
    assert P(STOREFRONT) == {(None, "test_reads")}


def test_a_test_that_only_writes_is_not_in():
    src = "OBS = set()\ndef test_w():\n    OBS.add(1)\ndef other():\n    OBS.add(2)\n"
    assert P(src) == set()


def test_a_collection_nothing_mutates_is_not_in():
    assert P("T = [1, 2]\ndef test_r():\n    assert 1 in T\n") == set()


def test_a_collection_mutated_only_by_the_reading_test_is_not_in():
    src = "OBS = set()\ndef test_r():\n    OBS.add(1)\n    assert 1 in OBS\n"
    assert P(src) == set()


def test_mutation_by_subscript_store_del_and_global_rebinding_each_make_the_reader_sm():
    for writer in ("D['k'] = 1", "del D['k']", "D['k'] += 1"):
        src = f"D = {{}}\ndef w():\n    {writer}\ndef test_r():\n    assert D\n"
        assert names(src) == {"test_r"}, writer
    src = "D = {}\ndef w():\n    global D\n    D = {1: 2}\ndef test_r():\n    assert D\n"
    assert names(src) == {"test_r"}


def test_a_test_that_only_stores_by_subscript_or_augments_is_not_a_reader():
    for stmt in ("D['k'] = 1", "del D['k']", "D['k'] += 1"):
        src = f"D = {{}}\ndef w():\n    D['z'] = 0\ndef test_w():\n    {stmt}\n"
        assert P(src) == set(), stmt


def test_a_local_rebinding_without_global_is_not_a_mutation():
    src = "D = {}\ndef w():\n    D = {}\n    D['k'] = 1\ndef test_r():\n    assert D\n"
    assert P(src) == set()


def _chain(depth: int) -> str:
    # test -> h1 -> ... -> h<depth>, the last helper reads
    lines = ["OBS = set()", "def w():\n    OBS.add(1)"]
    for i in range(1, depth + 1):
        body = "return len(OBS)" if i == depth else f"return h{i + 1}()"
        lines.append(f"def h{i}():\n    {body}")
    lines.append("def test_r():\n    assert h1()")
    return "\n".join(lines) + "\n"


def test_sm_read_through_helpers_reaches_depth_three_and_not_four():
    assert names(_chain(1)) == {"test_r"}
    assert names(_chain(3)) == {"test_r"}
    assert names(_chain(4)) == set()


def test_a_parameter_or_local_with_the_module_name_is_not_a_read():
    src = "OBS = set()\ndef w():\n    OBS.add(1)\ndef test_param():\n    f(1)\ndef f(OBS):\n    return len(OBS)\n"
    assert P(src) == set()
    src = "OBS = set()\ndef w():\n    OBS.add(1)\ndef test_local():\n    OBS = [1]\n    assert len(OBS)\n"
    assert P(src) == set()


def test_a_fixture_is_not_a_test():
    src = ("import pytest\nOBS = set()\ndef w():\n    OBS.add(1)\n"
           "@pytest.fixture\ndef test_fx():\n    return len(OBS)\n"
           "@pytest.fixture(scope='session')\ndef test_fx2():\n    return len(OBS)\n")
    assert P(src) == set()


def test_methods_of_test_classes_are_tests_and_of_other_classes_are_not():
    src = ("OBS = set()\ndef w():\n    OBS.add(1)\n"
           "class TestA:\n    def test_m(self):\n        assert OBS\n    def helper(self):\n        assert OBS\n"
           "class Plain:\n    def test_m(self):\n        assert OBS\n")
    assert P(src) == {("TestA", "test_m")}


def test_two_test_classes_with_the_same_method_name_do_not_collide():
    src = ("OBS = set()\ndef w():\n    OBS.add(1)\n"
           "class TestA:\n    def test_m(self):\n        assert OBS\n"
           "class TestB:\n    def test_m(self):\n        assert 1\n")
    assert P(src) == {("TestA", "test_m")}


def test_a_collection_bound_by_a_constructor_call_or_comprehension_counts():
    for rhs in ("defaultdict(list)", "Counter()", "[x for x in range(3)]", "{i: i for i in range(2)}", "deque()"):
        src = f"OBS = {rhs}\ndef w():\n    OBS.clear()\ndef test_r():\n    assert OBS is not None\n"
        assert names(src) == {"test_r"}, rhs


def test_a_scalar_module_binding_is_not_state():
    src = "N = 0\ndef w():\n    global N\n    N = 1\ndef test_r():\n    assert N == 0\n"
    assert P(src) == set()


# ---- SR -------------------------------------------------------------------------------------------------------------

def test_sr_getsource_and_file_reads_are_in():
    for body in ("inspect.getsource(mod)", "Path(mod.__file__).read_text()", "open(mod.__file__).read()",
                 "inspect.getsourcelines(mod)"):
        src = f"def test_s():\n    t = {body}\n"
        assert names(src) == {"test_s"}, body


def test_sr_module_level_binding_read_by_a_test_is_in():
    src = "CLIENT = Path(mod.__file__)\ndef test_s():\n    return CLIENT.read_bytes()\n"
    assert names(src) == {"test_s"}


def test_sr_module_level_text_binding_loaded_without_a_read_call_is_in():
    src = "TEXT = Path(mod.__file__).read_text()\ndef test_s():\n    assert 'x' in TEXT\n"
    assert names(src) == {"test_s"}


def test_sr_binding_chain_is_followed():
    src = "A = mod.__file__\nB = Path(A)\ndef test_s():\n    return B.read_text()\n"
    assert names(src) == {"test_s"}


def test_a_bare_file_read_is_not_sr():
    assert P("def test_s():\n    return Path(__file__).read_text()\n") == set()


def test_the_bare_here_binding_read_by_a_test_is_not_sr():
    src = "HERE = Path(__file__)\ndef test_s():\n    return (HERE / 'g.json').read_text()\n"
    assert P(src) == set()
    src = "HERE = Path(__file__)\nB = HERE.parent\ndef test_s():\n    return B.joinpath('g').read_text()\n"
    assert P(src) == set()


def test_tmp_path_read_ast_parse_of_a_string_and_a_file_use_without_read_are_not_sr():
    assert P("def test_s(tmp_path):\n    return (tmp_path / 'a').read_text()\n") == set()
    assert P("import ast\ndef test_s():\n    ast.parse('x = 1')\n") == set()
    assert P("def test_s():\n    return mod.__file__\n") == set()
    assert P("CLIENT = Path(mod.__file__)\ndef test_s():\n    return 1\n") == set()


def test_sr_through_helpers_reaches_depth_three_and_not_four():
    def src(depth: int) -> str:
        lines = []
        for i in range(1, depth + 1):
            body = "return Path(mod.__file__).read_text()" if i == depth else f"return h{i + 1}()"
            lines.append(f"def h{i}():\n    {body}")
        lines.append("def test_s():\n    return h1()")
        return "\n".join(lines) + "\n"
    assert names(src(1)) == {"test_s"}
    assert names(src(3)) == {"test_s"}
    assert names(src(4)) == set()


def test_the_declared_co_occurrence_of_a_tmp_path_read_and_a_file_use_is_in():
    src = "def test_s(tmp_path):\n    p = mod.__file__\n    return (tmp_path / 'a').read_text()\n"
    assert names(src) == {"test_s"}


# ---- robustness -----------------------------------------------------------------------------------------------------

def test_an_unparsable_source_yields_empty_and_is_counted_not_raised():
    scan = S.scan_source("def test_x(:\n")
    assert scan.tests == frozenset() and scan.unparsable == 1
    assert S.state_coupled("def test_x(:\n") == set()
    assert S.scan_source("def test_x():\n    pass\n").unparsable == 0


def test_the_scan_names_the_clause_of_each_test():
    src = STOREFRONT + "def test_src():\n    return Path(mod.__file__).read_text()\n"
    scan = S.scan_source(src)
    assert scan.clauses == {(None, "test_reads"): "SM", (None, "test_src"): "SR"}


def test_the_result_is_deterministic_and_sorted():
    src = STOREFRONT + "def test_a():\n    return Path(mod.__file__).read_text()\n"
    assert sorted(S.scan_source(src).tests, key=lambda k: (k[0] or "", k[1])) == [(None, "test_a"), (None, "test_reads")]
    assert S.state_coupled(src) == S.state_coupled(src)


# ---- the real scan --------------------------------------------------------------------------------------------------

def _scan_components() -> list[str]:
    out = []
    for d in COMPONENT_TEST_DIRS:
        for path in sorted((ROOT / d).rglob("*.py")):
            if not (path.name.startswith("test_") or path.name.endswith("_test.py")):
                continue
            for cls, name in S.state_coupled(path.read_text(encoding="utf-8")):
                rel = path.relative_to(ROOT).as_posix()
                out.append(f"{rel}::{cls}::{name}" if cls else f"{rel}::{name}")
    return sorted(out)


def test_the_committed_appendix_has_the_pinned_hash():
    data = APPENDIX.read_bytes()
    assert hashlib.sha256(data).hexdigest() == APPENDIX_SHA256
    lines = data.decode().splitlines()
    assert lines == sorted(lines) and len(lines) == 20 and data.endswith(b"\n")


def test_the_scan_of_the_three_components_equals_the_appendix_exactly():
    expected = APPENDIX.read_text().splitlines()
    got = _scan_components()
    assert got == expected, (sorted(set(got) - set(expected)), sorted(set(expected) - set(got)))
    assert hashlib.sha256(("\n".join(got) + "\n").encode()).hexdigest() == APPENDIX_SHA256


def test_the_per_component_counts_are_11_4_5():
    got = _scan_components()
    by = {d: sum(1 for g in got if g.startswith(d.split("/")[0] + "/")) for d in COMPONENT_TEST_DIRS}
    assert by == {"falkor-chat/server/tests": 11, "llm-gateway/tests": 4, "model-bench/tests": 5}


def test_the_storefront_file_yields_its_two_sm_and_six_sr_tests():
    scan = S.scan_source((ROOT / "falkor-chat/server/tests/test_storefront_api.py").read_text())
    by = {}
    for (_c, n), clause in scan.clauses.items():
        by.setdefault(clause, set()).add(n)
    assert by["SM"] == {"test_every_row_of_the_table_was_produced_by_execution",
                        "test_no_response_this_file_observed_is_missing_from_the_table"}
    assert len(by["SR"]) == 6 and len(scan.tests) == 8
