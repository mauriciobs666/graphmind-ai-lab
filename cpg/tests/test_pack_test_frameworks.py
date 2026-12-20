"""C-1001 P3 C1: the `test-frameworks` pack (`cpg/packs/test-frameworks/`): which symbols are tests and of what kind, and the HTTP
consumer lifting for a Starlette/FastAPI `TestClient` (which `python-http-client` does not cover).

Docs: `docs/plans/connected-code-graph-p3.md` §3.3 (test map) and the C1 row of §4.3. Records are word-id fixtures
(`packrt_helpers`), the way the other pack tests plant them; the assembly half is `test_assemble_tests.py`.
"""
from __future__ import annotations

import pytest

from packrt_helpers import PACKS, call, dec, file_, imp, pack, sym, vs
from ccg.packrt import run_packs
from ccg.rulepack import pack_errors

PID = "test-frameworks"
VERBS = ("get", "post", "put", "patch", "delete")
TC = "fastapi/testclient.py:<module>.TestClient"


def kinds(records) -> dict[str, str]:
    """anchor symbol id -> the test kind the pack gives it."""
    return {t["anchorId"]: t["kind"] for t in run_packs([records], [pack(PID)]).tests}


def py_file(path, *imports, fid="f1"):
    return [file_(fid, path)] + [imp(fid, m) for m in imports]


def consumers(records):
    return [(c["key"], c["anchorId"], c["status"]) for c in run_packs([records], [pack(PID)]).consumers]


# ---------------------------------------------------------------------------------------------------------------------
# the pack as a file
# ---------------------------------------------------------------------------------------------------------------------

def test_the_pack_is_valid_and_is_a_test_framework_pack():
    p = pack(PID)
    assert pack_errors(p, dirname=PID) == []
    assert p["kind"] == "test-framework"


# ---------------------------------------------------------------------------------------------------------------------
# pytest: which symbols are tests
# ---------------------------------------------------------------------------------------------------------------------

def test_a_pytest_function_in_a_test_file_is_a_unit_test():
    recs = py_file("tests/test_api.py") + [sym("t", "test_health", path="tests/test_api.py")]
    assert kinds(recs) == {"t": "unit"}


def test_both_pytest_file_name_patterns_and_a_root_level_file_collect():
    for path in ("test_x.py", "pkg/test_x.py", "x_test.py", "pkg/tests/x_test.py"):
        recs = py_file(path) + [sym("t", "test_a", path=path)]
        assert kinds(recs) == {"t": "unit"}, path


def test_a_test_named_function_outside_a_test_file_is_not_a_test():
    recs = py_file("api/app.py") + [sym("t", "test_connection", path="api/app.py")]
    assert kinds(recs) == {}


def test_a_helper_in_a_test_file_is_not_a_test():
    recs = py_file("tests/test_api.py") + [sym("h", "make_client", path="tests/test_api.py")]
    assert kinds(recs) == {}


def test_a_test_method_of_a_class_is_a_unit_test_and_its_class_is_not():
    recs = py_file("tests/test_api.py") + [sym("c", "TestApi", path="tests/test_api.py", kind="type"),
                                          sym("m", "test_ok", path="tests/test_api.py", kind="method", parent="c")]
    assert kinds(recs) == {"m": "unit"}


def test_a_file_like_test_py_names_no_test_file():
    recs = py_file("tests/helpers.py") + [sym("t", "test_x", path="tests/helpers.py")]
    assert kinds(recs) == {}


def test_a_method_whose_parent_is_no_type_is_not_a_test():
    recs = py_file("tests/test_api.py") + [sym("f", "outer", path="tests/test_api.py"),
                                          sym("m", "test_ok", path="tests/test_api.py", kind="method", parent="f")]
    assert kinds(recs) == {}
    assert kinds(py_file("tests/test_api.py") + [sym("m", "test_ok", path="tests/test_api.py", kind="method")]) == {}


def symbol_pack(clause):
    return {"packFormat": 1, "id": "p", "version": "0.1.0", "kind": "test-framework", "vocabVersion": "1.0",
            "rules": [{"id": "r", "match": {"symbol": clause}, "emit": [{"test": {"kind": "unit"}}]}]}


def test_the_symbol_clause_holds_only_when_every_field_it_names_holds():
    recs = (py_file("a.py") + [sym("c", "Box", path="a.py", kind="type"), sym("m", "run", path="a.py", kind="method", parent="c"),
                              sym("f", "run", path="a.py", qname="a.py::elsewhere.run")])
    def hit(clause):
        return sorted(t["anchorId"] for t in run_packs([recs], [symbol_pack(clause)]).tests)
    assert hit({"name": "run"}) == ["f", "m"]
    assert hit({"name": "run", "kind": "method"}) == ["m"]
    assert hit({"name": "run", "kind": ["method", "type"]}) == ["m"]
    assert hit({"name": "run", "parentKind": "type"}) == ["m"]
    assert hit({"name": "run", "qname": "a.py::elsewhere.run"}) == ["f"]
    assert hit({"kind": "type"}) == ["c"]
    assert hit({"name": "run", "qname": "a.py::nowhere"}) == []


# ---------------------------------------------------------------------------------------------------------------------
# pytest: the kind
# ---------------------------------------------------------------------------------------------------------------------

def test_a_test_under_an_e2e_directory_is_e2e():
    recs = py_file("tests/e2e/test_flow.py") + [sym("t", "test_flow", path="tests/e2e/test_flow.py")]
    assert kinds(recs) == {"t": "e2e"}


def test_the_integration_marker_makes_an_integration_test():
    for name in ("pytest.mark.integration", "mark.integration"):
        recs = py_file("tests/test_db.py") + [sym("t", "test_db", path="tests/test_db.py"), dec("d", "t", name)]
        assert kinds(recs) == {"t": "integration"}, name


def test_the_e2e_marker_makes_an_e2e_test():
    recs = py_file("tests/test_db.py") + [sym("t", "test_db", path="tests/test_db.py"), dec("d", "t", "pytest.mark.e2e")]
    assert kinds(recs) == {"t": "e2e"}


def test_the_strongest_evidence_wins_whatever_the_rule_order():
    recs = py_file("tests/e2e/test_db.py") + [sym("t", "test_db", path="tests/e2e/test_db.py"), dec("d", "t", "pytest.mark.integration")]
    assert kinds(recs) == {"t": "e2e"}


def test_an_unrelated_marker_leaves_a_unit_test_a_unit_test():
    recs = py_file("tests/test_db.py") + [sym("t", "test_db", path="tests/test_db.py"), dec("d", "t", "pytest.mark.slow"),
                                         dec("d2", "t", "pytest.mark.parametrize", ("a0", "x"))]
    assert kinds(recs) == {"t": "unit"}


def test_a_marker_on_a_non_test_function_makes_no_test():
    recs = py_file("tests/test_db.py") + [sym("t", "helper", path="tests/test_db.py"), dec("d", "t", "pytest.mark.integration")]
    assert kinds(recs) == {}


# ---------------------------------------------------------------------------------------------------------------------
# shell tests, by path
# ---------------------------------------------------------------------------------------------------------------------

def shell_script(path, sid="s"):
    return [file_("fs", path, lang="shell"), sym(sid, path.rsplit("/", 1)[-1], fid="fs", path=path, kind="script")]


def test_a_shell_script_named_test_star_is_a_test():
    assert kinds(shell_script("scripts/test_ping.sh")) == {"s": "unit"}
    assert kinds(shell_script("test-all.sh")) == {"s": "unit"}


def test_a_shell_script_not_named_test_is_not_a_test():
    assert kinds(shell_script("scripts/run.sh")) == {}
    assert kinds(shell_script("scripts/latest.sh")) == {}


def test_a_shell_test_under_an_e2e_directory_is_e2e():
    assert kinds(shell_script("e2e/test_all.sh")) == {"s": "e2e"}


def test_a_function_inside_a_shell_test_is_not_itself_a_test():
    recs = shell_script("scripts/test_ping.sh") + [sym("fn", "check", fid="fs", path="scripts/test_ping.sh", parent="s")]
    assert kinds(recs) == {"s": "unit"}


# ---------------------------------------------------------------------------------------------------------------------
# the TestClient consumer lifting
# ---------------------------------------------------------------------------------------------------------------------

def client_file(*imports):
    return py_file("tests/test_api.py", *imports) + [sym("t", "test_items", path="tests/test_api.py")]


def test_a_typed_test_client_verb_with_a_path_is_a_consumer_of_each_verb():
    for verb in VERBS:
        recs = client_file("fastapi.testclient") + [call("c1", "t", verb, resolution="external", external=f"{TC}.{verb}"), vs("c1", "a0", "/items")]
        assert consumers(recs) == [(f"{verb.upper()} /items", "t", "confirmed")], verb


def test_a_verb_on_the_test_client_returned_by_a_constructor_is_a_consumer():
    recs = client_file("fastapi.testclient") + [
        call("c1", "t", "post", resolution="external", external=f"{TC}.__init__.<returnValue>.post"), vs("c1", "a0", "/jobs")]
    assert consumers(recs) == [("POST /jobs", "t", "confirmed")]


def test_a_starlette_test_client_is_typed_the_same_way():
    recs = client_file("starlette.testclient") + [
        call("c1", "t", "get", resolution="external", external="starlette/testclient.py:<module>.TestClient.get"), vs("c1", "a0", "/items")]
    assert consumers(recs) == [("GET /items", "t", "confirmed")]


def test_an_untyped_verb_with_a_path_in_a_file_importing_the_test_client_is_a_consumer():
    """A client taken from a fixture (`def test_x(client)`) has no type: the file's import of the test client is the gate."""
    for module in ("fastapi.testclient", "starlette.testclient"):
        for verb in VERBS:
            recs = client_file(module) + [call("c1", "t", verb, resolution="unresolved"), vs("c1", "a0", "/items")]
            assert consumers(recs) == [(f"{verb.upper()} /items", "t", "confirmed")], (module, verb)


def test_an_untyped_verb_in_a_file_that_imports_no_test_client_is_not_a_consumer():
    recs = client_file("os") + [call("c1", "t", "get", resolution="unresolved"), vs("c1", "a0", "/items")]
    assert consumers(recs) == []


def test_an_untyped_verb_whose_argument_is_no_path_is_not_a_consumer():
    for arg in ("timeout", "items", "key"):
        recs = client_file("fastapi.testclient") + [call("c1", "t", "get", resolution="unresolved"), vs("c1", "a0", arg)]
        assert consumers(recs) == [], arg


def test_a_resolved_get_in_a_file_importing_the_test_client_is_not_a_seed():
    recs = client_file("fastapi.testclient") + [sym("m", "get", path="tests/test_api.py", start=40),
                                               call("c1", "t", "get", resolution="resolved", targets=("m",)), vs("c1", "a0", "/items")]
    assert consumers(recs) == []


def test_a_typed_non_test_client_verb_is_not_a_consumer():
    recs = client_file("fastapi.testclient") + [call("c1", "t", "get", resolution="external", external="__builtin.dict.get"), vs("c1", "a0", "/items")]
    assert consumers(recs) == []


def test_a_planted_handler_is_reached_from_a_test_that_builds_its_client_and_from_one_that_takes_it_from_a_fixture():
    """One file: `test_builds` makes the client itself (typed verb); `test_fixture` takes `client` from a fixture (untyped verb). Both are
    consumers of the handler's key, anchored at their own test symbol, and both are tests."""
    recs = (py_file("tests/test_items.py", "fastapi.testclient")
            + [sym("fx", "client", path="tests/test_items.py"), dec("df", "fx", "pytest.fixture"),
               sym("t1", "test_builds", path="tests/test_items.py", start=10), sym("t2", "test_fixture", path="tests/test_items.py", start=20),
               call("c1", "t1", "get", resolution="external", external=f"{TC}.get"), vs("c1", "a0", "/items/7"),
               call("c2", "t2", "get", resolution="unresolved"), vs("c2", "a0", "/items/7")])
    facts = run_packs([recs], [pack(PID)])
    assert sorted((c["key"], c["anchorId"]) for c in facts.consumers) == [("GET /items/7", "t1"), ("GET /items/7", "t2")]
    assert {t["anchorId"] for t in facts.tests} == {"t1", "t2"}


def test_the_pack_is_run_by_default():
    from ccg.refresh import DEFAULT_PACKS
    assert PID in DEFAULT_PACKS and (PACKS / PID / "pack.yaml").is_file()


# ---------------------------------------------------------------------------------------------------------------------
# P3 C2b: TypeScript/JavaScript tests (vitest, jest, playwright, cypress): every function-like symbol of a test file
# ---------------------------------------------------------------------------------------------------------------------

def ts_kinds(path, *symbols):
    """The test kinds over a javascript file and one symbol per `(id, name, kind)`; a vitest callback is an anonymous `lambda`, here the
    argument of a `test(...)` call in the module (the call sits on the line before it)."""
    recs = [file_("f1", path, lang="javascript"), sym("scope", "<module>", path=path, kind="module", start=1)]
    recs += [sym(i, n, path=path, kind=k, start=2 + j, parent="scope" if k == "lambda" else None) for j, (i, n, k) in enumerate(symbols)]
    recs += [call(f"c-{i}", "scope", "test", line=1 + j) for j, (i, n, k) in enumerate(symbols) if k == "lambda"]
    return kinds(recs)


@pytest.mark.parametrize("path", ["src/price.test.ts", "src/b.spec.tsx", "src/__tests__/c.ts", "src/__tests__/deep/d.js", "test/f.ts",
                                  "tests/unit/g.ts", "src/i.test.js", "src/a.test.mts", "src/a.spec.cjs", "app/e.test.jsx"])
def test_every_function_of_a_ts_test_file_is_a_unit_test_and_the_module_and_types_are_not(path):
    got = ts_kinds(path, ("m", "<module>", "module"), ("l", "<anon>", "lambda"), ("t", "Box", "type"), ("k", "run", "method"))
    assert got == {"l": "unit", "k": "unit"}


@pytest.mark.parametrize("path", ["src/price.test.ts", "src/b.spec.tsx", "src/__tests__/c.ts", "test/f.ts", "e2e/flow.ts"])
def test_a_named_function_of_a_ts_test_file_is_a_helper_not_a_test(path):
    """O-2 (``docs/test-reports/connected-code-graph-p3-c2-report.md`` section 4): ``function renderChatView(...)`` in a test file is a named declaration called from the
    tests, not a collected one; a vitest/jest/mocha body is an anonymous callback (a ``lambda``, whatever its syntax)."""
    assert ts_kinds(path, ("l", "<anon>", "lambda"), ("f", "renderChatView", "function")) == {"l": "e2e" if path.startswith("e2e") else "unit"}


@pytest.mark.parametrize("path", ["src/price.ts", "src/view.tsx", "src/e2ex/j.ts", "src/test.ts", "tests.ts", "src/testing/a.ts",
                                  "tests/types.d.ts", "src/a.test.d.ts", "tests/data.json", "src/a.test.ts.map"])
def test_a_function_outside_a_ts_test_file_is_not_a_test(path):
    assert ts_kinds(path, ("f", "total", "function"), ("l", "<anon>", "lambda")) == {}


@pytest.mark.parametrize("path", ["e2e/flow.ts", "src/e2e/deep/flow.spec.ts", "e2e-beta/x.ts", "cypress/h.cy.ts", "tests/e2e/flow.spec.js"])
def test_a_ts_test_under_an_e2e_or_cypress_directory_is_e2e(path):
    assert ts_kinds(path, ("l", "<anon>", "lambda"), ("k", "step", "method")) == {"l": "e2e", "k": "e2e"}


# ---------------------------------------------------------------------------------------------------------------------
# P3 D-?: only the callback of a test declaration is a test; a callback nested in a test body, or the describe callback, is not
# ---------------------------------------------------------------------------------------------------------------------

SPEC = "salesperson/tests/e2e/mobile-shell.spec.ts"


def playwright_file(path=SPEC, describe="describe", direct="test"):
    """module `m`: `test.describe(..., D)` { `test(..., T)` { page.evaluate(E); test.step(..., S); expect.poll(P) } }, then a direct
    `test(..., U)` and a named helper `hasHorizontalOverflow` { page.evaluate(H) }. Ids are the callbacks'."""
    return [file_("f1", path, lang="javascript"),
            sym("m", "<module>", path=path, kind="module", start=1),
            call("c-d", "m", describe, line=2), sym("D", "<anon>", path=path, kind="lambda", parent="m", start=2, qname=f"{path}::<anon>#1"),
            call("c-t", "D", direct, line=3), sym("T", "<anon>", path=path, kind="lambda", parent="D", start=3, qname=f"{path}::<anon>#1.<anon>#1"),
            call("c-e", "T", "evaluate", line=4), sym("E", "<anon>", path=path, kind="lambda", parent="T", start=4, qname=f"{path}::<anon>#1.<anon>#1.<anon>#1"),
            call("c-s", "T", "step", line=6), sym("S", "<anon>", path=path, kind="lambda", parent="T", start=6, qname=f"{path}::<anon>#1.<anon>#1.<anon>#2"),
            call("c-p", "T", "poll", line=8), sym("P", "<anon>", path=path, kind="lambda", parent="T", start=8, qname=f"{path}::<anon>#1.<anon>#1.<anon>#3"),
            call("c-u", "m", direct, line=20), sym("U", "<anon>", path=path, kind="lambda", parent="m", start=20, qname=f"{path}::<anon>#2"),
            sym("F", "hasHorizontalOverflow", path=path, kind="function", parent="m", start=30),
            call("c-h", "F", "evaluate", line=31), sym("H", "<anon>", path=path, kind="lambda", parent="F", start=31, qname=f"{path}::hasHorizontalOverflow.<anon>#1")]


def test_only_the_callbacks_of_test_calls_are_tests_not_the_callbacks_nested_in_a_test_body():
    """The labelled defect: 15 of 25 `e2e` symbols were `page.evaluate`/`test.step`/`expect.poll` callbacks inside a test body, or a helper's."""
    assert kinds(playwright_file()) == {"T": "e2e", "U": "e2e"}


def test_a_describe_callback_is_not_a_test_whatever_its_nesting():
    """`D` is at depth 1 like a top-level test and `T` at depth 2: the predicate is the call the callback is passed to, not the nesting depth."""
    got = kinds(playwright_file())
    assert "D" not in got and got["T"] == "e2e"


@pytest.mark.parametrize("callee", ["test", "it", "specify", "only", "skip", "fixme", "concurrent", "fails", "fail", "failing"])
def test_a_callback_of_any_test_declaration_form_is_a_test(callee):
    assert kinds(playwright_file(direct=callee)) == {"T": "e2e", "U": "e2e"}


@pytest.mark.parametrize("callee", ["describe", "step", "evaluate", "poll", "beforeEach", "afterAll", "waitForFunction", "test_"])
def test_a_callback_of_any_other_call_is_not_a_test(callee):
    assert kinds(playwright_file(direct=callee)) == {}


def test_a_unit_test_file_keeps_unit_and_only_for_the_callbacks_of_test_calls():
    got = kinds(playwright_file(path="src/price.test.ts"))
    assert got == {"T": "unit", "U": "unit"}


def test_the_callee_is_read_from_the_nearest_call_at_or_before_the_callback_in_its_own_scope():
    """A call of the callback's scope on a later line, or of another scope on any line, does not decide it."""
    recs = playwright_file() + [call("c-later", "T", "test", line=5), call("c-other", "D", "test", line=4)]
    assert kinds(recs) == {"T": "e2e", "U": "e2e"}


@pytest.mark.parametrize("order", [("test", "title"), ("title", "test"), ("it", "retry"), ("retry", "it")])
def test_a_callback_is_a_test_whichever_order_the_calls_on_its_line_are_recorded_in(order):
    """`test(title(), async ...` and `it('x', retry(async ...`: two calls of one scope on the callback's line; the bundle's order decides nothing."""
    recs = [r for r in playwright_file() if r.get("id") not in ("c-u",)]
    recs += [call(f"c-u{i}", "m", name, line=20) for i, name in enumerate(order)]
    assert kinds(recs)["U"] == "e2e"


@pytest.mark.parametrize("callee", ["<dynamic>", "skipIf", "runIf", "each", "for"])
def test_documented_limit_lost_tests_a_declaration_with_no_readable_callee_is_not_seen(callee):
    """`test.skipIf(c)('x', fn)`, `it.each(rows)('x', fn)`: the callee has no readable last identifier (or an unlisted one)."""
    assert kinds(playwright_file(direct=callee)) == {}


@pytest.mark.parametrize("callee", ["only", "skip", "test"])
def test_documented_limit_false_tests_a_callback_of_a_call_named_like_a_declaration_is_a_test(callee):
    """`describe.only(..., D)` is `only`; `/re/.test(x.replace(..., cb))` is `test`: the bundle cannot tell them from a declaration."""
    assert kinds(playwright_file(describe=callee, direct="evaluate"))["D"] == "e2e"
