"""C-1001 P3 C1: the test map in the graph rows (`ccg/assemble/rows.py`): `testKind` on a test symbol, and pytest fixtures wired by
parameter name (docs/plans/connected-code-graph-p3.md §3.3).

The pack half is `test_pack_test_frameworks.py`; here the pack facts are either planted (`PackFacts.tests`) or come from the shipped
`test-frameworks` pack run over the same records, and the links from the real linker. Reach is the answer engine's walk in miniature
(`reaches`): a symbol reaches what its call sites `CALLS`, what a `CALLS_NAME` name resolves to, and what a `VIA` link goes `TO`.
"""
from __future__ import annotations

from ccg.linker import link
from ccg.packrt import PackFacts, run_packs
from ccg.rulepack import load_pack
from linker_helpers import cons, prov
from packrt_helpers import PACKS
from test_assemble_rows import CALLER, H, SITE_A, build, by, call_rec, edges, file_rec, header, http_facts, links_of, mk_link, sym_rec

_N = [0]


def decorator(target, name, *args, line=1):
    """``args`` are ``(path, const)`` pairs."""
    _N[0] += 1
    return {"type": "decorator", "id": H("dec", _N[0]), "targetId": H("sym", target), "name": name, "line": line, "form": "decorator",
            "ordinal": 0, "args": [{"arg": a, "values": [{"const": v}]} for a, v in args]}


def fixture(target, *args, name="pytest.fixture"):
    return decorator(target, name, *args)


def param(owner, index, name, line=1):
    return {"type": "param", "id": H("p", owner, index), "symbolId": H("sym", owner), "index": index, "name": name, "line": line}


def imp(fid, module):
    return {"type": "import", "id": H("imp", fid, module), "fileId": H("file", fid), "module": module, "names": [], "line": 1,
            "ordinal": 0, "dynamic": False}


def vs(site, arg, const):
    return {"type": "valueSet", "id": H("vs", site, arg), "callSiteId": H("cs", site), "arg": arg, "values": [{"const": const}]}


FILES = {"conf": "svc/tests/conftest.py", "t": "svc/tests/test_a.py", "src": "svc/src.py", "top": "svc/conftest.py",
         "other": "svc/other/conftest.py", "t2": "svc/tests/test_b.py"}


def unit(*records):
    """One python unit: the files of `FILES` and `records`."""
    return [[header("U1", "svc", "python"), *[file_rec(f, p) for f, p in FILES.items()], *records]]


def sym(name, fid, **kw):
    return sym_rec(name, fid, FILES[fid], **kw)


def planted_test(name, kind="unit"):
    return {"packId": "test-frameworks", "ruleId": "r", "anchorId": H("sym", name), "qname": f"q::{name}", "path": "x.py", "siteId": H("sym", name),
            "line": 1, "kind": kind}


def planted_tests(*names_kinds):
    return PackFacts([], [], [], [], [], [], [], tests=[planted_test(*(x if isinstance(x, tuple) else (x, "unit"))) for x in names_kinds])


def symbol(rows, name):
    return next(s for s in rows.nodes["Symbol"] if s["name"] == name)


def wired(rows):
    """``{(owner name, fixture name): sorted target qnames}``: the call sites the fixture wiring adds (the tests plant no other)."""
    syms = by(rows, "Symbol", "symbolId")
    owner = {e["t"]: e["s"] for e in edges(rows, "Symbol", "HAS_CALL", "CallSite")}
    calls: dict[str, list[str]] = {}
    for e in edges(rows, "CallSite", "CALLS", "Symbol"):
        calls.setdefault(e["s"], []).append(syms[e["t"]]["qname"])
    return {(syms[owner[cs["callSiteId"]]]["name"], cs["calleeName"]): sorted(calls.get(cs["callSiteId"], [])) for cs in rows.nodes.get("CallSite", [])}


def reaches(rows, start: str, target: str) -> bool:
    syms = by(rows, "Symbol", "symbolId")
    sid = {s["name"]: s["symbolId"] for s in syms.values()}
    sites_of: dict[str, list[str]] = {}
    for e in edges(rows, "Symbol", "HAS_CALL", "CallSite"):
        sites_of.setdefault(e["s"], []).append(e["t"])
    out: dict[str, set] = {}
    for e in edges(rows, "CallSite", "CALLS", "Symbol"):
        out.setdefault(e["s"], set()).add(e["t"])
    resolves: dict[str, set] = {}
    for r in edges(rows, "Name", "RESOLVES_TO", "Symbol"):
        resolves.setdefault(r["s"], set()).add(r["t"])
    for e in edges(rows, "CallSite", "CALLS_NAME", "Name"):
        out.setdefault(e["s"], set()).update(resolves.get(e["t"], ()))
    to = {e["s"]: e["t"] for e in edges(rows, "Link", "TO", "Symbol")}
    for e in edges(rows, "CallSite", "VIA", "Link"):
        if e["t"] in to:
            out.setdefault(e["s"], set()).add(to[e["t"]])
    seen, todo = set(), [sid[start]]
    while todo:
        cur = todo.pop()
        if cur == sid[target]:
            return True
        if cur not in seen:
            seen.add(cur)
            todo += [x for cs in sites_of.get(cur, ()) for x in out.get(cs, ())]
    return False


# ---------------------------------------------------------------------------------------------------------------------
# testKind
# ---------------------------------------------------------------------------------------------------------------------

def test_a_symbol_the_pack_calls_a_test_carries_its_test_kind_and_no_other_does(tmp_path):
    rows = build(tmp_path, bundles=unit(sym("test_one", "t"), sym("helper", "t", start=20)), facts=planted_tests(("test_one", "e2e")))
    assert symbol(rows, "test_one")["testKind"] == "e2e"
    assert "testKind" not in symbol(rows, "helper")


def test_a_test_fact_for_a_symbol_the_snapshot_does_not_hold_is_dropped_not_fatal(tmp_path):
    rows = build(tmp_path, bundles=unit(sym("test_one", "t")), facts=planted_tests("test_one", "ghost"))
    assert symbol(rows, "test_one")["testKind"] == "unit" and rows.dropped["test-not-in-snapshot"] == 1


# ---------------------------------------------------------------------------------------------------------------------
# fixtures by parameter name
# ---------------------------------------------------------------------------------------------------------------------

def wire(tmp_path, *records, tests=("test_x",)):
    return build(tmp_path, bundles=unit(*records), facts=planted_tests(*tests))


def test_a_test_parameter_names_the_conftest_fixture_in_its_directory(tmp_path):
    rows = wire(tmp_path, sym("test_x", "t"), param("test_x", 0, "client"), sym("client", "conf"), fixture("client"))
    assert wired(rows) == {("test_x", "client"): ["svc/tests/conftest.py::client"]}


def test_a_wired_site_has_the_name_edge_and_a_resolved_call_with_no_status_override(tmp_path):
    rows = wire(tmp_path, sym("test_x", "t"), param("test_x", 0, "client"), sym("client", "conf"), fixture("client"))
    [cs] = rows.nodes["CallSite"]
    assert cs["calleeName"] == "client" and cs["path"] == "svc/tests/test_a.py"
    [name] = edges(rows, "CallSite", "CALLS_NAME", "Name")
    assert name["s"] == cs["callSiteId"] and by(rows, "Name", "nameKey")[name["t"]]["name"] == "client"
    assert [e.get("p") for e in edges(rows, "CallSite", "CALLS", "Symbol")] == [None]       # confirmed / resolved-call is the stored default
    assert edges(rows, "Name", "RESOLVES_TO", "Symbol") == [{"s": name["t"], "t": H("sym", "client")}]


def test_a_fixture_defined_in_the_test_file_is_wired(tmp_path):
    rows = wire(tmp_path, sym("test_x", "t"), param("test_x", 0, "db"), sym("db", "t", start=30), fixture("db"))
    assert wired(rows) == {("test_x", "db"): ["svc/tests/test_a.py::db"]}


def test_the_nearest_conftest_wins_over_a_conftest_above(tmp_path):
    rows = wire(tmp_path, sym("test_x", "t"), param("test_x", 0, "db"),
                sym("db", "conf"), fixture("db"), sym("db", "top") | {"id": H("sym", "db-top")}, decorator("db-top", "pytest.fixture"))
    assert wired(rows) == {("test_x", "db"): ["svc/tests/conftest.py::db"]}


def test_a_conftest_above_serves_a_test_below_it(tmp_path):
    rows = wire(tmp_path, sym("test_x", "t"), param("test_x", 0, "db"), sym("db", "top"), fixture("db"))
    assert wired(rows) == {("test_x", "db"): ["svc/conftest.py::db"]}


def test_a_fixture_in_a_conftest_of_a_sibling_directory_is_not_in_scope(tmp_path):
    rows = wire(tmp_path, sym("test_x", "t"), param("test_x", 0, "db"), sym("db", "other"), fixture("db"))
    assert wired(rows) == {}


def test_a_parameter_no_fixture_names_gets_no_site(tmp_path):
    rows = wire(tmp_path, sym("test_x", "t"), param("test_x", 0, "tmp_path"), param("test_x", 1, "monkeypatch"))
    assert wired(rows) == {} and not rows.nodes.get("CallSite")


def test_a_function_that_is_no_fixture_does_not_make_a_name_a_fixture(tmp_path):
    rows = wire(tmp_path, sym("test_x", "t"), param("test_x", 0, "db"), sym("db", "conf"))
    assert wired(rows) == {}


def test_a_fixture_that_overrides_an_outer_one_by_requesting_its_name_reaches_the_outer_one(tmp_path):
    rows = wire(tmp_path, sym("test_x", "t"), param("test_x", 0, "client"),
                sym("client", "conf"), fixture("client"), param("client", 0, "client"),
                sym("client", "top") | {"id": H("sym", "client-top")}, decorator("client-top", "pytest.fixture"))
    assert wired(rows) == {("test_x", "client"): ["svc/tests/conftest.py::client"],
                           ("client", "client"): ["svc/conftest.py::client"]}


def test_a_fixture_requesting_a_fixture_chains_to_a_function_the_test_never_names(tmp_path):
    """A fixture-injected path: `test_x(client)` -> fixture `client(app)` -> fixture `app` -> `make_app`, which the test never mentions."""
    rows = wire(tmp_path, sym("test_x", "t"), param("test_x", 0, "client"),
                sym("client", "conf"), fixture("client"), param("client", 0, "app"),
                sym("app", "conf", start=30), fixture("app"),
                sym("make_app", "src"), call_rec("mk", "app", "make_app", 31, targets=["make_app"]))
    assert reaches(rows, "test_x", "make_app")
    assert not reaches(rows, "make_app", "test_x")


def test_a_fixture_renamed_by_name_is_wired_under_the_new_name(tmp_path):
    rows = wire(tmp_path, sym("test_x", "t"), param("test_x", 0, "client"), sym("_client", "conf"), fixture("_client", ("kw.name", "client")))
    assert wired(rows) == {("test_x", "client"): ["svc/tests/conftest.py::_client"]}
    rows = wire(tmp_path, sym("test_x", "t"), param("test_x", 0, "_client"), sym("_client", "conf"), fixture("_client", ("kw.name", "client")))
    assert wired(rows) == {}


def test_the_other_fixture_decorator_spellings_are_fixtures(tmp_path):
    for name in ("fixture", "pytest.fixture", "pytest_asyncio.fixture"):
        rows = wire(tmp_path, sym("test_x", "t"), param("test_x", 0, "db"), sym("db", "conf"), fixture("db", name=name))
        assert wired(rows) == {("test_x", "db"): ["svc/tests/conftest.py::db"]}, name
    rows = wire(tmp_path, sym("test_x", "t"), param("test_x", 0, "db"), sym("db", "conf"), fixture("db", name="functools.cache"))
    assert wired(rows) == {}


def test_a_parametrize_name_shadows_a_fixture_of_that_name(tmp_path):
    rows = wire(tmp_path, sym("test_x", "t"), param("test_x", 0, "db"), param("test_x", 1, "client"),
                sym("db", "conf"), fixture("db"), sym("client", "conf", start=30), fixture("client"),
                decorator("test_x", "pytest.mark.parametrize", ("a0", "db, other"), ("a1", [1, 2])))
    assert wired(rows) == {("test_x", "client"): ["svc/tests/conftest.py::client"]}


def test_usefixtures_names_a_fixture_the_test_has_no_parameter_for(tmp_path):
    rows = wire(tmp_path, sym("test_x", "t"), sym("db", "conf"), fixture("db"), sym("cache", "conf", start=30), fixture("cache"),
                decorator("test_x", "pytest.mark.usefixtures", ("a0", "db"), ("a1", "cache")))
    assert wired(rows) == {("test_x", "db"): ["svc/tests/conftest.py::db"], ("test_x", "cache"): ["svc/tests/conftest.py::cache"]}


def test_a_name_asked_twice_makes_one_site(tmp_path):
    rows = wire(tmp_path, sym("test_x", "t"), param("test_x", 0, "db"), sym("db", "conf"), fixture("db"),
                decorator("test_x", "pytest.mark.usefixtures", ("a0", "db")))
    assert len(rows.nodes["CallSite"]) == 1


def test_an_autouse_fixture_is_wired_from_every_test_in_its_scope_and_from_no_other_function(tmp_path):
    rows = wire(tmp_path, sym("test_x", "t"), sym("test_y", "t2", start=3), sym("plain", "t", start=60),
                sym("reset", "conf"), fixture("reset", ("kw.autouse", True)), tests=("test_x", "test_y"))
    assert wired(rows) == {("test_x", "reset"): ["svc/tests/conftest.py::reset"], ("test_y", "reset"): ["svc/tests/conftest.py::reset"]}


def test_a_function_that_is_neither_test_nor_fixture_requests_no_fixture(tmp_path):
    rows = wire(tmp_path, sym("plain", "t"), param("plain", 0, "db"), sym("db", "conf"), fixture("db"), tests=())
    assert wired(rows) == {}


def test_two_fixtures_of_one_name_at_the_nearest_level_are_both_possible(tmp_path):
    rows = wire(tmp_path, sym("test_x", "t"), param("test_x", 0, "db"),
                sym("db", "t", start=30), fixture("db"), sym("db", "t", start=40) | {"id": H("sym", "db2")}, decorator("db2", "pytest.fixture"))
    assert wired(rows)[("test_x", "db")] == ["svc/tests/test_a.py::db", "svc/tests/test_a.py::db"]
    assert all(e["p"] == {"status": "possible", "reason": "name-match"} for e in edges(rows, "CallSite", "CALLS", "Symbol"))


def test_a_method_test_does_not_request_self_as_a_fixture(tmp_path):
    rows = wire(tmp_path, sym("TestA", "t", kind="type"), sym("test_x", "t", kind="method", parent="TestA", start=5),
                param("test_x", 0, "self"), param("test_x", 1, "db"), sym("self", "conf"), fixture("self"), sym("db", "conf", start=30), fixture("db"))
    assert wired(rows) == {("test_x", "db"): ["svc/tests/conftest.py::db"]}


# ---------------------------------------------------------------------------------------------------------------------
# the kind a reach across a link gives
# ---------------------------------------------------------------------------------------------------------------------

def http_world(*extra, tests):
    """`handler` provides `GET /items/{}`; `caller` consumes it (the call site `res`); `facts.tests` says which are tests."""
    recs = [sym("handler", "src", start=10), sym("caller", "src", start=30), call_rec("res", "caller", "handler", 31, targets=["handler"]),
            *extra]
    return recs, http_facts()._replace(tests=[planted_test(n, k) for n, k in tests])


def test_a_unit_test_whose_static_reach_crosses_a_link_is_an_integration_test(tmp_path):
    recs, facts = http_world(sym("test_direct", "t"), call_rec("t1", "test_direct", "caller", 5, targets=["caller"]),
                             sym("test_plain", "t", start=20), call_rec("t2", "test_plain", "handler", 25, targets=["handler"]),
                             tests=[("test_direct", "unit"), ("test_plain", "unit")])
    rows = build(tmp_path, bundles=unit(*recs), links=links_of(mk_link()), facts=facts)
    assert edges(rows, "CallSite", "VIA", "Link")
    assert symbol(rows, "test_direct")["testKind"] == "integration"        # reaches `caller`, whose site is linked
    assert symbol(rows, "test_plain")["testKind"] == "unit"                # reaches `handler`, which is only the provider side


def test_the_link_reach_is_transitive_through_resolved_calls(tmp_path):
    recs, facts = http_world(sym("test_deep", "t"), sym("mid", "src", start=60), call_rec("t1", "test_deep", "mid", 5, targets=["mid"]),
                             call_rec("m1", "mid", "caller", 61, targets=["caller"]), tests=[("test_deep", "unit")])
    rows = build(tmp_path, bundles=unit(*recs), links=links_of(mk_link()), facts=facts)
    assert symbol(rows, "test_deep")["testKind"] == "integration"


def test_a_name_match_alone_is_no_static_reach_across_a_link(tmp_path):
    recs, facts = http_world(sym("test_name", "t"), call_rec("t1", "test_name", "caller", 5), tests=[("test_name", "unit")])
    rows = build(tmp_path, bundles=unit(*recs), links=links_of(mk_link()), facts=facts)
    assert symbol(rows, "test_name")["testKind"] == "unit"


def test_the_link_reach_never_lowers_an_e2e_test_and_leaves_an_integration_one(tmp_path):
    recs, facts = http_world(sym("test_e", "t"), call_rec("t1", "test_e", "caller", 5, targets=["caller"]),
                             sym("test_i", "t", start=20), call_rec("t2", "test_i", "caller", 25, targets=["caller"]),
                             tests=[("test_e", "e2e"), ("test_i", "integration")])
    rows = build(tmp_path, bundles=unit(*recs), links=links_of(mk_link()), facts=facts)
    assert [symbol(rows, "test_e")["testKind"], symbol(rows, "test_i")["testKind"]] == ["e2e", "integration"]


def test_a_recursive_pair_of_helpers_ends_the_reach(tmp_path):
    recs, facts = http_world(sym("test_loop", "t"), sym("a", "src", start=60), sym("b", "src", start=70),
                             call_rec("t1", "test_loop", "a", 5, targets=["a"]), call_rec("a1", "a", "b", 61, targets=["b"]),
                             call_rec("b1", "b", "a", 71, targets=["a"]), tests=[("test_loop", "unit")])
    rows = build(tmp_path, bundles=unit(*recs), links=links_of(mk_link()), facts=facts)
    assert symbol(rows, "test_loop")["testKind"] == "unit"


# ---------------------------------------------------------------------------------------------------------------------
# a planted handler, through the shipped pack and the real linker
# ---------------------------------------------------------------------------------------------------------------------

def test_a_planted_handler_is_reached_from_a_test_that_builds_its_client_and_from_one_that_takes_it_from_a_fixture(tmp_path):
    pk = load_pack(PACKS / "test-frameworks" / "pack.yaml")
    builds = call_rec("c1", "test_builds", "get", 12) | {"resolution": "external", "externalTarget": "fastapi/testclient.py:<module>.TestClient.get"}
    takes = call_rec("c2", "test_takes", "get", 22)
    recs = [imp("t", "fastapi.testclient"),
            sym("make_client", "t", start=2), sym("test_builds", "t", start=10), sym("test_takes", "t", start=20),
            param("test_takes", 0, "client"), sym("client", "t", start=30), fixture("client"),
            sym("read_item", "src", start=10), builds, vs("c1", "a0", "/items/7"), takes, vs("c2", "a0", "/items/7")]
    bundles = unit(*recs)
    mine = run_packs(bundles, [pk])
    facts = PackFacts([prov(H("sym", "read_item"), "http", "GET /items/{}")], mine.consumers, [], [], [], [], [], tests=mine.tests)
    links = link(facts, bundles, packs=[pk])
    rows = build(tmp_path, bundles=bundles, links=links, facts=facts, packs=[pk], pack_dirs={"test-frameworks": PACKS / "test-frameworks"})
    assert reaches(rows, "test_builds", "read_item")
    assert reaches(rows, "test_takes", "read_item")
    assert not reaches(rows, "client", "read_item")
    assert {n: symbol(rows, n).get("testKind") for n in ("test_builds", "test_takes", "client", "make_client")} == {
        "test_builds": "integration", "test_takes": "integration", "client": None, "make_client": None}


def test_two_facts_for_one_symbol_take_the_strongest_kind_whatever_their_order(tmp_path):
    for order in (("unit", "e2e", "integration"), ("e2e", "integration", "unit"), ("integration", "unit", "e2e")):
        facts = PackFacts([], [], [], [], [], [], [], tests=[planted_test("test_one", k) for k in order])
        rows = build(tmp_path, bundles=unit(sym("test_one", "t")), facts=facts)
        assert symbol(rows, "test_one")["testKind"] == "e2e", order
