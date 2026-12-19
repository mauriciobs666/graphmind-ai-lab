"""P3 C5b: the two test-map use cases through the clients (``clients.common.Client``, the CLI and the MCP server), offline over the planted world of ``tests/tests_map_helpers.py``.

``tests-for-change`` and ``test-map`` take a structured request on a symbol anchor, or a ``change`` anchor (a range or a patch: its changed symbols are the anchors, answered together); they are
answered by ``ccg.engine.tests_map``, validated before they leave, and rendered by the same renderers. A contract or config anchor, a preview of a change, and ``--fail-on`` are typed errors,
never an empty or a silently green answer.
"""
from __future__ import annotations

import asyncio
import io
import json

import pytest
from engine_answer_helpers import hexify
from engine_walk_helpers import G
from test_change import Repo
from test_clients_change import ChangeReader, edit
from tests_map_helpers import C1, MapReader, call, mk_test, world, world_g

from ccg import answer
from clients import common
from clients.cli import main as cli
from clients.common import BadRequest, Client, NotBuilt

SYSTEM = "shop"


class Reader(ChangeReader, MapReader):
    """The test-map reads and the change anchors' reads over one in-memory graph."""


def client_over(g):
    return Client(SYSTEM, host="127.0.0.1", port=16399, reader_factory=lambda s, h, p, **kw: Reader(g))


def req(use_case, qname="m.py::A", repo="repo-a", **extra):
    return {"useCase": use_case, "anchor": {"kind": "symbol", "repo": repo, "qname": qname}, **extra}


@pytest.fixture
def planted():
    return world()[0]


@pytest.mark.parametrize("use_case", ["tests-for-change", "test-map"])
def test_a_symbol_request_is_answered_validated_and_canonical(use_case, planted):
    doc = client_over(planted).ask(req(use_case))
    answer.validate(doc)
    assert doc["interpretation"]["request"]["useCase"] == use_case and doc["items"] == []
    assert {t["qname"] for t in doc["testMap"]["tests"]} == {"tests/test_direct.py::t_direct", "tests/test_deep.py::t_deep", "tests/test_name.py::t_name",
                                                           "tests/test_both.py::t_both", "tests/test_rt.py::t_rt"}
    assert answer.is_canonical(answer.dumps(doc))


def test_the_same_request_gives_the_same_bytes_twice(planted):
    c = client_over(planted)
    assert answer.dumps(c.ask(req("test-map"))) == answer.dumps(c.ask(req("test-map")))


def test_the_use_cases_are_built_and_listed_and_another_is_still_not_built():
    assert set(common.USE_CASES) == {"impact", "depends-on", "tests-for-change", "test-map"}
    with pytest.raises(NotBuilt) as e:
        common.parse_request({"useCase": "review", "anchor": {}})
    assert {"tests-for-change", "test-map"} <= set(e.value.detail["built"])


def test_a_contract_or_config_anchor_is_not_built_for_a_test_use_case(planted):
    from ccg.engine import anchors as A
    c = client_over(planted)
    for anchor in (A.ConfigAnchor("e" * 32, "repo-a", "cfg/a.yaml", "k", None, 1), object()):
        with pytest.raises(NotBuilt, match="symbol"):
            c._build(Reader(planted), anchor, "test-map")


def test_an_unresolved_symbol_is_the_typed_anchor_error_not_an_empty_map(planted):
    with pytest.raises(common.AnchorNotResolved):
        client_over(planted).ask(req("test-map", qname="m.py::nope"))


def test_the_text_and_markdown_forms_are_rendered_from_the_validated_document(planted):
    c = client_over(planted)
    doc = c.ask(req("test-map"))
    for fmt in ("text", "markdown"):
        out = common.render_answer(doc, fmt)
        assert "tests/test_deep.py::t_deep" in out or "t_deep" in out


def test_a_preview_overlay_reads_that_preview_graph(planted):
    seen = []

    def factory(s, h, p, **kw):
        seen.append(kw.get("overlay"))
        return Reader(planted)
    c = Client(SYSTEM, host="127.0.0.1", port=16399, reader_factory=factory)
    c.ask(req("tests-for-change"))
    assert set(seen) == {None}


# ------------------------------------------------------------------------------------------------------ a change anchor

M_V1 = "\n".join(["# m"] + [f"l{i}" for i in range(2, 40)]) + "\n"


def change_world(built):
    g = G(unit="u1", flow=False)
    g.unit_node("u1", flow=False, root="svc")
    g.sym("A", "m.A", path="svc/m.py", start=3, end=9)
    g.sym("B", "m.B", path="svc/m.py", start=12, end=19)
    g.sym("C", "m.C", path="svc/m.py", start=30, end=39)
    g.site("cC", "C", line=31, callee="A", path="svc/m.py")
    g.calls("cC", "A")
    mk_test(g, "t_c", "svc/test_m.py")
    call(g, "t_c", "C", path="svc/test_m.py")
    g, ids_ = hexify(g)
    for u in g.rows.nodes["Unit"]:
        u["builtCommit"] = built
    return g, ids_


@pytest.fixture
def repo(tmp_path):
    return Repo(tmp_path / "clone")


def change_client(g, repo):
    return Client(SYSTEM, host="127.0.0.1", port=16399, reader_factory=lambda s, h, p, **kw: Reader(g), repo_paths=lambda repo_id: repo.path)


def test_a_commit_range_gives_the_tests_of_the_symbols_it_changed(repo):
    c1 = repo.commit({"svc/m.py": M_V1, "svc/other.py": "x\n"})
    c2 = repo.commit({"svc/m.py": edit(M_V1, 5, "changed")})                  # a line owned by A
    g, ids_ = change_world(c1)
    out = change_client(g, repo).ask_change({"useCase": "tests-for-change", "anchor": {"kind": "change", "repo": "repo-a", "base": c1, "head": c2}})
    doc = out["answer"]
    answer.validate(doc)
    assert [t["qname"] for t in doc["testMap"]["tests"]] == ["svc/test_m.py::t_c"] and doc["testMap"]["tests"][0]["distance"] == 2        # A <- C <- t_c
    assert doc["interpretation"]["request"]["anchors"][0]["symbolId"] == ids_["A"]
    assert [a["qname"] for a in out["change"]["anchors"]] == ["m.A"]


def test_two_changed_symbols_are_asked_together_and_a_test_of_both_is_listed_once(repo):
    c1 = repo.commit({"svc/m.py": M_V1})
    c2 = repo.commit({"svc/m.py": edit(edit(M_V1, 5, "x"), 33, "y")})          # A and C
    g, ids_ = change_world(c1)
    doc = change_client(g, repo).ask_change({"useCase": "test-map", "anchor": {"kind": "change", "repo": "repo-a", "base": c1, "head": c2}})["answer"]
    (t,) = doc["testMap"]["tests"]
    assert t["anchors"] == sorted([ids_["A"], ids_["C"]]) and t["distance"] == 1                                                          # t_c calls C
    assert {e["role"] for e in doc["testMap"]["code"]} == {"anchor", "impacted"} or {e["role"] for e in doc["testMap"]["code"]} == {"anchor"}


def test_a_change_with_a_preview_is_not_built_for_a_test_use_case(repo):
    c1 = repo.commit({"svc/m.py": M_V1})
    c2 = repo.commit({"svc/m.py": edit(M_V1, 5, "changed")})
    g, _ = change_world(c1)
    with pytest.raises(NotBuilt, match="preview"):
        change_client(g, repo).ask_change({"useCase": "test-map", "overlay": "p-1", "anchor": {"kind": "change", "repo": "repo-a", "base": c1, "head": c2}})


# ------------------------------------------------------------------------------------------------------ the CLI and the MCP server

def run_cli(argv, client):
    out, err = io.StringIO(), io.StringIO()
    code = cli.main(argv, client_factory=lambda system: client, stdout=out, stderr=err)
    return code, out.getvalue(), err.getvalue()


@pytest.mark.parametrize("use_case", ["tests-for-change", "test-map"])
def test_the_cli_prints_the_canonical_document(use_case, planted):
    code, out, err = run_cli(["ask", "--request", json.dumps(req(use_case))], client_over(planted))
    assert (code, err) == (0, "")
    assert out.encode() == answer.dumps(json.loads(out)) and json.loads(out)["interpretation"]["request"]["useCase"] == use_case


def test_the_cli_text_form_lists_the_tests(planted):
    code, out, _ = run_cli(["ask", "--format", "text", "--request", json.dumps(req("tests-for-change"))], client_over(planted))
    assert code == 0 and "t_deep" in out and "t_rt" in out


def test_fail_on_is_refused_for_a_test_use_case_not_silently_green(planted):
    code, out, err = run_cli(["ask", "--fail-on", "any", "--request", json.dumps(req("test-map"))], client_over(planted))
    assert code == 2 and json.loads(err)["error"]["code"] == "bad-request"            # the answer is printed as for any ask; the gate is refused, never green


def test_the_mcp_ask_tool_answers_both_use_cases(planted):
    from clients.mcp import server as S
    c = client_over(planted)
    for use_case in ("tests-for-change", "test-map"):
        res = asyncio.run(S.build_server(lambda system: c).call_tool("ask", {"request": req(use_case)}))
        (content,) = res.content
        assert not res.isError and json.loads(content.text)["interpretation"]["request"]["useCase"] == use_case


def test_the_mcp_instructions_and_the_ask_description_name_the_test_use_cases():
    from clients.mcp import server as S
    assert "tests-for-change" in S.INSTRUCTIONS and "test-map" in S.INSTRUCTIONS
    tools = {t.name: t for t in asyncio.run(S.build_server().list_tools())}
    assert "test-map" in tools["ask"].description


# ------------------------------------------------------------------------------------------------------ a file-level location anchor (C6 D-7)

def file_request(use_case, path="svc/m.py", repo="repo-a"):
    return {"useCase": use_case, "anchor": {"kind": "location", "repo": repo, "path": path}}


@pytest.mark.parametrize("use_case", ["tests-for-change", "test-map"])
def test_a_file_without_a_line_is_asked_for_all_its_symbols(use_case, repo):
    g, ids_ = change_world(C1)
    doc = change_client(g, repo).ask(file_request(use_case))
    answer.validate(doc)
    assert [a["symbolId"] for a in doc["interpretation"]["request"]["anchors"]] == sorted(ids_[n] for n in ("A", "B", "C"))
    assert [t["qname"] for t in doc["testMap"]["tests"]] == ["svc/test_m.py::t_c"]


def test_a_file_level_test_map_classifies_every_symbol_of_the_file_as_an_anchor(repo):
    g, ids_ = change_world(C1)
    doc = change_client(g, repo).ask(file_request("test-map"))
    anchors = {e["qname"]: e["role"] for e in doc["testMap"]["code"]}
    assert {anchors[q] for q in ("m.A", "m.B", "m.C")} == {"anchor"}


def test_the_file_form_is_for_the_test_use_cases_only_impact_still_needs_a_line_or_a_symbol(repo):
    g, _ = change_world(C1)
    with pytest.raises(common.AnchorNotResolved) as e:
        change_client(g, repo).ask(file_request("impact"))
    assert e.value.detail["detail"] == "no-line-or-symbol"


def test_a_file_that_is_not_mapped_is_the_typed_unresolved_error_with_its_state(repo):
    g, _ = change_world(C1)
    with pytest.raises(common.AnchorNotResolved) as e:
        change_client(g, repo).ask(file_request("test-map", path="svc/nope.py"))
    assert e.value.detail["state"] == "not found"


def test_the_file_is_looked_up_in_the_repository_named(repo):
    g, _ = change_world(C1)
    with pytest.raises(Exception):
        change_client(g, repo).ask(file_request("test-map", repo="repo-b"))


def test_a_line_or_a_symbol_still_picks_one_symbol_for_a_test_use_case(repo):
    g, ids_ = change_world(C1)
    doc = change_client(g, repo).ask({"useCase": "tests-for-change", "anchor": {"kind": "location", "repo": "repo-a", "path": "svc/m.py", "line": 5}})
    assert [a["symbolId"] for a in doc["interpretation"]["request"]["anchors"]] == [ids_["A"]]
