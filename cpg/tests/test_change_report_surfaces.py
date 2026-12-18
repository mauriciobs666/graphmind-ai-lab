"""B6 M-1: the change report (new, deleted, not mapped, no preview used) comes back beside the answer through the CLI and the MCP ``ask`` (it was reachable only from Python's
``Client.ask_change``), and a change that meets no symbol carries it in the error's ``detail``. Offline: the planted repository of ``test_clients_change``."""
from __future__ import annotations

import json

import pytest
from test_change import Repo
from test_clients import mcp_call, run_cli
from test_clients_change import M_V1, ChangeReader, client, edit, range_request, world

from ccg import answer

# one change with a deleted symbol (B: lines 12-19), a new file, a skipped file and an owned-by-nobody line
M_V2 = "\n".join(M_V1.split("\n")[:11] + M_V1.split("\n")[19:])


@pytest.fixture
def planted(tmp_path):
    repo = Repo(tmp_path / "clone")
    c1 = repo.commit({"svc/m.py": M_V1, "docs/readme.md": "hello\n"})
    c2 = repo.commit({"svc/m.py": M_V2, "svc/fresh.py": "x = 1\ny = 2\n"}, delete=["docs/readme.md"])
    return repo, c1, c2


def cli_ask(planted, *extra):
    repo, c1, c2 = planted
    g, _ = world(c1)
    c = client(g, repo)
    return run_cli(["ask", *extra, "--request", json.dumps(range_request(c1, c2))], c), c


def test_the_cli_prints_the_answer_and_the_change_report_side_by_side(planted):
    (code, out, err), _ = cli_ask(planted)
    assert (code, err) == (0, "")
    doc = json.loads(out)
    assert sorted(doc) == ["answer", "change"]
    answer.validate(doc["answer"])
    rep = doc["change"]
    assert [d["qname"] for d in rep["deleted"]] == ["m.B"]                                  # one deleted symbol
    assert [n["path"] for n in rep["new"]] == ["svc/fresh.py"]                              # one new file
    assert [(n["path"], n["state"]) for n in rep["notMapped"]] == [("docs/readme.md", "not found")]   # one file the graph does not hold
    assert rep["preview"] == "none"


def test_the_answer_inside_the_cli_output_keeps_its_canonical_bytes(planted):
    (_, out, _), c = cli_ask(planted)
    text = out[len('{"answer":'):out.index(',"change":')]
    assert text.encode() == answer.dumps(json.loads(text)) and answer.is_canonical(text.encode())


@pytest.mark.parametrize("fmt", ["text", "markdown"])
def test_the_text_and_markdown_forms_list_each_part_of_the_report_under_its_own_heading(planted, fmt):
    (code, out, _), _ = cli_ask(planted, "--format", fmt)
    assert code == 0
    for heading in ("Deleted", "New", "Not mapped"):
        assert heading in out
    assert "m.B" in out and "svc/fresh.py" in out and "docs/readme.md" in out and "no preview used" in out


def test_the_mcp_ask_returns_the_same_two_parts(planted):
    repo, c1, c2 = planted
    g, _ = world(c1)
    is_error, text, _ = mcp_call("ask", {"request": range_request(c1, c2)}, client(g, repo))
    assert not is_error
    doc = json.loads(text)
    assert sorted(doc) == ["answer", "change"] and [d["qname"] for d in doc["change"]["deleted"]] == ["m.B"]
    (_, out, _), _ = cli_ask(planted)
    assert text == out.rstrip("\n")


def test_a_change_that_meets_no_symbol_is_an_error_that_carries_the_report_through_the_cli_and_the_mcp(planted):
    repo, c1, c2 = planted
    g, _ = world(c1)
    c = client(g, repo)
    only_new = {"useCase": "impact", "anchor": {"kind": "change", "repo": "repo-a", "base": c1, "head": c2}}
    only_docs = repo.commit({"docs/new.md": "x\n"})
    only_new["anchor"].update(base=c2, head=only_docs)
    code, out, err = run_cli(["ask", "--request", json.dumps(only_new)], c)
    assert (code, out) == (2, "") and json.loads(err)["error"]["code"] == "no-changed-symbols"
    assert [n["path"] for n in json.loads(err)["error"]["detail"]["change"]["new"]] == ["docs/new.md"]
    is_error, text, _ = mcp_call("ask", {"request": only_new}, c)
    assert is_error and json.loads(text)["error"]["detail"]["change"]["new"][0]["path"] == "docs/new.md"
