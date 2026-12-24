"""The MCP server answers for the project the session was opened in (GAL-F0080 U3, ``docs/plans/dev-environment-switch.md`` §3.6; AC-11, the server half of AC-8).

Measured in production: the server's working directory is this repository while ``CLAUDE_PROJECT_DIR`` is the session's folder, so every in-process test here runs with the
FIRST system's folder as working directory: a lookup by working directory answers wrongly in each of them.

    cd cpg && .venv/bin/python -m pytest tests/test_clients_project.py
"""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
from project_helpers import ALPHA, BETA, install, two_systems
from test_clients import FullRecorder, _server_env, b_12, mcp_call, write_credentials

from ccg import projects
from ccg import refresh as refresh_mod
from clients import common

VAR = "CLAUDE_PROJECT_DIR"
#: one valid call of each of the five tools (ask: a question, a structured request and a change; preview: both forms), none naming a system
CALLS = [("ask", {"question": "who calls A?"}), ("ask", {"request": {"useCase": "impact", "anchor": {"kind": "name", "name": "A"}}}),
         ("ask", {"request": {"useCase": "impact", "anchor": {"kind": "change", "repo": "r", "base": "a", "head": "b"}}}), ("resolve", {"anchor": {"kind": "name", "name": "A"}}),
         ("refresh", {}), ("raw_query", {"cypher": "RETURN 1"}), ("preview", {"change": {"repo": "r", "base": "a", "head": "b"}}), ("preview", {"drop": "pv1"})]


class Five(FullRecorder):
    def ask_with_change(self, request):
        self.calls.append(("change", request))
        return b_12(), {}

    def preview_create(self, change):
        self.calls.append(("create", change))
        return {"overlay": "pv1"}

    def preview_drop(self, overlay):
        self.calls.append(("drop", overlay))
        return {"dropped": True}


@pytest.fixture
def world(tmp_path, monkeypatch):
    w = install(monkeypatch, two_systems(tmp_path))
    monkeypatch.chdir(w.first_dir)
    monkeypatch.setenv("CCG_SYSTEM", ALPHA)                    # as the repository's own .mcp.json sets it
    return w


def error_of(text):
    return json.loads(text)["error"]


def test_the_table_of_calls_covers_every_tool_the_server_has():
    from clients.mcp import server as S
    assert {n for n, _ in CALLS} == {t.name for t in asyncio.run(S.build_server().list_tools())}


@pytest.mark.parametrize("tool, args", CALLS)
def test_each_tool_without_a_system_uses_the_system_of_the_sessions_project(world, monkeypatch, tool, args):
    for directory, system in ((world.second_dir, BETA), (world.second_dir / "src" / "deep", BETA), (world.first_dir, ALPHA)):
        monkeypatch.setenv(VAR, str(directory))
        r = Five()
        is_error, text, asked = mcp_call(tool, args, r)
        assert not is_error, text
        assert asked == [system] and len(r.calls) == 1


@pytest.mark.parametrize("tool, args", CALLS)
def test_each_tool_in_a_project_of_no_system_is_the_typed_error_and_touches_no_system(world, monkeypatch, tool, args):
    monkeypatch.setenv(VAR, str(world.neither))
    r = Five()
    is_error, text, asked = mcp_call(tool, args, r)
    err = error_of(text)
    assert is_error and err["code"] == "no-graph-for-project" and asked == [] and r.calls == []
    assert err["detail"] == {"project": str(world.neither), "systems": [ALPHA, BETA]}
    assert ALPHA in err["message"] and BETA in err["message"] and "system argument" in err["message"]       # what exists, and how to ask on purpose


@pytest.mark.parametrize("tool, args", CALLS)
def test_a_system_named_on_purpose_is_used_in_any_project(world, monkeypatch, tool, args):
    for directory in (world.neither, world.second_dir):
        monkeypatch.setenv(VAR, str(directory))
        is_error, text, asked = mcp_call(tool, {**args, "system": ALPHA}, Five())
        assert not is_error and asked == [ALPHA], text


def test_a_falsy_system_is_still_the_callers_mistake_never_the_project_default(world, monkeypatch):
    monkeypatch.setenv(VAR, str(world.second_dir))
    is_error, text, _ = mcp_call("refresh", {"system": ""}, factory=lambda s: common.Client(s, host="127.0.0.1", port=16399))
    assert is_error and error_of(text)["code"] == "bad-request"


@pytest.mark.parametrize("name, args", CALLS)
def test_a_named_system_that_does_not_exist_is_a_typed_error_naming_the_ones_that_do(world, monkeypatch, name, args):
    from clients.mcp import server as S
    monkeypatch.setenv(VAR, str(world.first_dir))
    is_error, text, _ = mcp_call(name, {**args, "system": "gamma"}, factory=S.client_of)
    e = error_of(text)
    assert is_error and (e["code"], e["detail"]) == ("unknown-system", {"system": "gamma", "systems": [ALPHA, BETA]}) and ALPHA in e["message"] and BETA in e["message"]


def test_the_system_the_server_was_configured_with_may_be_named_even_without_a_manifest(world, monkeypatch):
    """A container that only answers has ``CCG_SYSTEM`` and a graph, and no manifest of that system: naming it is the same as naming none."""
    from clients.mcp import server as S
    monkeypatch.setenv("CCG_SYSTEM", "gamma")
    assert S.client_of("gamma").system == S.client_of(None).system == "gamma"


def test_ccg_system_applies_only_without_a_project_directory(world, monkeypatch):
    from clients.mcp import server as S
    monkeypatch.setenv("CCG_SYSTEM", BETA)
    monkeypatch.delenv(VAR, raising=False)
    assert mcp_call("refresh", {}, Five())[2] == [None] and S.client_of(None).system == BETA
    monkeypatch.setenv(VAR, str(world.first_dir))
    assert mcp_call("refresh", {}, Five())[2] == [ALPHA]


@pytest.mark.parametrize("bad", ["", "  ", ".", "src"])
def test_a_project_directory_that_is_no_absolute_path_is_bad_request_never_a_system(world, monkeypatch, bad):
    monkeypatch.setenv(VAR, bad)
    is_error, text, asked = mcp_call("refresh", {}, Five())
    assert is_error and error_of(text)["code"] == "bad-request" and VAR in error_of(text)["message"] and asked == []


def test_an_unusable_manifest_is_bad_request_not_no_graph(world, monkeypatch):
    monkeypatch.setenv(VAR, str(world.second_dir))
    monkeypatch.setattr(projects, "sources", lambda env=None: ((world.neither / "none.yaml", world.neither),))
    is_error, text, asked = mcp_call("refresh", {}, Five())
    assert is_error and error_of(text)["code"] == "bad-request" and asked == []


@pytest.mark.parametrize("args, project, system", [({}, "second_dir", BETA), ({"system": BETA}, "neither", BETA), ({}, "first_dir", ALPHA)])
def test_a_refresh_builds_the_system_from_its_own_manifest_and_root(world, monkeypatch, args, project, system):
    """The costliest mistake: the second system rebuilt from the first one's manifest."""
    from clients.mcp import server as S
    seen = {}

    def refresh(name, scope, **kw):
        seen.update(kw, system=name)
        raise refresh_mod.RefreshError("stop here")
    monkeypatch.setattr(refresh_mod, "refresh", refresh)
    monkeypatch.setattr(common.L, "connect", lambda *a, **k: SimpleNamespace(connection=None))
    monkeypatch.setenv("CCG_FALKORDB_PORT", "16399")
    monkeypatch.setenv(VAR, str(getattr(world, project)))
    write_credentials(system)
    is_error, text, _ = mcp_call("refresh", args, factory=S.client_of)
    assert is_error and error_of(text) == {"code": "refresh-failed", "message": "stop here"}
    assert (seen["system"], seen["manifest"], seen["repo_root"]) == (system, *(world.second if system == BETA else world.first))


# ------------------------------------------------------------------------------------------------ the real process

def _session(tmp_path, project, calls, **extra):
    """The answers of a real stdio server started as production starts it: working directory ``cpg/``, ``CLAUDE_PROJECT_DIR`` the session's folder."""
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    params = StdioServerParameters(command=sys.executable, args=["-m", "clients.mcp.server"], cwd=str(projects.CPG), env=_server_env(tmp_path, **{VAR: str(project)}, **extra))

    async def session():
        async with stdio_client(params, errlog=open(os.devnull, "w")) as (read, write):
            async with ClientSession(read, write) as s:
                await s.initialize()
                return [await s.call_tool(n, a) for n, a in calls]
    return [error_of(r.content[0].text) for r in asyncio.run(asyncio.wait_for(session(), 60))]


def test_the_real_server_in_a_foreign_project_starts_and_refuses_every_tool_with_no_graph(tmp_path):
    errors = _session(tmp_path, tmp_path, CALLS, CCG_SYSTEM="graphmind-ai-lab")
    assert [e["code"] for e in errors] == ["no-graph-for-project"] * len(CALLS)
    assert errors[0]["detail"] == {"project": str(tmp_path), "systems": ["graphmind-ai-lab"]}


def test_the_real_server_in_this_repository_answers_from_its_system_whatever_ccg_system_says(tmp_path):
    (err,) = _session(tmp_path, projects.CPG, [("raw_query", {"cypher": "RETURN 1"})], CCG_SYSTEM="elsewhere")
    assert err["code"] == "no-credentials" and "graphmind-ai-lab" in err["message"], err


@pytest.mark.parametrize("extra", [{VAR: ""}, {VAR: "rel"}, {VAR: "/", "CCG_FALKORDB_PORT": "6379"}, {VAR: "/", "CCG_WORK_ROOT": ""}])
def test_the_real_server_still_refuses_a_bad_configuration_at_start(tmp_path, extra):
    r = subprocess.run([sys.executable, "-m", "clients.mcp.server"], cwd=projects.CPG, env=_server_env(tmp_path, **extra), capture_output=True, text=True,
                       timeout=60, stdin=subprocess.DEVNULL)
    assert r.returncode == 2 and r.stdout == "" and error_of(r.stderr.strip().splitlines()[-1])["code"] == "bad-request", r.stderr[-400:]
