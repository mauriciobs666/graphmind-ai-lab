"""GAL-F0080 (FR-5, AC-4): the everyday start seeds only what the server needs, and the
sample data is loaded by `scripts/load_sample_data.sh` alone.

The first half runs the real seed and check scripts against `ws:test` and the throwaway
reference graph; the second runs copies of the start scripts with every callee stubbed and
looks at what they were called with. The whole start, with a real server, a mention and a
restart, is `scripts/test_no_sample_data.py`.

Expected ids are written out here, not read from the scripts or `DEMO_EXPECTED_DEFS`.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest
from test_opencode_config_resolution import Tree
from test_start_demo_script import _run_demo

from falkorchat import db

_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"

TRIAGE = ["triage", "v1"]
ACCESS_REQUEST = ["access-request", "v1"]


def _run(script: str, *args: str, **env: str) -> subprocess.CompletedProcess:
    # `noise` is what an operator's shell could hold; none of it may leak into a run.
    noise = {"FALKORCHAT_WS_ID", "FALKORCHAT_TRIGGER_DEF_KEY", "FALKORCHAT_AGENT_ID"}
    base = {k: v for k, v in os.environ.items() if k not in noise}
    return subprocess.run(["bash", str(_SCRIPTS / script), *args], env={**base, **env},
                          capture_output=True, text=True, timeout=120)


def _ok(out: subprocess.CompletedProcess) -> str:
    assert out.returncode == 0, out.stdout + out.stderr
    return out.stdout


def _rows(graph, query: str) -> list[list]:
    return graph.query(query).result_set


class Store:
    def __init__(self, conn):
        self.ws = db.workspace_graph(conn, "test")
        self.reference = db.reference_graph(conn)

    def labels(self) -> dict[str, int]:
        return {row[0]: row[1] for row in _rows(
            self.ws, "MATCH (n) RETURN labels(n)[0], count(n)")}

    def copies(self) -> list[list[str]]:
        return _rows(self.ws, "MATCH (d:WorkflowDefSnapshot) "
                              "RETURN d.key, d.version ORDER BY d.key DESC")

    def published(self) -> list[list[str]]:
        return _rows(self.reference, "MATCH (d:WorkflowDef) "
                                     "RETURN d.key, d.version ORDER BY d.key DESC")

    def demo_thread(self) -> list[list[str]]:
        return _rows(self.ws, "MATCH (c:Channel)-[:HAS_THREAD]->(t:Thread) "
                              "RETURN c.channelId, t.threadId")

    def members(self) -> list[list[str]]:
        return _rows(self.ws, "MATCH (m)-[:MEMBER_OF]->(c:Channel) "
                              "RETURN coalesce(m.userId, m.agentId), c.channelId "
                              "ORDER BY coalesce(m.userId, m.agentId)")


@pytest.fixture()
def store(wf_repo, conn):
    """`ws:test` and the reference graph, wiped before and after."""
    s = Store(conn)
    yield s
    for graph in (s.ws, s.reference):
        graph.query("MATCH (n) DETACH DELETE n")


# ── the seeds ───────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("args", [("--agent-only", "test"), ("test", "--agent-only")])
def test_seed_demo_agent_only_creates_the_user_and_the_agent_alone(store, args):
    _ok(_run("seed_demo.sh", *args))

    assert store.labels() == {"User": 1, "Agent": 1}
    assert _rows(store.ws, "MATCH (u:User), (a:Agent) RETURN u.userId, a.agentId, a.name") \
        == [["u1", "assistant", "Assistant"]]


def test_seed_demo_in_full_still_creates_the_demo_channel(store):
    _ok(_run("seed_demo.sh", "test"))

    assert store.demo_thread() == [["demo-general", "demo-welcome"]]
    assert store.members() == [["assistant", "demo-general"], ["u1", "demo-general"]]


def test_seed_workflows_only_triage_leaves_the_example_out(store):
    _ok(_run("seed_workflows.sh", "--only", "triage", "test"))

    assert store.copies() == [TRIAGE]
    assert store.published() == [TRIAGE]


def test_seed_workflows_in_full_still_seeds_both(store):
    _ok(_run("seed_workflows.sh", "test"))

    assert store.copies() == [TRIAGE, ACCESS_REQUEST]
    assert store.published() == [TRIAGE, ACCESS_REQUEST]


@pytest.mark.parametrize("script,args", [
    ("seed_demo.sh", ("--agents-only",)),
    ("seed_demo.sh", ("--agents-only", "test")),
    ("seed_workflows.sh", ("--triage",)),
    ("load_sample_data.sh", ("--agent-only",)),  # an option seed_demo.sh would take
    ("seed_demo.sh", ("test", "other")),
    ("seed_workflows.sh", ("--only", "test")),
    ("seed_workflows.sh", ("--only", "access-request", "test")),
    ("seed_workflows.sh", ("test", "--only")),
    ("seed_workflows.sh", ("test", "other")),
    ("load_sample_data.sh", ("--only", "test")),
    ("load_sample_data.sh", ("test", "other")),
])
def test_a_wrong_argument_is_refused_before_anything_is_written(store, script, args):
    # Without the refusal, an option would be taken as a workspace id.
    before = set(db.connect().list_graphs())
    out = _run(script, *args, FALKORCHAT_WS_ID="test")  # the workspace a dropped option leaves

    assert out.returncode == 2, out.stdout + out.stderr
    assert "Usage:" in out.stderr
    assert store.labels() == {}
    assert set(db.connect().list_graphs()) == before


# ── load_sample_data.sh ─────────────────────────────────────────────────────────────

def test_load_sample_data_adds_the_demo_channel_and_the_example_workflow(store):
    _ok(_run("seed_demo.sh", "--agent-only", "test"))
    _ok(_run("seed_workflows.sh", "--only", "triage", "test"))

    for _ in range(2):  # idempotent
        _ok(_run("load_sample_data.sh", "test"))
        assert store.demo_thread() == [["demo-general", "demo-welcome"]]
        assert store.members() == [["assistant", "demo-general"], ["u1", "demo-general"]]
        assert store.copies() == [TRIAGE, ACCESS_REQUEST]


@pytest.mark.parametrize("args,env,expected", [
    ((), {}, "acme"),
    ((), {"FALKORCHAT_WS_ID": "from-env"}, "from-env"),
    (("named",), {"FALKORCHAT_WS_ID": "from-env"}, "named"),
])
def test_load_sample_data_gives_both_seeds_the_same_workspace(tmp_path, args, env, expected):
    # Stub seeds: this one must never reach a real `ws:acme`.
    shutil.copy2(_SCRIPTS / "load_sample_data.sh", tmp_path)
    for seed in ("seed_demo.sh", "seed_workflows.sh"):
        (tmp_path / seed).write_text(f'#!/bin/sh\necho "{seed} $*" >>"{tmp_path}/calls"\n')
        (tmp_path / seed).chmod(0o755)
    out = subprocess.run(["bash", str(tmp_path / "load_sample_data.sh"), *args],
                         env={"PATH": "/usr/bin:/bin", **env},
                         capture_output=True, text=True, timeout=30)
    _ok(out)
    assert (tmp_path / "calls").read_text().splitlines() == [
        f"seed_demo.sh {expected}", f"seed_workflows.sh {expected}"]


# ── verify_workflows.sh ─────────────────────────────────────────────────────────────

LOAD_HINT = "./scripts/load_sample_data.sh test"


def test_verify_passes_without_the_example_and_says_how_to_load_it(store):
    _ok(_run("seed_workflows.sh", "--only", "triage", "test"))

    text = _ok(_run("verify_workflows.sh", "test"))
    assert "sample not loaded" in text and LOAD_HINT in text
    assert "RESULT: OK — 1 def in sync" in text


def test_verify_passes_when_only_another_workspace_loaded_the_example(store):
    # `reference` is shared: `access-request` is published there, with no copy here.
    _ok(_run("seed_workflows.sh", "test"))
    store.ws.query("MATCH (d:WorkflowDefSnapshot {key: 'access-request'})-[:HAS_STEP]->(s) "
                   "DETACH DELETE d, s")
    assert store.published() == [TRIAGE, ACCESS_REQUEST]
    assert store.copies() == [TRIAGE]

    text = _ok(_run("verify_workflows.sh", "test"))
    assert "sample not loaded" in text
    assert "RESULT: OK — 1 def in sync" in text


def test_verify_checks_the_example_once_it_is_loaded(store):
    _ok(_run("load_sample_data.sh", "test"))
    text = _ok(_run("verify_workflows.sh", "test"))
    assert "sample not loaded" not in text
    assert "RESULT: OK — 2 defs in sync" in text

    store.ws.query("MATCH (d:WorkflowDefSnapshot {key: 'access-request'}) SET d.name = 'other'")
    out = _run("verify_workflows.sh", "test")
    assert out.returncode == 1
    assert "access-request@v1: reference def and ws:test snapshot diverge" in out.stdout


@pytest.mark.parametrize("engine", [None, "0", "1"])
@pytest.mark.parametrize("lost_from", ["reference", "ws"])
def test_verify_fails_on_a_missing_definition_whatever_the_engine_setting(
        store, monkeypatch, engine, lost_from):
    # A shell has no engine setting, which reads as "off". Were a def not required then,
    # this check could no longer fail.
    monkeypatch.delenv("FALKORCHAT_WORKFLOW_ENABLED", raising=False)
    _ok(_run("seed_workflows.sh", "--only", "triage", "test"))
    getattr(store, lost_from).query("MATCH (n) DETACH DELETE n")

    out = _run("verify_workflows.sh", "test",
               **({} if engine is None else {"FALKORCHAT_WORKFLOW_ENABLED": engine}))
    assert out.returncode == 1, out.stdout + out.stderr
    where = {"reference": "not published in `reference`",
             "ws": "not materialized into ws:test"}[lost_from]
    assert f"RESULT: FAIL\n  ✗ triage@v1: {where} at this version\n" in out.stdout


def _printed_repair(out: subprocess.CompletedProcess) -> list[str]:
    assert out.returncode == 1, out.stdout + out.stderr
    [line] = [ln for ln in out.stdout.splitlines() if ln.startswith("  ./scripts/seed_")]
    return line.split()


@pytest.mark.parametrize("lost_from,expected", [
    ("nothing seeded", [TRIAGE]),
    ("reference", [TRIAGE, ACCESS_REQUEST]),
])
def test_the_printed_repair_works_and_loads_no_sample(store, lost_from, expected):
    if lost_from == "reference":
        _ok(_run("load_sample_data.sh", "test"))
        store.reference.query("MATCH (n) DETACH DELETE n")

    script, *args = _printed_repair(_run("verify_workflows.sh", "test"))
    _ok(_run(Path(script).name, *args))

    _ok(_run("verify_workflows.sh", "test"))
    assert store.copies() == expected


# ── what the start scripts call ─────────────────────────────────────────────────────

def _seeds(calls: list[dict]) -> list[list[str]]:
    return [[c["argv0"], *c["args"]] for c in calls
            if "seed" in c["argv0"] or "sample" in c["argv0"]]


def test_start_server_seeds_only_what_the_server_needs(tmp_path):
    tree = Tree(tmp_path, "start_server.sh")
    _ok(tree.run(tmp_path, "/explicit/opencode.json", FALKORCHAT_WS_ID="mine"))

    assert _seeds(tree.calls()) == [
        ["seed_demo.sh", "--agent-only", "mine"],
        ["seed_workflows.sh", "--only", "triage", "mine"],
    ]


def test_start_server_without_the_workflow_engine_seeds_no_workflow(tmp_path):
    tree = Tree(tmp_path, "start_server.sh")
    _ok(tree.run(tmp_path, "/explicit/opencode.json", FALKORCHAT_WS_ID="mine",
                 FALKORCHAT_WORKFLOW_ENABLED="0"))

    assert _seeds(tree.calls()) == [["seed_demo.sh", "--agent-only", "mine"]]


def test_start_demo_still_loads_its_own_data(tmp_path):
    out, calls = _run_demo(tmp_path)
    _ok(out)

    assert _seeds(calls) == [
        ["seed_demo.sh", "demo"], ["seed_catalog.sh", "demo"], ["seed_salesperson.sh", "demo"]]
