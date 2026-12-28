"""`scripts/set_shop_model.sh`: the shop's model as an explicit choice of the workspace
(cyber-storefront plan §3.8, AC-19).

The real wrapper and script run against a FalkorDB workspace of their own, which each test
creates and removes. No model is called, except by the last test: a server on 127.0.0.1.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest
from conftest import _falkordb_reachable
from test_spend_wiring import MESSAGES, FakeProvider, _answer

from falkorchat import config, db
from falkorchat.modelconfig import GraphWorkspaceOverrides, ModelGateway, shop_model
from falkorchat.proof_defs import SALESPERSON_DEF
from falkorchat.repository import Repository

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "set_shop_model.sh"
WS = "set-shop-model-probe"
HAIKU = "anthropic/claude-haiku-5-5"
OTHERS = {"guard": "g/1", "embedding": "e/2", "responder": "r/3"}
# Public addresses as numbers, so that no name server is asked.
PROVIDERS = {
    "anthropic": {"options": {"baseURL": "https://160.79.104.10/v1"}},
    "hosted": {"options": {"baseURL": "https://93.184.216.34/v1"}},
    "lmstudio": {"options": {"baseURL": "http://127.0.0.1:1"}},
}
OVERLAY = {
    "defaults": {"step": "lmstudio/the-default", "embedding": "lmstudio/e"},
    "models": {"hosted/priced": {"price": {"input": 1, "output": 2}}},
    "roles": {"two": {"models": ["lmstudio/a", "lmstudio/b"]}},
}


@pytest.fixture()
def graph():
    if not _falkordb_reachable():
        pytest.skip("FalkorDB not reachable")
    graph = db.connect().select_graph(f"ws:{WS}")
    _delete(graph)
    graph.query("CREATE (:Probe)")
    yield graph
    _delete(graph)


def _delete(graph) -> None:
    try:
        graph.delete()
    except Exception:  # noqa: BLE001 - it did not exist
        pass


@pytest.fixture()
def repo(graph) -> Repository:
    return Repository(db.connect())


@pytest.fixture()
def files(tmp_path) -> dict[str, str]:
    (tmp_path / "opencode.json").write_text(json.dumps({"provider": PROVIDERS}))
    (tmp_path / "models.json").write_text(json.dumps(OVERLAY))
    return {"FALKORCHAT_OPENCODE_CONFIG": str(tmp_path / "opencode.json"),
            "FALKORCHAT_MODEL_CONFIG": str(tmp_path / "models.json")}


@pytest.fixture()
def run(tmp_path, files):
    def _run(*args: str, **env: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["bash", str(SCRIPT), *args], capture_output=True, text=True, timeout=60,
            env={"HOME": str(tmp_path), "PATH": "/usr/bin:/bin", **files,
                 "FALKORDB_HOST": config.FALKORDB_HOST,
                 "FALKORDB_PORT": str(config.FALKORDB_PORT), "FALKORCHAT_WS_ID": WS, **env},
        )

    return _run


def _write(repo, **overrides) -> None:
    repo.write_model_overrides(WS, at=1, by="test", **overrides)


def _stored(repo) -> dict:
    return repo.read_model_overrides(WS)


# ── set, show, clear ─────────────────────────────────────────────────────────


def test_a_choice_is_stored_as_the_agents_override_and_nothing_else_changes(run, repo):
    _write(repo, agent="lmstudio/old", **OTHERS)
    done = run(HAIKU)
    assert done.returncode == 0, done.stderr
    assert _stored(repo) == {"agentModel": HAIKU, "guardModel": "g/1",
                             "embeddingModel": "e/2", "responderModel": "r/3"}
    assert HAIKU in done.stdout and f"ws:{WS}" in done.stdout and "lmstudio/old" in done.stdout


def test_a_first_choice_needs_no_earlier_settings(run, repo):
    assert run(HAIKU).returncode == 0
    assert _stored(repo) == {"agentModel": HAIKU, "guardModel": None, "embeddingModel": None,
                             "responderModel": None}


def test_clear_removes_the_choice_and_keeps_the_other_overrides(run, repo):
    _write(repo, agent=HAIKU, **OTHERS)
    done = run("--clear")
    assert done.returncode == 0, done.stderr
    assert _stored(repo) == {"agentModel": None, "guardModel": "g/1", "embeddingModel": "e/2",
                             "responderModel": "r/3"}
    again = run("--clear")
    assert again.returncode == 0 and "no model was chosen" in again.stdout


def test_show_changes_nothing_and_names_what_answers(run, repo, graph):
    done = run("--show")
    assert done.returncode == 0, done.stderr
    expected = shop_model(
        _Default(), SALESPERSON_DEF["steps"], ws=WS
    )
    assert "No model is chosen" in done.stdout and expected in done.stdout
    assert graph.query("MATCH (n) RETURN count(n)").result_set == [[1]]
    _write(repo, agent=HAIKU, **OTHERS)
    done = run("--show")
    assert HAIKU in done.stdout and "No model is chosen" not in done.stdout


class _Default:
    """What a def without a choice falls back to, worked out here and not by the gateway."""

    def resolve(self, kind, *, requested, ws):
        return requested or OVERLAY["defaults"][kind]


@pytest.mark.parametrize("bad", [
    "claude-haiku", "two", "/x", "anthropic/", " anthropic/x", "anthropic/x ", "anthropic/x\n",
    "anthropic/a\x07b", "anthropic/a b", "", "anthropic/" + "x" * 5000,
])
def test_something_that_is_no_model_is_refused(run, repo, bad):
    _write(repo, agent="lmstudio/old", **OTHERS)
    done = run(bad)
    assert done.returncode in (1, 2) and done.stderr and "Traceback" not in done.stderr
    assert _stored(repo)["agentModel"] == "lmstudio/old"


def test_a_provider_the_server_does_not_know_is_refused(run, repo):
    done = run("nowhere/x")
    assert done.returncode == 1 and "nowhere" in done.stderr
    assert _stored(repo)["agentModel"] is None


def test_a_paid_model_without_a_price_is_stored_with_a_warning(run, repo):
    done = run("hosted/unpriced")
    assert done.returncode == 0
    assert "WARNING" in done.stderr and "price" in done.stderr
    assert _stored(repo)["agentModel"] == "hosted/unpriced"
    assert "WARNING" not in run("hosted/priced").stderr


@pytest.mark.parametrize("args", [(), ("--show", "--clear"), (HAIKU, "--show"), ("--x",),
                                  (HAIKU, HAIKU)])
def test_unclear_arguments_are_a_usage_error(run, repo, args):
    assert run(*args).returncode == 2
    assert _stored(repo)["agentModel"] is None


@pytest.mark.parametrize("ws", ["ws:demo", " demo", "a b", "x" * 5000])
def test_a_wrong_workspace_name_never_reaches_the_database(run, ws):
    done = run("--show", FALKORCHAT_WS_ID=ws, FALKORDB_PORT="1")
    assert done.returncode == 1 and "FALKORCHAT_WS_ID" in done.stderr


def test_a_workspace_that_does_not_exist_is_not_created(run, graph):
    done = run(HAIKU, FALKORCHAT_WS_ID=f"{WS}-none")
    assert done.returncode == 1 and "create_workspace.sh" in done.stderr
    assert f"ws:{WS}-none" not in db.connect().list_graphs()


def test_check_on_a_fresh_machine_names_both_steps(run, graph):
    done = run("--check", FALKORCHAT_WS_ID=f"{WS}-none")
    assert (done.returncode, done.stdout) == (1, "")
    assert done.stderr.index("create_workspace.sh") < done.stderr.index("set_shop_model.sh <")


def test_an_unreachable_database_is_said_without_a_traceback(run):
    done = run("--show", FALKORDB_PORT="1")
    assert done.returncode == 1
    assert "unreachable" in done.stderr and "Traceback" not in done.stderr


def test_the_default_workspace_is_the_demos(run):
    done = run("--show", FALKORCHAT_WS_ID="", FALKORDB_PORT="1")
    assert "ws:demo" in done.stderr


# ── what start_demo.sh asks ──────────────────────────────────────────────────


@pytest.mark.parametrize("ref, workers", [
    (HAIKU, 16), ("hosted/priced", 16), ("lmstudio/x", 2),
])
def test_check_prints_the_model_and_its_turn_workers(run, repo, ref, workers):
    _write(repo, agent=ref)
    done = run("--check")
    assert (done.returncode, done.stdout) == (0, f"model={ref}\nturn_workers={workers}\n")


def test_check_refuses_a_shop_without_a_choice(run, graph):
    done = run("--check")
    assert (done.returncode, done.stdout) == (1, "")
    assert f"FALKORCHAT_WS_ID={WS}" in done.stderr
    assert "set_shop_model.sh <provider/model>" in done.stderr


def test_check_refuses_a_paid_model_without_a_price(run, repo, files):
    _write(repo, agent="hosted/unpriced")
    done = run("--check")
    assert (done.returncode, done.stdout) == (1, "")
    assert "price" in done.stderr and files["FALKORCHAT_MODEL_CONFIG"] in done.stderr


@pytest.mark.parametrize("ref", ["two", "nowhere/x"])
def test_check_refuses_a_choice_that_is_not_one_usable_model(run, repo, ref):
    _write(repo, agent=ref)
    done = run("--check")
    assert (done.returncode, done.stdout) == (1, "")
    assert done.stderr and "Traceback" not in done.stderr


# ── AC-19: another model by configuration alone ──────────────────────────────


def test_the_model_that_answers_follows_the_overlay_the_script_and_the_override(
    run, repo, files, monkeypatch, tmp_path
):
    provider = FakeProvider()
    (tmp_path / "opencode.json").write_text(json.dumps({"provider": {"stub": {"options": {
        "baseURL": f"http://127.0.0.1:{provider.port}/v1"}}}}))
    monkeypatch.setattr(config, "OPENCODE_CONFIG_PATH", files["FALKORCHAT_OPENCODE_CONFIG"])
    monkeypatch.setattr(config, "MODEL_CONFIG_PATH", files["FALKORCHAT_MODEL_CONFIG"])
    steps = [{"type": "agent", "config": "{}"}]      # a def that names no model, as v10 does

    def answering() -> str:
        provider.replies = [_answer()]
        gateway = ModelGateway.from_env(workspace_overrides=GraphWorkspaceOverrides(repo))
        assert gateway.llm("step", ws=WS).complete(MESSAGES) == "ok"
        body = json.loads(provider.requests[-1].split(b"\n\n", 1)[1])
        assert shop_model(gateway, steps, ws=WS).primary.model == body["model"]
        return body["model"]

    def overlay(model: str) -> None:
        (tmp_path / "models.json").write_text(json.dumps({"defaults": {"step": model}}))

    try:
        overlay("stub/one")
        assert answering() == "one"
        overlay("stub/two")
        assert answering() == "two"
        assert run("stub/one").returncode == 0
        assert answering() == "one"
        _write(repo, agent="stub/two")
        assert answering() == "two"
        assert run("--clear").returncode == 0
        overlay("stub/one")
        assert answering() == "one"
    finally:
        provider.close()


def test_the_script_is_executable():
    assert os.access(SCRIPT, os.X_OK)
