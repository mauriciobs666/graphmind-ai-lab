"""Test-mode safety net: no test may read or write the real credentials/key area (``~/.config/ccg``).

Every test runs with ``CCG_FORBID_REAL_CREDENTIALS=1`` (the marker lives in the environment, so child processes and ``importlib.reload`` keep
it) and with ``CCG_CREDENTIALS_DIR``/``CCG_CONFIG_DIR`` at a per-test temporary directory. The guard itself is
``ccg.atrest.assert_not_real_credentials``, the choke point every key-area and credentials operation passes through; nothing is patched here.
``tests/test_env_guard.py`` pins it.
"""
from __future__ import annotations

import threading

import pytest

import no_real_model
from ccg import atrest


@pytest.fixture(autouse=True)
def _no_real_credentials_dir(monkeypatch, tmp_path_factory):
    env = tmp_path_factory.mktemp("ccgenv")
    monkeypatch.setenv(atrest.FORBID_REAL_ENV, "1")
    monkeypatch.setenv("CCG_CREDENTIALS_DIR", str(env / "credentials"))
    monkeypatch.setenv("CCG_CONFIG_DIR", str(env / "config"))
    monkeypatch.delenv("CLAUDE_PROJECT_DIR", raising=False)      # set in an agent's shell: the MCP server would answer for that project instead of the test's system


@pytest.fixture(autouse=True)
def _front_gateway_wiring(monkeypatch, tmp_path):
    """The interpreter's gateway reads the owner's installed configuration; a test never does. Every run a test makes without its own wiring gets a temporary owner-protected
    configuration (``front_model_helpers.gateway_wiring``) and record store."""
    from ccg.front import interpret
    built, lock = [], threading.Lock()

    def wiring():
        with lock:
            if not built:
                built.append(__import__("front_model_helpers").gateway_wiring(tmp_path))
            return built[0]
    monkeypatch.setattr(interpret, "default_wiring", wiring)


@pytest.fixture(autouse=True)
def _no_real_model_server():
    """No default-tier test connects to the developer's real model server (``no_real_model``; a real process is covered by its manifest's port).

    The patch lives in a ``MonkeyPatch`` this fixture owns (a test's own ``monkeypatch.undo()`` cannot remove it). The guard's raise can be swallowed by an ``except Exception``
    in the code under test, so every hit is also recorded and fails the test here, at teardown; a test that provokes one on purpose claims it with ``no_real_model.take_hits()``."""
    no_real_model.HITS.clear()
    with pytest.MonkeyPatch.context() as mp:
        no_real_model.install(mp)
        yield
    hits = no_real_model.take_hits()
    assert not hits, f"the test touched the real model server port {no_real_model.MODEL_PORT} (a guard raise may have been swallowed): {hits}"
