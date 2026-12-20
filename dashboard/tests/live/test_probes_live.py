"""Live probe gates (need Docker and the shared services; run with `pytest -m live`).

Read-only against shared instances: PING, GET /health, and the real cypher-mcp wrapper
(a short-lived `--rm` container). Nothing here stops, pauses or writes to any service.
Containers a test starts are told apart from agents' live sessions by a unique
`FALKORDB_PORT` marker in their environment, so the leak count is exact and any container
that survives is removed by marker only (never a blanket reaper).
"""

from __future__ import annotations

import json
import os
import random
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "fakes"))

from dashboard.checks.probe_http import falkor_chat_probe  # noqa: E402
from dashboard.checks.probe_mcp import CypherMcpProbe  # noqa: E402
from dashboard.checks.probe_resp import RespProbe, falkordb_dev_probe  # noqa: E402
from dashboard.config import load  # noqa: E402

pytestmark = pytest.mark.live

REPO = Path(__file__).resolve().parents[3]
WRAPPER = REPO / "cypher-mcp" / "docker-run.sh"


def reason_of(result) -> str:
    (finding,) = result.findings
    return finding.detail["reason"]


def listening(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


# --- shared instances, PING / GET only -------------------------------------------------------


def test_falkordb_dev_answers_pong():
    assert falkordb_dev_probe(load({})).run().findings == ()


@pytest.fixture
def authenticated_store():
    """Our own ephemeral FalkorDB with a password (the shape of `ccg-falkordb`), on a free port."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    run = subprocess.run(
        [
            "docker",
            "run",
            "-d",
            "--rm",
            "--pull=never",
            "--label",
            "dashboard-d3-test=1",
            "-p",
            f"127.0.0.1:{port}:6379",
            "-e",
            "REDIS_ARGS=--requirepass dashboard-d3-test",
            "falkordb/falkordb:v4.18.11",
        ],
        capture_output=True,
        text=True,
    )
    if run.returncode != 0:
        pytest.skip(f"cannot start an ephemeral authenticated FalkorDB: {run.stderr[-200:]}")
    cid = run.stdout.strip()
    try:
        if not wait_until(lambda: listening(port), timeout=15):
            pytest.skip("ephemeral FalkorDB did not start listening")
        time.sleep(1.0)
        yield port
    finally:
        subprocess.run(["docker", "rm", "-f", cid], capture_output=True)


def test_authenticated_store_is_alive_via_noauth_and_the_dev_rule_rejects_it(authenticated_store):
    port = authenticated_store
    with socket.create_connection(("127.0.0.1", port), timeout=2) as s:
        s.sendall(b"PING\r\n")
        raw = s.recv(100)
    assert raw.startswith(b"-NOAUTH"), raw  # the premise of plan 3.3, observed live
    assert RespProbe("ccg-falkordb", "127.0.0.1", port, accept_noauth=True).run().findings == ()
    assert reason_of(RespProbe("falkordb-dev", "127.0.0.1", port).run()) == "bad-reply"


def test_falkor_chat_health_if_it_is_running():
    if not listening(8200):
        pytest.skip("falkor-chat is not listening on 8200")
    assert falkor_chat_probe(load({})).run().findings == ()


# --- the real wrapper ------------------------------------------------------------------------


def test_real_wrapper_probe_is_green_within_the_check_budget():
    cfg = load({})
    start = time.monotonic()
    result = CypherMcpProbe.from_config(cfg).run()
    elapsed = time.monotonic() - start
    assert result.findings == (), result.findings
    assert elapsed < cfg.check_timeout_s


def test_absent_image_is_image_not_built_from_the_real_wrapper_stderr():
    result = (
        CypherMcpProbe.from_config(load({}))
        .__class__(
            REPO, REPO / ".mcp.json", extra_env={"CYPHER_MCP_IMAGE": "cypher-mcp:absent-xyz"}
        )
        .run()
    )
    assert reason_of(result) == "image-not-built"


def test_unreachable_daemon_is_docker_unreachable_from_the_real_wrapper_stderr():
    result = CypherMcpProbe(
        REPO, REPO / ".mcp.json", docker_host="unix:///nonexistent/dashboard-probe.sock"
    ).run()
    assert reason_of(result) == "docker-unreachable"


# --- the leak gate (security m7) -------------------------------------------------------------


def marked_containers(marker: str) -> list[str]:
    """Running containers labelled cypher-mcp=1 whose env carries our unique port marker."""
    ids = subprocess.run(
        ["docker", "ps", "-q", "--filter", "label=cypher-mcp=1"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    found = []
    for cid in ids:
        out = subprocess.run(
            ["docker", "inspect", "-f", "{{json .Config.Env}}", cid], capture_output=True, text=True
        )
        if out.returncode == 0 and f"FALKORDB_PORT={marker}" in out.stdout:
            found.append(cid)
    return found


def wait_until(predicate, timeout: float, step: float = 0.1) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(step)
    return predicate()


@pytest.fixture
def marker(tmp_path):
    value = str(random.randint(40000, 60000))
    (tmp_path / ".mcp.json").write_text(
        json.dumps(
            {
                "mcpServers": {
                    "cypher": {
                        "command": "bash",
                        "args": ["-c", 'exec "$CLAUDE_PROJECT_DIR/cypher-mcp/docker-run.sh"'],
                        "env": {"FALKORDB_HOST": "host.docker.internal", "FALKORDB_PORT": value},
                    }
                }
            }
        )
    )
    yield value
    for cid in marked_containers(value):  # test cleanup of OUR marked containers only
        subprocess.run(["docker", "rm", "-f", cid], capture_output=True)


def test_hung_probe_with_a_stub_that_ignores_stdin_close_leaves_no_container(tmp_path, marker):
    """The stub feeds the real wrapper a stdin that never closes and ignores SIGTERM, so the
    probe's only way out is the group SIGKILL; the container must go with the docker CLI."""
    stub = tmp_path / "stub.sh"
    stub.write_text(f"#!/usr/bin/env bash\ntrap '' TERM HUP\nsleep 300 | exec {WRAPPER}\n")
    stub.chmod(0o755)
    probe = CypherMcpProbe(
        tmp_path,
        tmp_path / ".mcp.json",
        command=[str(stub)],
        protocol_timeout_s=4.0,
        grace_s=0.5,
        term_s=0.5,
    )
    outcome: list = []
    t = threading.Thread(target=lambda: outcome.append(probe.run()))
    t.start()
    seen = wait_until(lambda: bool(marked_containers(marker)), timeout=8)
    t.join(15)
    assert seen, "positive control: the stub's container was never observed running"
    assert reason_of(outcome[0]) == "timeout"
    assert wait_until(lambda: not marked_containers(marker), timeout=10), (
        "container leaked after the group SIGKILL"
    )


def test_kill_9_of_the_docker_cli_leaves_no_container(tmp_path, marker):
    procs: list = []

    def capturing_popen(argv, **kw):
        proc = subprocess.Popen(argv, **kw)
        procs.append(proc)
        return proc

    probe = CypherMcpProbe(
        REPO, tmp_path / ".mcp.json", popen=capturing_popen, protocol_timeout_s=8.0
    )
    outcome: list = []
    t = threading.Thread(target=lambda: outcome.append(probe.run()))
    t.start()
    seen = wait_until(lambda: bool(marked_containers(marker)), timeout=8)
    assert seen, "positive control: the wrapper's container was never observed running"
    os.kill(procs[0].pid, signal.SIGKILL)  # the wrapper exec'd docker: this IS the docker CLI
    t.join(15)
    assert outcome and reason_of(outcome[0]) in {"bad-reply", "timeout"}
    assert wait_until(lambda: not marked_containers(marker), timeout=10), (
        "container leaked after kill -9 of the docker CLI"
    )


def test_real_wrapper_with_a_dead_database_is_refused_not_bad_reply(tmp_path, marker):
    # nothing listens on the random marker port: the server answers `graphs=0`
    result = CypherMcpProbe(REPO, tmp_path / ".mcp.json").run()
    assert reason_of(result) == "refused"
