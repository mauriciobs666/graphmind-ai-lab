"""`scripts/demo_falkor_chat.sh` against a stand-in for falkor-chat's MCP endpoint: the demo
thread is sample data that falkor-chat no longer loads by itself (GAL-F0080), so the script
checks for it first and says how to load it.

The real script runs from a scratch copy of the component, whose `.venv` is this test run's.
"""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]

# Two channels, so that a check that looks at the first one alone fails.
_SERVER = """
import sys
from mcp.server.fastmcp import FastMCP

port, threads, log = int(sys.argv[1]), sys.argv[2].split(","), sys.argv[3]
mcp = FastMCP("stand-in", host="127.0.0.1", port=port)
messages = []

@mcp.tool()
def list_channels(limit: int = 50) -> list[dict]:
    return [{"channelId": "other"}, {"channelId": "c"}]

@mcp.tool()
def list_threads(channel_id: str, limit: int = 50) -> list[dict]:
    return [{"threadId": t} for t in threads] if channel_id == "c" else []

@mcp.tool()
def send_message(body: str, re: str) -> dict:
    open(log, "a").write(re + chr(10))
    messages.append({"text": body, "threadId": re})
    return {}

@mcp.tool()
def read_messages(re: str, since: int = 0, limit: int = 50) -> list[dict]:
    return messages

mcp.run(transport="streamable-http")
"""


def _run_demo(tmp_path: Path, threads: str) -> tuple[subprocess.CompletedProcess, list[str]]:
    tree = tmp_path / "mcp-monitor"
    for part in ("scripts", "mcp_monitor"):
        shutil.copytree(_ROOT / part, tree / part)
    shutil.copy2(_ROOT / "run.sh", tree)
    (tree / ".venv").symlink_to(sys.prefix)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    sent = tmp_path / "sent"
    sent.touch()
    (tmp_path / "server.py").write_text(_SERVER)
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "TMPDIR": str(tmp_path),
           "PYTHONPATH": str(tree), "no_proxy": "127.0.0.1",
           "FALKORCHAT_MCP_URL": f"http://127.0.0.1:{port}/mcp"}
    server = subprocess.Popen([sys.executable, str(tmp_path / "server.py"), str(port), threads,
                               str(sent)], env=env, stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL)
    try:
        for _ in range(100):
            with socket.socket() as s:
                if s.connect_ex(("127.0.0.1", port)) == 0:
                    break
            time.sleep(0.1)
        out = subprocess.run(["bash", str(tree / "scripts" / "demo_falkor_chat.sh")], env=env,
                             capture_output=True, text=True, timeout=90)
    finally:
        server.kill()
        server.wait()
    return out, sent.read_text().splitlines()


@pytest.mark.parametrize("threads", ["", "another-thread"])
def test_without_the_demo_thread_it_stops_and_says_how_to_load_it(tmp_path, threads):
    out, sent = _run_demo(tmp_path, threads)

    assert out.returncode == 1, out.stdout + out.stderr
    assert "demo-welcome" in out.stderr
    assert "./falkor-chat/scripts/load_sample_data.sh" in out.stderr
    assert sent == [] and "starting mcp-monitor" not in out.stdout


def test_with_the_demo_thread_it_runs_to_a_pass(tmp_path):
    out, sent = _run_demo(tmp_path, "another-thread,demo-welcome")

    assert out.returncode == 0, out.stdout + out.stderr
    assert "PASS" in out.stdout
    assert sent == ["demo-welcome"]


def test_the_load_script_it_names_exists():
    script = _ROOT.parent / "falkor-chat" / "scripts" / "load_sample_data.sh"
    assert os.access(script, os.X_OK)
