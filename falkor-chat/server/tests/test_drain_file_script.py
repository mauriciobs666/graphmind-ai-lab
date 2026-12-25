"""GAL-F0080 U2: both everyday start scripts hand the server the drain file of the state
directory, the one `dev-env stop` creates; the storefront demo gets none."""

from __future__ import annotations

import os
import subprocess

import pytest
from test_opencode_config_resolution import Tree, _exe

EVERYDAY = ["start_agent_team.sh", "start_server.sh"]


def _drain_file_seen(tmp_path, script: str, **env: str) -> str:
    tree = Tree(tmp_path, script)
    _exe(tree.root / "server" / ".venv" / "bin" / "uvicorn",
         '#!/bin/sh\necho "DRAIN=${FALKORCHAT_DRAIN_FILE-unset}"\n')
    out = subprocess.run(
        ["bash", str(tree.script)], capture_output=True, text=True, timeout=60,
        env={"PATH": f"{tree.bin}:/usr/bin:/bin", "STUB_RECORD": str(tree.record),
             "FALKORCHAT_OPENCODE_CONFIG": "/explicit/opencode.json", **env})
    assert out.returncode == 0, out.stdout + out.stderr
    return out.stdout.splitlines()[-1].removeprefix("DRAIN=")


@pytest.mark.parametrize("script", EVERYDAY)
def test_the_everyday_scripts_name_the_file_in_the_state_directory(tmp_path, script):
    home = tmp_path / "home"
    assert _drain_file_seen(tmp_path, script, HOME=str(home)) == (
        f"{home}/.local/state/graphmind-ai-lab/drain")
    assert not home.exists()  # naming the file creates nothing: it would start a drain


@pytest.mark.parametrize("script", EVERYDAY)
def test_a_caller_can_name_another_file(tmp_path, script):
    assert _drain_file_seen(tmp_path, script, HOME=str(tmp_path / "home"),
                            FALKORCHAT_DRAIN_FILE="/other/drain") == "/other/drain"


@pytest.mark.parametrize("script", EVERYDAY)
def test_without_a_home_the_server_starts_without_a_drain(tmp_path, script):
    assert _drain_file_seen(tmp_path, script) == "unset"


def test_the_storefront_demo_names_none():
    scripts = os.path.join(os.path.dirname(__file__), "..", "..", "scripts")
    with open(os.path.join(scripts, "start_demo.sh")) as fh:
        assert "drain" not in fh.read().lower()
