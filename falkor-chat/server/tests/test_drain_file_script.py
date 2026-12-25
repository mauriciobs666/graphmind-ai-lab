"""GAL-F0080 U2: both everyday start scripts hand the server the drain file of the state
directory, the one `dev-env stop` creates, and warn when it is already there; the storefront demo
gets none."""

from __future__ import annotations

import os
import re
import subprocess

import pytest
from test_opencode_config_resolution import Tree, _exe

EVERYDAY = ["start_agent_team.sh", "start_server.sh"]


def _run(tmp_path, script: str, **env: str) -> subprocess.CompletedProcess:
    tree = Tree(tmp_path, script)
    _exe(tree.root / "server" / ".venv" / "bin" / "uvicorn",
         '#!/bin/sh\necho "DRAIN=${FALKORCHAT_DRAIN_FILE-unset}"\n')
    out = subprocess.run(
        ["bash", str(tree.script)], capture_output=True, text=True, timeout=60,
        env={"PATH": f"{tree.bin}:/usr/bin:/bin", "STUB_RECORD": str(tree.record),
             "FALKORCHAT_OPENCODE_CONFIG": "/explicit/opencode.json", **env})
    assert out.returncode == 0, out.stdout + out.stderr
    return out


def _drain_file_seen(tmp_path, script: str, **env: str) -> str:
    return _run(tmp_path, script, **env).stdout.splitlines()[-1].removeprefix("DRAIN=")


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


@pytest.mark.parametrize("script", EVERYDAY)
def test_a_leftover_file_is_reported_and_kept(tmp_path, script):
    """Kept, and no command to remove it: a stop may be running, and the server would take work
    that the stop loses. `dev-env start` waits for that stop."""
    leftover = tmp_path / "home" / ".local" / "state" / "graphmind-ai-lab" / "drain"
    leftover.parent.mkdir(parents=True)
    leftover.touch()
    out = _run(tmp_path, script, HOME=str(tmp_path / "home"))
    assert out.stdout.splitlines()[-1] == f"DRAIN={leftover}"  # started all the same
    warning = out.stderr[out.stderr.index("WARNING: the drain file"):]
    assert f"the drain file {leftover} exists" in warning
    assert ("If no `dev-env stop` is running, the file is a leftover, which `dev-env start` "
            "clears; during a stop it waits, and then starts everything again."
            ) in " ".join(warning.split())
    assert not re.search(r"\brm\b", out.stdout + out.stderr)
    assert leftover.exists()


@pytest.mark.parametrize("script", EVERYDAY)
@pytest.mark.parametrize("home", [True, False], ids=["no file", "no home"])
def test_without_a_leftover_nothing_is_said(tmp_path, script, home):
    out = _run(tmp_path, script, **({"HOME": str(tmp_path / "home")} if home else {}))
    assert "drain" not in out.stderr.lower()


def test_the_storefront_demo_names_none():
    scripts = os.path.join(os.path.dirname(__file__), "..", "..", "scripts")
    with open(os.path.join(scripts, "start_demo.sh")) as fh:
        assert "drain" not in fh.read().lower()
