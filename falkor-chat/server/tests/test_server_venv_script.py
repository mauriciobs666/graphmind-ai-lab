"""GAL-F0080: `scripts/shlib/server_venv.sh`, the one venv + editable-install step of the two
everyday start scripts. They share one venv, so an install must never overlap another, and a
start with nothing to install must not run pip.

Both real scripts run from one scratch tree with every callee stubbed; the pip stub logs when
it starts and ends, and stays long enough for an overlap to show. The stamp's own edge cases
(no python, no sha256sum, a changed manifest) are in `scripts/test_start_agent_team.sh`.
"""

from __future__ import annotations

import fcntl
import os
import shutil
import signal
import subprocess
import time
from pathlib import Path

import pytest
from test_opencode_config_resolution import _exe

_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
START_SCRIPTS = ["start_server.sh", "start_agent_team.sh"]

_PIP = """#!/bin/sh
echo "start $$ $*" >>"$PIP_LOG"
sleep "${PIP_SECONDS:-0}"
echo "end $$" >>"$PIP_LOG"
exit "${PIP_RC:-0}"
"""


class SharedTree:
    def __init__(self, tmp: Path):
        self.root = tmp / "falkor-chat"
        self.server = self.root / "server"
        self.log = tmp / "pip.log"
        shutil.copytree(_SCRIPTS / "shlib", self.root / "scripts" / "shlib")
        for script in START_SCRIPTS:
            shutil.copy2(_SCRIPTS / script, self.root / "scripts" / script)
        for callee in ("create_workspace.sh", "seed_demo.sh", "seed_workflows.sh",
                       "seed_agent_team.sh", "start_falkordb.sh"):
            _exe(self.root / "scripts" / callee, "#!/bin/sh\nexit 0\n")
        (self.root / "config").mkdir()
        (self.root / "config" / "logging.json").write_text("{}")
        self.server.mkdir()
        (self.server / "pyproject.toml").write_text('name = "x"\n')
        self.venv_bin = self.server / ".venv" / "bin"
        _exe(self.venv_bin / "pip", _PIP)
        _exe(self.venv_bin / "python", "#!/bin/sh\necho Python 3.x\n")
        _exe(self.venv_bin / "uvicorn", "#!/bin/sh\necho SERVING\n")
        stubs = tmp / "stubbin"
        _exe(stubs / "redis-cli", "#!/bin/sh\necho PONG\n")
        self.env = {"HOME": str(tmp), "PATH": f"{stubs}:/usr/bin:/bin",
                    "PIP_LOG": str(self.log),
                    "FALKORCHAT_OPENCODE_CONFIG": "/explicit/opencode.json"}

    def start(self, script: str, start_new_session: bool = False,
              **extra: str) -> subprocess.Popen:
        return subprocess.Popen(["bash", str(self.root / "scripts" / script)],
                                env={**self.env, **extra}, text=True,
                                start_new_session=start_new_session,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)

    def run(self, script: str, **extra: str) -> tuple[int, str]:
        proc = self.start(script, **extra)
        text, _ = proc.communicate(timeout=60)
        return proc.returncode, text

    def events(self) -> list[str]:
        if not self.log.exists():
            return []
        return [line.split()[0] for line in self.log.read_text().splitlines()]


@pytest.fixture()
def tree(tmp_path):
    return SharedTree(tmp_path)


def _wait_for(condition, seconds: float = 20) -> None:
    limit = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < limit, "timed out"
        time.sleep(0.02)


@pytest.mark.parametrize("first,second", [
    (a, b) for a in START_SCRIPTS for b in START_SCRIPTS])
def test_a_second_start_skips_pip_whichever_script_installed(tree, first, second):
    rc, text = tree.run(first)
    assert rc == 0, text
    assert tree.events() == ["start", "end"]
    assert tree.log.read_text().splitlines()[0].endswith(f"install -q -e {tree.server}[dev]")

    rc, text = tree.run(second)
    assert rc == 0, text
    assert "skipping pip" in text and "SERVING" in text
    assert tree.events() == ["start", "end"]


def test_two_simultaneous_starts_install_once(tree):
    procs = [tree.start(s, PIP_SECONDS="1.5") for s in START_SCRIPTS]
    texts = [p.communicate(timeout=60)[0] for p in procs]

    assert [p.returncode for p in procs] == [0, 0], texts
    assert tree.events() == ["start", "end"]  # the later one found the stamp current
    assert sum("waiting for it" in t for t in texts) == 1, texts


def test_two_simultaneous_installs_do_not_overlap(tree):
    # Both must run pip, so only the lock keeps them apart.
    procs = [tree.start(s, PIP_SECONDS="1.5", AGENT_TEAM_FORCE_INSTALL="1")
             for s in START_SCRIPTS]
    texts = [p.communicate(timeout=60)[0] for p in procs]

    assert [p.returncode for p in procs] == [0, 0], texts
    assert tree.events() == ["start", "end", "start", "end"]


def test_an_install_whose_start_was_killed_still_blocks_the_next(tree):
    # pip outlives a killed shell, so it must hold the lock itself.
    proc = tree.start("start_server.sh", PIP_SECONDS="2")
    _wait_for(lambda: tree.events() == ["start"])
    shells = subprocess.run(["pgrep", "-f", f"{tree.root}/scripts/start_server.sh"],
                            capture_output=True, text=True).stdout.split()
    assert len(shells) >= 2, shells  # the script and the subshell that took the lock
    for pid in shells:
        os.kill(int(pid), signal.SIGKILL)
    proc.wait(timeout=10)
    assert tree.events() == ["start"]

    rc, text = tree.run("start_agent_team.sh")
    assert rc == 0, text
    assert tree.events() == ["start", "end", "start", "end"]


def test_the_lock_is_free_once_the_server_runs(tree):
    # The server inherits the script's process: a lock it kept would block the next start.
    up = tree.log.parent / "up"
    _exe(tree.venv_bin / "uvicorn", f'#!/bin/sh\n: >"{up}"\nexec sleep 30\n')
    proc = tree.start("start_server.sh")
    try:
        _wait_for(up.exists)
        fd = os.open(tree.server, os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            os.close(fd)
    finally:
        proc.kill()
        proc.communicate()


@pytest.mark.parametrize("script", START_SCRIPTS)
@pytest.mark.parametrize("forced", ["", "1"])
def test_a_failed_install_stops_the_start_and_is_retried(tree, script, forced):
    if forced:  # over a stamp that was current: it must not survive the failure
        assert tree.run(script)[0] == 0
    rc, text = tree.run(script, PIP_RC="1", AGENT_TEAM_FORCE_INSTALL=forced)
    assert rc != 0 and "SERVING" not in text

    before = len(tree.events())
    rc, text = tree.run(script)
    assert rc == 0, text
    assert len(tree.events()) == before + 2


def test_a_copied_tree_does_not_trust_the_stamp_of_the_original(tree):
    # Its venv still runs the original's code until the copy is installed.
    assert tree.run("start_server.sh")[0] == 0
    copy = tree.root.parent / "copy"
    shutil.copytree(tree.root, copy, symlinks=True)
    tree.root, tree.server = copy, copy / "server"

    rc, text = tree.run("start_server.sh")
    assert rc == 0, text
    assert tree.events() == ["start", "end", "start", "end"]


# A stand-in for `python3 -m venv <dir>` run from a whole venv kept in $KEPT. Like the real
# one, it does not repair a pip script that is already there. With $CUT it stops halfway and
# says so: "early" before pip exists, "late" when the pip script is there but does not work.
_PYTHON3 = """#!/bin/sh
[ "$1 $2" = "-m venv" ] || exit 9
mkdir -p "$3/bin"
if [ -n "$CUT" ]; then
  if [ "$CUT" = late ]; then echo 'exit 7' >"$3/bin/pip"; chmod +x "$3/bin/pip"; fi
  : >"$CUT_LOG"
  exec sleep 30
fi
cp -rTn "$KEPT" "$3"
"""


def _kill_during_venv_creation(tree, script: str, cut: str) -> None:
    proc = tree.start(script, start_new_session=True, CUT=cut)
    _wait_for(Path(tree.env["CUT_LOG"]).exists)
    os.killpg(proc.pid, signal.SIGKILL)
    proc.communicate()


@pytest.mark.parametrize("cut", ["early", "late"])
@pytest.mark.parametrize("script", START_SCRIPTS)
def test_a_venv_whose_creation_was_killed_is_made_again(tree, script, cut):
    tmp = tree.log.parent
    shutil.move(tree.server / ".venv", tmp / "venv")
    _exe(tmp / "stubbin" / "python3", _PYTHON3)
    tree.env |= {"KEPT": str(tmp / "venv"), "CUT_LOG": str(tmp / "cut")}
    _kill_during_venv_creation(tree, script, cut)

    for _ in range(2):  # repaired, then left alone
        rc, text = tree.run(script)
        assert rc == 0, text
        assert "SERVING" in text
        assert tree.events() == ["start", "end"]


def test_a_venv_without_pip_that_no_start_made_gets_pip_and_loses_nothing(tree):
    tmp = tree.log.parent
    shutil.copytree(tree.server / ".venv", tmp / "venv")
    (tree.venv_bin / "pip").unlink()
    (tree.venv_bin / "mine").write_text("kept")
    _exe(tmp / "stubbin" / "python3", _PYTHON3)
    tree.env |= {"KEPT": str(tmp / "venv"), "CUT_LOG": str(tmp / "cut")}
    _kill_during_venv_creation(tree, "start_server.sh", "early")  # not emptied after this either

    rc, text = tree.run("start_server.sh")
    assert rc == 0, text
    assert (tree.venv_bin / "mine").read_text() == "kept"


@pytest.mark.parametrize("script", START_SCRIPTS)
def test_a_missing_venv_is_created(tree, script):
    kept = tree.log.parent / "venv"
    shutil.move(tree.server / ".venv", kept)
    _exe(tree.log.parent / "stubbin" / "python3", _PYTHON3)

    rc, text = tree.run(script, KEPT=str(kept))
    assert rc == 0, text
    assert tree.events() == ["start", "end"]
    assert not (tree.server / ".venv" / ".creating").exists()


def test_nothing_is_left_in_the_server_tree_but_the_stamp(tree):
    before = {p.relative_to(tree.server) for p in tree.server.rglob("*")}
    assert tree.run("start_server.sh")[0] == 0
    after = {p.relative_to(tree.server) for p in tree.server.rglob("*")}
    assert after - before == {Path(".venv/.install-stamp")}
