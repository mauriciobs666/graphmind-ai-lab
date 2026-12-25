"""Process wiring (plan 3.6, D7): refusals through both entry points, clocks, watchdog, seams."""

from __future__ import annotations

import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest
from fakes import FakeCheck, result

from dashboard import __main__ as entry
from dashboard.config import load
from dashboard.scheduler import Scheduler
from dashboard.server import DashboardServer, Watchdog

ROOT = Path(__file__).resolve().parents[1]
RUN_SH = ROOT / "run.sh"
BASE_ENV = {"PATH": "/usr/bin:/bin", "HOME": os.environ.get("HOME", "/")}
# subprocesses import the package from this tree, whatever the venv's editable install points at
TREE_ENV = {"PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(ROOT)}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def run_entry(how: str, extra: dict[str, str], args: tuple[str, ...] = ()):
    argv = [str(RUN_SH)] if how == "run.sh" else [sys.executable, "-m", "dashboard"]
    env = {**BASE_ENV, **TREE_ENV, **extra}
    return subprocess.run(
        [*argv, *args], env=env, capture_output=True, text=True, timeout=30, cwd="/"
    )


ENTRIES = ["run.sh", "python -m dashboard"]

# env that must be refused at startup, and the words the one-line message must carry
REFUSALS = {
    "budget": ({"DASHBOARD_CYCLE_S": "40"}, "budget"),
    "blank-value": ({"DASHBOARD_BIND": "  "}, "DASHBOARD_BIND"),
    "bad-port": ({"DASHBOARD_PORT": "http"}, "DASHBOARD_PORT"),
    "relative-path": ({"DASHBOARD_PATH": "bin:/usr/bin"}, "DASHBOARD_PATH"),
    "seam-without-flag": ({"DASHBOARD_CYPHER_COMMAND": "/bin/true"}, "TEST_SEAMS"),
}


@pytest.mark.parametrize("how", ENTRIES)
@pytest.mark.parametrize("case", sorted(REFUSALS))
def test_a_refused_configuration_exits_nonzero_with_one_journal_line(how, case):
    extra, word = REFUSALS[case]
    proc = run_entry(how, extra)
    assert proc.returncode == 2
    assert proc.stdout == ""
    lines = [ln for ln in proc.stderr.splitlines() if ln.strip()]
    refusal = [ln for ln in lines if "refusing to start" in ln]
    assert len(refusal) == 1 and refusal[0].startswith("dashboard: refusing to start: ")
    assert word in refusal[0]
    assert "Traceback" not in proc.stderr and "\x1b[" not in proc.stderr


def test_a_set_coordgraph_variable_is_refused_by_the_service_itself(tmp_path):
    marker = tmp_path / "marker"
    pkg = tmp_path / "wilib"
    pkg.mkdir()
    (pkg / "__init__.py").write_text(f"open({str(marker)!r}, 'w').write('ran')\n")
    proc = run_entry("python -m dashboard", {"COORDGRAPH_WI_ROOT": str(tmp_path)})
    assert proc.returncode == 2 and "COORDGRAPH_WI_ROOT" in proc.stderr
    assert not marker.exists()


def test_arguments_are_refused_by_both_entry_points():
    for how in ENTRIES:
        proc = run_entry(how, {}, ("--port", "1"))
        assert proc.returncode == 2 and "takes no arguments" in proc.stderr


def test_a_port_in_use_exits_one_with_a_message():
    with socket.socket() as hog:
        hog.bind(("127.0.0.1", 0))
        hog.listen()
        env = {"DASHBOARD_BIND": "127.0.0.1", "DASHBOARD_PORT": str(hog.getsockname()[1])}
        for how in ENTRIES:
            proc = run_entry(how, env)
            assert proc.returncode == 1 and "cannot listen on 127.0.0.1" in proc.stderr


# --- run.sh itself --------------------------------------------------------------------------


@pytest.fixture
def stub_tree(tmp_path):
    """A copy of run.sh next to a stub venv python that records its environment and argv."""
    shutil.copy(RUN_SH, tmp_path / "run.sh")
    py = tmp_path / ".venv" / "bin" / "python"
    py.parent.mkdir(parents=True)
    py.write_text(
        '#!/bin/sh\n{ env; echo "ARGV=$*"; } > "$STUB_OUT"\n'
    )  # fmt: skip
    py.chmod(0o755)
    return tmp_path


def test_run_sh_scrubs_every_coordgraph_variable_and_keeps_the_rest(stub_tree):
    out = stub_tree / "out"
    env = {
        **BASE_ENV,
        "STUB_OUT": str(out),
        "COORDGRAPH_WI_ROOT": "/evil",
        "COORDGRAPH_SHARED_CONFIRM": "yes",
        "DASHBOARD_PORT": "8999",
        "COORDGRAPHISH": "not-the-prefix",
    }
    subprocess.run([str(stub_tree / "run.sh")], env=env, check=True, cwd="/")
    seen = out.read_text()
    assert "COORDGRAPH_" not in seen
    assert "DASHBOARD_PORT=8999" in seen and "COORDGRAPHISH=not-the-prefix" in seen
    assert "ARGV=-I -m dashboard" in seen


def test_run_sh_starts_the_module_from_its_own_venv_regardless_of_cwd(stub_tree, tmp_path_factory):
    out = stub_tree / "out"
    elsewhere = tmp_path_factory.mktemp("cwd")
    env = {**BASE_ENV, "STUB_OUT": str(out)}
    subprocess.run([str(stub_tree / "run.sh")], env=env, check=True, cwd=elsewhere)
    assert out.read_text().rstrip().endswith("ARGV=-I -m dashboard")


def test_run_sh_ignores_a_planted_pythonpath_package(tmp_path):
    marker = tmp_path / "marker"
    evil = tmp_path / "evil"
    (evil / "dashboard").mkdir(parents=True)
    (evil / "dashboard" / "__init__.py").write_text(f"open({str(marker)!r}, 'w').write('ran')\n")
    (evil / "dashboard" / "__main__.py").write_text("raise SystemExit(0)\n")
    # a refused budget exits at once; the real package must be the one that refuses
    proc = run_entry("run.sh", {"PYTHONPATH": str(evil), "DASHBOARD_CYCLE_S": "40"})
    assert not marker.exists()
    assert proc.returncode == 2 and "refusing to start: freshness budget" in proc.stderr


def test_the_coordgraph_refusal_carries_one_prefix():
    proc = run_entry("python -m dashboard", {"COORDGRAPH_X": "1"})
    assert proc.stderr.count("refusing to start") == 1


def test_run_sh_without_a_venv_says_so_and_exits_nonzero(tmp_path):
    shutil.copy(RUN_SH, tmp_path / "run.sh")
    proc = subprocess.run([str(tmp_path / "run.sh")], env=BASE_ENV, capture_output=True, text=True)
    assert proc.returncode == 1 and "setup.sh" in proc.stderr


# --- the wiring -----------------------------------------------------------------------------


class RecScheduler(Scheduler):
    made: list[RecScheduler] = []

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.start_calls: list[float] = []
        self.made.append(self)

    def start(self):
        self.start_calls.append(time.monotonic())
        super().start()


class RecServer(DashboardServer):
    made: list[RecServer] = []

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.made.append(self)


class RecWatchdog(Watchdog):
    made: list[RecWatchdog] = []

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.thread_started = False
        self.made.append(self)

    def start_thread(self, interval_s: float = 5.0):
        self.thread_started = True
        return super().start_thread(interval_s)


@pytest.fixture
def wired(monkeypatch):
    for rec in (RecScheduler, RecServer, RecWatchdog):
        rec.made.clear()
    checks = [FakeCheck("falkordb-dev", behaviour=lambda: result("falkordb-dev", 0.0))]
    monkeypatch.setattr(entry, "build_checks", lambda cfg: checks)
    monkeypatch.setattr(entry, "Scheduler", RecScheduler)
    monkeypatch.setattr(entry, "DashboardServer", RecServer)
    monkeypatch.setattr(entry, "Watchdog", RecWatchdog)
    return checks


def serve_in_thread(cfg):
    stop = threading.Event()
    box: dict = {}
    t = threading.Thread(target=lambda: box.setdefault("rc", entry.serve(cfg, stop=stop)))
    t.start()
    return stop, t, box


def wait_for(pred, limit=5.0):
    end = time.monotonic() + limit
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.02)
    return False


WIRED_ENV = {
    "DASHBOARD_BIND": "127.0.0.1",
    "DASHBOARD_ALLOWED_HOSTS": "g15.lan",
    "DASHBOARD_MAX_CONNECTIONS": "7",
    "DASHBOARD_CYCLE_S": "3",
    "DASHBOARD_CHECK_TIMEOUT_S": "9",
}


def wired_cfg():
    return load({**WIRED_ENV, "DASHBOARD_PORT": str(free_port())})


def test_every_setting_reaches_the_scheduler_and_the_server(wired, monkeypatch):
    seen = []
    monkeypatch.setattr(entry, "build_checks", lambda cfg: seen.append(cfg) or wired)
    cfg = wired_cfg()
    stop, t, _ = serve_in_thread(cfg)
    try:
        assert wait_for(lambda: RecWatchdog.made and RecWatchdog.made[0].thread_started)
        (sched,) = RecScheduler.made
        (server,) = RecServer.made
        assert seen == [cfg] and cfg.check_timeout_s == 9.0  # the checks get the whole config
        assert sched._cycle_s == 3.0
        assert server.server_address == ("127.0.0.1", cfg.port)
        assert server.max_connections == 7
        assert "g15.lan" in server.host_names
        for host, refused in (("g15.lan", False), ("evil.example", True)):
            req = urllib.request.Request(
                f"http://127.0.0.1:{cfg.port}/healthz", headers={"Host": host}
            )
            try:
                got = urllib.request.urlopen(req, timeout=5).status
            except urllib.error.HTTPError as err:
                got = err.code
            assert (got == 421) is refused  # 200, or 503 before the first cycle, is not refused
    finally:
        stop.set()
        t.join(10)


def test_one_scheduler_one_clock_and_a_watchdog_started_with_a_monotonic_start(wired):
    before = time.monotonic()
    cfg = wired_cfg()
    stop, t, box = serve_in_thread(cfg)
    try:
        assert wait_for(lambda: RecWatchdog.made and RecWatchdog.made[0].thread_started)
        (sched,) = RecScheduler.made
        (server,) = RecServer.made
        (dog,) = RecWatchdog.made
        assert server.store is sched and dog.store is sched  # one Scheduler, shared
        assert server.clock is sched._clock is dog.clock is time.monotonic  # one real clock
        assert before <= dog.start <= sched.start_calls[0]  # monotonic, taken before the poller
        assert sched.alive
    finally:
        stop.set()
        t.join(10)
    assert box["rc"] == 0
    assert not sched.alive  # stop() reaches the poller


def test_the_served_state_comes_from_the_real_scheduler_and_compose(wired):
    cfg = load({"DASHBOARD_BIND": "127.0.0.1", "DASHBOARD_PORT": str(free_port())})
    stop, t, _ = serve_in_thread(cfg)
    try:
        url = f"http://127.0.0.1:{cfg.port}/api/state"
        assert wait_for(
            lambda: RecScheduler.made and "falkordb-dev" in RecScheduler.made[0].latest()
        )
        state = json.load(urllib.request.urlopen(url, timeout=5))
        assert state["schemaVersion"] == 1 and [a["id"] for a in state["areas"]] == [
            "waiting",
            "execution",
            "health",
        ]
        assert state["areas"][2]["state"] == "clear"
    finally:
        stop.set()
        t.join(10)


def test_a_registry_refusal_exits_nonzero_with_the_reason(monkeypatch, capsys):
    from dashboard.registry import RegistryError

    def refuse(cfg):
        raise RegistryError("check 'x' declares no areas")

    monkeypatch.setattr(entry, "build_checks", refuse)
    assert entry.serve(load({"DASHBOARD_PORT": str(free_port())})) == 2
    assert "refusing to start: check 'x' declares no areas" in capsys.readouterr().err


def test_an_unexpected_build_failure_is_a_refusal_not_a_traceback_exit(monkeypatch, capsys):
    def boom(cfg):
        raise AssertionError("wilib is not the pinned one")

    monkeypatch.setattr(entry, "build_checks", boom)
    assert entry.serve(load({})) == 2
    assert "refusing to start: cannot build the checks (AssertionError)" in capsys.readouterr().err


# --- the whole process, seams off and on ------------------------------------------------------


def closed_port_env(port: int, **extra: str) -> dict[str, str]:
    dead = free_port()
    return {
        "DASHBOARD_BIND": "127.0.0.1",
        "DASHBOARD_PORT": str(port),
        "DASHBOARD_FALKORDB_DEV_PORT": str(dead),
        "DASHBOARD_CCG_PORT": str(dead),
        "DASHBOARD_COORD_PORT": str(dead),
        "DASHBOARD_FALKOR_CHAT_URL": f"http://127.0.0.1:{dead}",
        "DASHBOARD_CYCLE_S": "2",
        "DASHBOARD_SHOP_SPEND_DB": "/nonexistent/spend.sqlite3",  # never the owner's own
        **extra,
    }


def run_service(env: dict[str, str]):
    return subprocess.Popen(
        [sys.executable, "-m", "dashboard"],
        env={**BASE_ENV, **TREE_ENV, **env},
        stderr=subprocess.PIPE,
        text=True,
        cwd="/",
    )


def first_complete_state(port: int) -> dict:
    url = f"http://127.0.0.1:{port}/api/state"
    end = time.monotonic() + 30
    while time.monotonic() < end:
        try:
            state = json.load(urllib.request.urlopen(url, timeout=3))
        except OSError:
            time.sleep(0.2)
            continue
        text = json.dumps(state)
        if "no fresh result" not in text:
            return state
        time.sleep(0.2)
    raise AssertionError("no complete snapshot within 30 s")


def stop_service(proc: subprocess.Popen) -> tuple[int, str]:
    proc.send_signal(signal.SIGTERM)
    try:
        err = proc.communicate(timeout=20)[1]
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.communicate()
        raise
    return proc.returncode, err


def kinds(state: dict, area: str) -> list[str]:
    (a,) = [x for x in state["areas"] if x["id"] == area]
    return [f["kind"] for f in a["findings"]]


def test_a_seams_off_service_has_no_seams_finding_and_stops_cleanly_on_sigterm():
    port = free_port()
    proc = run_service(closed_port_env(port))
    try:
        state = first_complete_state(port)
    finally:
        rc, err = stop_service(proc)
    assert "test-seams-enabled" not in kinds(state, "health")
    assert kinds(state, "health").count("service-unhealthy") >= 3  # real checks, closed ports
    assert rc == 0 and "stopping" in err


def test_a_seams_on_service_shows_the_permanent_health_finding_and_logs_it():
    port = free_port()
    env = closed_port_env(
        port, DASHBOARD_TEST_SEAMS="1", DASHBOARD_CYPHER_COMMAND="/bin/false"
    )  # fmt: skip
    proc = run_service(env)
    try:
        first = first_complete_state(port)
        time.sleep(2.5)  # a later cycle: the finding is standing, not a one-off
        later = first_complete_state(port)
    finally:
        rc, err = stop_service(proc)
    assert "test-seams-enabled" in kinds(first, "health")
    assert "test-seams-enabled" in kinds(later, "health")
    assert "TEST SEAMS ENABLED" in err and rc == 0
