"""AC-1 and AC-5 latency, measured end to end against the real dashboard process (plan 6, D7).

Re-runnable:   .venv/bin/python tests/e2e/measure_latency.py --out FILE

It starts two THROWAWAY FalkorDB containers of its own (never `falkordb-dev`, `ccg-falkordb` or
any existing container) and the real `python -m dashboard` on a free loopback port, pointed at
them, with a scratch repo root and a scratch graph key:

* AC-1: a ledger file in the scratch repo gets a paused unit with a question; `coordgraph sync`
  puts it in the scratch graph; the clock starts when the sync returns (the change has reached
  the graph) and stops when `/api/state` lists the question under Waiting.
* AC-5: container B plays `falkordb-dev`. `docker pause` (the hang path), then unpause, then
  `docker stop` (a true stop): the clock starts when the docker command returns and stops when
  `/api/state` reports the service unhealthy (and, after the unpause, healthy again).

Two numbers per scenario go to the file: `api_s`, the time until `/api/state` shows it, and
`displayed_s`, which adds the page's own poll interval and render time (`model.POLL_S` + 1 s):
what a browser left open can show at worst. Both budgets are asserted under 60 s; the exit
status is 1 when any is not. Only processes and containers this script started are stopped.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
import uuid
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT.parent
sys.path.insert(0, str(ROOT))

from dashboard.identity_ro import WILIB_REL, import_pinned_wilib  # noqa: E402
from dashboard.model import POLL_S  # noqa: E402
from tests.live.waiting_env import EphemeralFalkorDB, free_port  # noqa: E402

BUDGET_S = 60.0
RENDER_S = 1.0
QUESTION = "latency probe: which port?"
LEDGER = "a/docs/plans/x-coordination.md"
HEAD = "| Unit | Owner | Status | Needs | Deliverable |\n|---|---|---|---|---|\n"


def ledger_text(paused: bool) -> str:
    rows = "| U1 | coder | **queued** | none | first |\n"
    if paused:
        rows += f'| U2 | coder | **paused** | none | ⏸ "{QUESTION}" — relayed 2026-12-20 |\n'
    return "# L\n\n> **Status:** active · **Owner:** `teco` · **Tracks:** —\n\n" + HEAD + rows


# -- pure helpers (unit-tested offline) --------------------------------------------------------
def area(state: Mapping, area_id: str) -> Mapping:
    return next(a for a in state["areas"] if a["id"] == area_id)


def has_question(state: Mapping) -> bool:
    return any(
        f["kind"] == "question" and QUESTION in json.dumps(f)
        for f in area(state, "waiting")["findings"]
    )


def is_unhealthy(state: Mapping, source: str) -> bool:
    return any(
        f["kind"] == "service-unhealthy" and f["source"] == source
        for f in area(state, "health")["findings"]
    )


def is_complete(state: Mapping) -> bool:
    """Every source has reported once, and the scratch coordination graph is readable."""
    return not any(a["notices"] for a in state["areas"])


def displayed_s(api_s: float) -> float:
    """Worst a browser left open can show: the poll that just missed it, plus a render."""
    return api_s + POLL_S + RENDER_S


def poll_until(
    fetch: Callable[[], Mapping],
    predicate: Callable[[Mapping], bool],
    t0: float,
    *,
    limit_s: float = 120.0,
    interval_s: float = 1.0,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> float | None:
    """Seconds from `t0` until `predicate(fetch())` is true; None after `limit_s`."""
    while clock() - t0 <= limit_s:
        try:
            state = fetch()
        except OSError:
            state = None
        if state is not None and predicate(state):
            return clock() - t0
        sleep(interval_s)
    return None


def judge(timings: Mapping[str, float | None], budget_s: float = BUDGET_S) -> dict[str, dict]:
    """One verdict row per scenario; a scenario that never showed is a failure."""
    out: dict[str, dict] = {}
    for name, api_s in timings.items():
        shown = None if api_s is None else displayed_s(api_s)
        out[name] = {
            "api_s": None if api_s is None else round(api_s, 2),
            "displayed_s": None if shown is None else round(shown, 2),
            "budget_s": budget_s,
            "pass": shown is not None and shown < budget_s,
        }
    return out


# -- the real run ------------------------------------------------------------------------------
def fetch_state(port: int) -> Mapping:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state", timeout=5) as resp:
        return json.load(resp)


@contextlib.contextmanager
def scoped_env(values: Mapping[str, str]) -> Iterator[None]:
    saved = {k: os.environ.get(k) for k in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for key, old in saved.items():
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old


def make_scratch_repo(base: Path) -> Path:
    """A git repo with the work-items registry, one ledger and a symlink to the pinned wilib."""
    root = base / "repo"
    root.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    pinned = REPO / WILIB_REL
    link = root / WILIB_REL
    link.parent.mkdir(parents=True)
    link.symlink_to(pinned, target_is_directory=True)
    import_pinned_wilib(pinned)
    from wilib import alloc, project  # noqa: PLC0415 - after the pinned import

    project.init(root, "GAL", ["a", "repo"])
    alloc.new(root, "I", title="one")
    cfg_path = root / ".work-items" / "project.json"
    cfg = json.loads(cfg_path.read_text())
    cfg["legacy_paths"] = {"*/docs/BACKLOG.md": "$1"}
    cfg_path.write_text(json.dumps(cfg))
    (root / LEDGER).parent.mkdir(parents=True)
    (root / LEDGER).write_text(ledger_text(paused=False))
    (root / ".mcp.json").write_text("{}")  # the cypher probe reports invalid-config: irrelevant
    return root


def coordgraph_sync(
    root: Path, db: EphemeralFalkorDB, key: str, state_dir: Path, *args: str
) -> None:
    from coordgraph.cli import main  # noqa: PLC0415

    env = {
        "COORDGRAPH_REPO_ROOT": str(root),
        "COORDGRAPH_FALKORDB_HOST": db.host,
        "COORDGRAPH_FALKORDB_PORT": str(db.port),
        "COORDGRAPH_EPHEMERAL_PORT": str(db.port),
        "COORDGRAPH_KEY": key,
        "COORDGRAPH_STATE_DIR": str(state_dir),
    }
    with scoped_env(env):
        rc = main(list(args))
    if rc != 0:
        raise RuntimeError(f"coordgraph {' '.join(args)} exited {rc}")


def start_dashboard(port: int, root: Path, coord: EphemeralFalkorDB, key: str,
                    dev: EphemeralFalkorDB) -> subprocess.Popen:  # fmt: skip
    dead = free_port()
    env = {  # built from scratch: nothing inherited, least of all COORDGRAPH_*
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": os.environ.get("HOME", "/"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "DASHBOARD_BIND": "127.0.0.1",
        "DASHBOARD_PORT": str(port),
        "DASHBOARD_REPO_ROOT": str(root),
        "DASHBOARD_COORD_HOST": coord.host,
        "DASHBOARD_COORD_PORT": str(coord.port),
        "DASHBOARD_COORD_KEY": key,
        "DASHBOARD_FALKORDB_DEV_HOST": dev.host,
        "DASHBOARD_FALKORDB_DEV_PORT": str(dev.port),
        "DASHBOARD_CCG_PORT": str(dead),
        "DASHBOARD_FALKOR_CHAT_URL": f"http://127.0.0.1:{dead}",
    }
    return subprocess.Popen(
        [sys.executable, "-m", "dashboard"], env=env, cwd="/", stderr=subprocess.DEVNULL
    )


def docker(*args: str, name: str) -> None:
    """Only ever aimed at a container this script started (`name` is its unique name)."""
    subprocess.run(["docker", *args, name], check=True, capture_output=True, text=True)


def measure(out: Path) -> dict:
    timings: dict[str, float | None] = {}
    with tempfile.TemporaryDirectory(prefix="dashboard-e2e-") as tmp_name:
        tmp = Path(tmp_name)
        root = make_scratch_repo(tmp)
        key = f"e2e-{uuid.uuid4().hex[:8]}"
        with EphemeralFalkorDB() as coord, EphemeralFalkorDB() as dev:
            coordgraph_sync(root, coord, key, tmp / "state", "bootstrap")
            coordgraph_sync(root, coord, key, tmp / "state", "sync", "--all")
            port = free_port()
            proc = start_dashboard(port, root, coord, key, dev)
            fetch = lambda: fetch_state(port)  # noqa: E731
            try:
                ready = poll_until(
                    fetch,
                    lambda s: is_complete(s)
                    and not has_question(s)
                    and not is_unhealthy(s, "falkordb-dev"),
                    time.monotonic(),
                    limit_s=90,
                )
                if ready is None:
                    raise RuntimeError("the dashboard never showed a complete clean baseline")

                # AC-1: a graph change (file edit + sync), timed from the sync's return
                (root / LEDGER).write_text(ledger_text(paused=True))
                coordgraph_sync(root, coord, key, tmp / "state", "sync", "--all")
                timings["AC-1 waiting question reaches the page"] = poll_until(
                    fetch, has_question, time.monotonic()
                )

                # AC-5: a hung service, its recovery, and a true stop
                docker("pause", name=dev.name)
                timings["AC-5 falkordb-dev paused (hang) reported unhealthy"] = poll_until(
                    fetch, lambda s: is_unhealthy(s, "falkordb-dev"), time.monotonic()
                )
                docker("unpause", name=dev.name)
                timings["AC-5 falkordb-dev unpaused reported healthy again"] = poll_until(
                    fetch, lambda s: not is_unhealthy(s, "falkordb-dev"), time.monotonic()
                )
                docker("stop", "-t", "1", name=dev.name)
                timings["AC-5 falkordb-dev stopped reported unhealthy"] = poll_until(
                    fetch, lambda s: is_unhealthy(s, "falkordb-dev"), time.monotonic()
                )
            finally:
                proc.send_signal(signal.SIGTERM)  # the one process this script started
                try:
                    proc.wait(20)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
    report = {
        "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "cycle_s": 15,
        "poll_s": POLL_S,
        "render_s": RENDER_S,
        "results": judge(timings),
    }
    out.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, type=Path, help="file the timings are written to")
    args = ap.parse_args(argv)
    if shutil.which("docker") is None:
        print("measure_latency: docker not found", file=sys.stderr)
        return 2
    report = measure(args.out)
    for name, row in report["results"].items():
        print(f"{'PASS' if row['pass'] else 'FAIL'}  {name}: {row['api_s']} s to the API, "
              f"{row['displayed_s']} s displayed (budget {row['budget_s']:g})")  # fmt: skip
    return 0 if all(r["pass"] for r in report["results"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
