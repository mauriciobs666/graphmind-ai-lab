"""How long a cold start takes until the agents' server answers (docs/plans/dev-environment-switch.md 5).

    /usr/bin/python3 cold_start.py [--runs N] [--out FILE]

Times are from the call of `dev-env start`. Everything runs on throwaways: the sandbox of
`dev-env/tests/` with this checkout's real start scripts, containers and user units, refused if a name,
port or path is live. Two cases for each run:

  new    an empty data volume: the workspace, its indexes and its first data are created too
  again  the same volume, after its servers were stopped and its database container removed: what a
         start after a reboot does

The Python packages are installed beforehand. The database is nearly empty and the files are in the
page cache, so both figures are lower bounds for a start after a real reboot. One JSON line per
start, with the machine's load.
"""

import argparse
import hashlib
import http.client
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "dev-env"))

from tests.sandbox.test_real import RealSandbox, docker, live_containers  # noqa: E402
from tests.support import until  # noqa: E402


def answers(port):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        connection.request("GET", "/health")
        return connection.getresponse().status == 200
    except (OSError, http.client.HTTPException):
        return False
    finally:
        connection.close()


def load():
    text = Path("/proc/meminfo").read_text()
    available = next(int(ln.split()[1]) for ln in text.splitlines() if ln.startswith("MemAvailable"))
    return {"load1": round(os.getloadavg()[0], 1), "cpus": os.cpu_count(), "availableMb": available // 1024}


def start(box, case, run):
    before = load()
    began = time.monotonic()
    p = box.dev_env("start", "--json", wait=False)
    first = until(lambda: answers(box.cfg.agents_port) and time.monotonic() - began, 240, 0.1)
    out, err = p.communicate(timeout=300)
    whole = time.monotonic() - began
    services = {s["name"]: s["ready"] for s in json.loads(out)["services"]}
    return {"case": case, "run": run, "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "exit": p.returncode,
            "agentsServerS": round(first, 1) if first else None, "wholeStartS": round(whole, 1),
            "ready": services, "before": before, "after": load()}


def stop(box):
    """The throwaway only: its units, then its container, by the id behind its own name."""
    for unit in box.units():
        box.systemctl("stop", unit)
    for name in (box.cfg.db_container, box.cfg.ccg_container):
        cid = docker("inspect", "-f", "{{.Id}}", name)
        docker("exec", cid, "redis-cli", "SAVE", check=False)
        docker("rm", "-f", cid)
    until(lambda: not box.units(), 30)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--out")
    args = parser.parse_args()
    out = open(args.out, "a") if args.out else sys.stdout

    def write(line):
        print(json.dumps(line), file=out, flush=True)
    write({"script": Path(__file__).name, "sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           "docker": docker("version", "-f", "{{.Server.Version}}")})
    live, found = live_containers(), []
    for run in range(1, args.runs + 1):
        box = RealSandbox()
        try:
            for case in ("new", "again"):
                found.append(start(box, case, run))
                write(found[-1])
                stop(box)
        finally:
            box.close()
    for case in ("new", "again"):
        times = [f["agentsServerS"] for f in found if f["case"] == case]
        good = [t for t in times if t is not None]
        write({"summary": case, "runs": len(times), "answered": len(good), "min": min(good, default=None),
               "max": max(good, default=None)})
    write({"liveContainersUnchanged": live_containers() == live})
    return 0 if all(f["exit"] == 0 for f in found) else 1


sys.exit(main())
