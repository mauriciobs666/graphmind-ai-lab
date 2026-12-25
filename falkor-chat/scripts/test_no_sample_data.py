#!/usr/bin/env python3
"""test_no_sample_data.py — proof that starting falkor-chat loads no sample data, on a real
server (GAL-F0080, AC-4 of docs/requirements/dev-environment-switch.md).

Usage: ./scripts/test_no_sample_data.py [--controls]
  --controls  also break the scratch copy on purpose and require the cases to go red.
Exit: 0 PASS · 1 a case failed · 2 refused before launching anything.

What runs: the real start scripts and server code, from copies in a scratch tree, against a
throwaway FalkorDB container and a stand-in model on spare ports. The venv is this
repository's, only read.

What keeps the live services out of reach (as in test_machine_model_overlay.sh):
  - the scripts and the server find their paths from their own location, so copies run copies;
  - in the scratch tree, start_falkordb.sh only records its call and fails, and pip only
    records its call;
  - every script runs with a built environment: a scratch HOME (so this machine's model
    overlay and providers file are never read), DOCKER_HOST on a dead socket, a proxy on a
    closed port for every host but 127.0.0.1, throwaway FalkorDB names, spare ports;
  - a live port, a reachable Docker or a missing stub is refused, and each refusal is shown.
"""

from __future__ import annotations

import contextlib
import http.client
import http.server
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]  # .../falkor-chat
VENV_BIN = REPO / "server" / ".venv" / "bin"
IMAGE = os.environ.get("FALKORDB_IMAGE", "falkordb/falkordb:v4.18.11")
LIVE_PORTS = {3000, 6379, 6390, 8000, 8200, 8300}
DEAD_DOCKER = "unix:///nonexistent.sock"
REPLY = "This is the stand-in model."


class Refused(Exception):
    pass


class Failed(Exception):
    pass


class HttpError(Failed):
    def __init__(self, message: str, status: int):
        super().__init__(message)
        self.status = status


def check(actual, expected, what: str) -> None:
    if actual != expected:
        raise Failed(f"{what}: {actual!r}, expected {expected!r}")


def wait_for(probe, seconds: float, what: str):
    limit = time.monotonic() + seconds
    while time.monotonic() < limit:
        value = probe()
        if value:
            return value
        time.sleep(0.2)
    raise Failed(f"{what}: not within {seconds:.0f}s")


# ── the stand-in model ──────────────────────────────────────────────────────────────

class StandIn(http.server.BaseHTTPRequestHandler):
    """Posts one reply through `post_message` when a step offers it, else says nothing."""

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path.endswith("/embeddings"):
            answer = {"data": [{"embedding": [0.1] * 1024}]}
        else:
            message = {"role": "assistant", "content": "done"}
            tools = [t["function"]["name"] for t in body.get("tools") or []]
            if "post_message" in tools and body["messages"][-1]["role"] != "tool":
                message["tool_calls"] = [{"id": "c1", "type": "function", "function": {
                    "name": "post_message", "arguments": json.dumps({"text": REPLY})}}]
            answer = {"choices": [{"message": message}]}
        data = json.dumps(answer).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


# ── the scratch world ───────────────────────────────────────────────────────────────

def exe(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)


class World:
    def __init__(self, work: Path):
        self.work = work
        self.tree = work / "falkor-chat"
        self.container = f"no-sample-data-proof-{os.getpid()}"
        held = [socket.socket() for _ in range(5)]
        for s in held:
            s.bind(("127.0.0.1", 0))
        ports = [s.getsockname()[1] for s in held]
        for s in held:
            s.close()
        self.port, self.db_port, self.dead_db_port, self.model_port, self.closed_port = ports
        self.docker_host = DEAD_DOCKER
        self.build_tree()
        self.falkordb_stub = (self.tree / "scripts/start_falkordb.sh").read_text()

    def build_tree(self) -> None:
        shutil.rmtree(self.tree, ignore_errors=True)
        skip = shutil.ignore_patterns("__pycache__")
        for part in ("scripts", "config", "web", "server/falkorchat"):
            shutil.copytree(REPO / part, self.tree / part, ignore=skip)
        shutil.copy2(REPO / "server/pyproject.toml", self.tree / "server")
        for tool in ("python", "uvicorn"):
            exe(self.tree / "server/.venv/bin" / tool,
                f'#!/bin/sh\nexport PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="{self.tree}/server"\n'
                f'exec "{VENV_BIN / tool}" "$@"\n')
        exe(self.tree / "server/.venv/bin/pip", f'#!/bin/sh\necho pip >>"{self.work}/pip"\n')
        exe(self.tree / "scripts/start_falkordb.sh",
            f'#!/bin/sh\necho "$*" >>"{self.work}/start_falkordb"\nexit 1\n')
        home = self.work / "home/.config/opencode"
        home.mkdir(parents=True, exist_ok=True)
        (home / "opencode.local.json").write_text(json.dumps({"provider": {"lmstudio": {
            "npm": "@ai-sdk/openai-compatible",
            "options": {"baseURL": f"http://127.0.0.1:{self.model_port}", "apiKey": "x"}}}}))

    def env(self, ws: str, **extra: str) -> dict[str, str]:
        proxy = f"http://127.0.0.1:{self.closed_port}"
        return {"PATH": os.environ["PATH"], "HOME": str(self.work / "home"),
                "LANG": "C.UTF-8", "DOCKER_HOST": self.docker_host,
                "http_proxy": proxy, "https_proxy": proxy, "no_proxy": "127.0.0.1,localhost",
                "FALKORDB_PORT": str(self.db_port), "FALKORDB_WEB_PORT": str(self.closed_port),
                "FALKORDB_CONTAINER_NAME": self.container, "FALKORDB_VOLUME": self.container,
                "FALKORCHAT_WS_ID": ws, **extra}

    def preflight(self) -> None:
        for port in (self.port, self.db_port, self.dead_db_port, self.model_port,
                     self.closed_port):
            if port in LIVE_PORTS:
                raise Refused(f"port {port} belongs to a live service")
        if (self.tree / "scripts/start_falkordb.sh").read_text() != self.falkordb_stub:
            raise Refused("the scratch start_falkordb.sh is not the stub")
        if subprocess.run(["docker", "ps"], env=self.env("x"), capture_output=True).returncode == 0:
            raise Refused("Docker is reachable from the scripts' environment")

    def show_refusals(self) -> None:
        """Each planted live value must be refused, or the run stops here."""
        def must_refuse(what: str) -> None:
            try:
                self.preflight()
            except Refused as exc:
                print(f"preflight refuses: {exc}")
                return
            raise Refused(f"the preflight does not refuse {what}")

        self.preflight()  # first: the refusals below need a setup that passes
        for name in ("port", "db_port", "dead_db_port"):
            kept = getattr(self, name)
            for live in sorted(LIVE_PORTS):
                setattr(self, name, live)
                must_refuse(f"{name}={live}")
            setattr(self, name, kept)
        self.docker_host = subprocess.run(
            ["docker", "context", "inspect", "--format", "{{.Endpoints.docker.Host}}"],
            capture_output=True, text=True, check=True).stdout.strip()
        must_refuse("a reachable Docker")
        self.docker_host = DEAD_DOCKER
        stub = self.tree / "scripts/start_falkordb.sh"
        shutil.copy2(REPO / "scripts/start_falkordb.sh", stub)
        must_refuse("the real start_falkordb.sh")
        exe(stub, self.falkordb_stub)
        self.preflight()

    # ── the store ───────────────────────────────────────────────────────────────────

    def redis(self, *args: str) -> str:
        return subprocess.run(["redis-cli", "-p", str(self.db_port), "--raw", *args],
                              capture_output=True, text=True, timeout=30).stdout

    def value(self, graph: str, query: str, write: bool = False) -> str:
        """The one value a query returns."""
        out = self.redis("GRAPH.QUERY" if write else "GRAPH.RO_QUERY", graph, query)
        lines = out.splitlines()
        if len(lines) < 3:
            raise Failed(f"{graph}: {query}: {out!r}")
        return lines[1]

    def sample_data(self, ws: str) -> dict[str, str]:
        """What this workspace holds of the sample data."""
        return {
            "channels": self.value(f"ws:{ws}", "MATCH (c:Channel) RETURN collect(c.channelId)"),
            "threads": self.value(f"ws:{ws}", "MATCH (t:Thread) RETURN collect(t.threadId)"),
            "workflows": self.value(
                f"ws:{ws}", "MATCH (d:WorkflowDefSnapshot) WITH d ORDER BY d.key DESC "
                            "RETURN collect(d.key)"),
        }

    # ── the server ──────────────────────────────────────────────────────────────────

    def status(self, method: str, path: str, body: dict | None = None) -> int:
        try:
            self.http(method, path, body)
        except HttpError as exc:
            return exc.status
        return 200

    def http(self, method: str, path: str, body: dict | None = None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            conn.request(method, path, json.dumps(body) if body is not None else None,
                         {"Content-Type": "application/json"})
            response = conn.getresponse()
            text = response.read()
            if response.status >= 400:
                raise HttpError(f"{method} {path}: {response.status} {text[:300]!r}",
                                response.status)
            is_json = "json" in response.getheader("Content-Type", "")
            return json.loads(text) if is_json else text
        finally:
            conn.close()

    def healthy(self) -> bool:
        with contextlib.suppress(OSError, Failed, http.client.HTTPException):
            self.http("GET", "/health")
            return True
        return False

    @contextlib.contextmanager
    def server(self, script: str, ws: str, **env: str):
        """Run a start script until its server answers; stop its whole process group after."""
        self.preflight()
        if self.healthy():
            raise Failed(f"port {self.port} answers before the start")
        log = self.work / "server.log"
        with log.open("w") as out:
            proc = subprocess.Popen(
                ["bash", str(self.tree / "scripts" / script)], env=self.env(ws, **env),
                cwd=self.tree,
                stdin=subprocess.DEVNULL, stdout=out, stderr=out, start_new_session=True)
        try:
            wait_for(lambda: self.healthy() or proc.poll() is not None, 90, f"{script} to serve")
            if proc.poll() is not None:
                raise Failed(f"{script} ended with {proc.returncode}")
            yield
        except Failed:
            print("      --- end of the server log")
            for line in log.read_text().splitlines()[-15:]:
                print(f"      | {line}")
            raise
        finally:
            self.stop_group(proc)

    def stop_group(self, proc: subprocess.Popen) -> None:
        for sig, seconds in ((signal.SIGTERM, 8), (signal.SIGKILL, 5)):
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, sig)
            limit = time.monotonic() + seconds
            while time.monotonic() < limit:
                proc.poll()  # reaps the leader
                try:
                    os.killpg(proc.pid, 0)
                except ProcessLookupError:
                    return
                time.sleep(0.1)
        raise Failed("the server's process group is still alive")

    def run_script(self, script: str, ws: str) -> None:
        self.preflight()
        out = subprocess.run(["bash", str(self.tree / "scripts" / script), ws],
                             env=self.env("wrong-workspace"), capture_output=True, text=True,
                             timeout=60)
        if out.returncode:
            raise Failed(f"{script} {ws}: {out.returncode} {out.stdout[-500:]}{out.stderr[-500:]}")


# ── the cases ───────────────────────────────────────────────────────────────────────

ONLY_TRIAGE = {"channels": "[]", "threads": "[]", "workflows": "[triage]"}
EXAMPLE_RUN = {"defKey": "access-request", "version": "v1"}
NOTHING = {"channels": "[]", "threads": "[]", "workflows": "[]"}


def check_ready(w: World, example_here: bool) -> None:
    report = w.http("GET", "/workspaces/any/readiness")
    check((report["state"], report["ready"]), ("ready", True), f"ready, with {report['defs']}")
    check([(d["key"], d["optional"], d["snapshotPresent"], d["problems"])
           for d in report["defs"]],
          [("triage", False, True, []), ("access-request", True, example_here, [])], "defs")


def check_mention_is_answered(w: World) -> None:
    """In a channel created now, with nobody added to it."""
    channel = w.http("POST", "/channels", {"name": "new"})["channelId"]
    thread = w.http("POST", f"/channels/{channel}/threads", {"title": "new"})["threadId"]
    w.http("POST", f"/threads/{thread}/messages",
           {"text": "@assistant hello", "mentions": ["assistant"]})
    runs = wait_for(lambda: w.http("GET", f"/threads/{thread}/workflow-runs"), 20,
                    "the mention to start a run")
    check([(r["defKey"], r["defVersion"]) for r in runs], [("triage", "v1")], "the run")
    wait_for(lambda: REPLY in json.dumps(w.http("GET", f"/threads/{thread}/messages")), 20,
             "the agent's reply")


def case_start_server(w: World) -> None:
    """The arguments of the start command: no reload."""
    args = f"--port {w.port} --timeout-graceful-shutdown 10"
    with w.server("start_server.sh", "a", UVICORN_ARGS=args):
        check(w.sample_data("a"), ONLY_TRIAGE, "ws:a")
        check(w.value("reference", "MATCH (d:WorkflowDef) RETURN collect(d.key)"),
              "[triage]", "reference")
        check(w.value("ws:a", "MATCH (u:User), (g:Agent) RETURN u.userId + '/' + g.agentId"),
              "u1/assistant", "the user and the agent")
        check_ready(w, example_here=False)
        check(w.status("GET", "/readiness-text.js"), 200, "the page's panel text")
        check(w.status("POST", "/workflow-runs", EXAMPLE_RUN), 404, "starting the example")
        check_mention_is_answered(w)


def case_load_and_restart(w: World) -> None:
    w.run_script("load_sample_data.sh", "a")
    loaded = w.sample_data("a")
    check("demo-general" in loaded["channels"], True, "demo channel loaded")
    check("demo-welcome" in loaded["threads"], True, "demo thread loaded")
    check(loaded["workflows"], "[triage, access-request]", "workflows")

    w.value("ws:a", "MATCH (c:Channel {channelId: 'demo-general'})-[:HAS_THREAD]->(t) "
                    "DETACH DELETE c, t RETURN 1", write=True)
    with w.server("start_server.sh", "a", UVICORN_ARGS=f"--port {w.port}"):
        after = w.sample_data("a")
        check("demo-general" in after["channels"], False, "a removed channel came back")
        check("demo-welcome" in after["threads"], False, "a removed thread came back")
        check_ready(w, example_here=True)
        check(w.status("POST", "/workflow-runs", EXAMPLE_RUN), 200, "starting the example")


def case_other_workspace(w: World) -> None:
    """Started as by hand, with --reload, while `reference` holds the example for ws:a."""
    check(w.value("reference", "MATCH (d:WorkflowDef) WITH d ORDER BY d.key DESC "
                               "RETURN collect(d.key)"),
          "[triage, access-request]", "reference, before")
    with w.server("start_server.sh", "b", UVICORN_ARGS=f"--reload --port {w.port}"):
        check(w.sample_data("b"), ONLY_TRIAGE, "ws:b")
        check_ready(w, example_here=False)
        check_mention_is_answered(w)


def case_agent_team(w: World) -> None:
    with w.server("start_agent_team.sh", "c", AGENT_TEAM_PORT=str(w.port)):
        check(w.sample_data("c"), NOTHING, "ws:c")
        report = w.http("GET", "/workspaces/any/readiness")
        check((report["state"], report["ready"]), ("workflow-engine-off", False),
              "the readiness of a server without the workflow engine")


def case_one_install(w: World) -> None:
    """Four starts so far, two scripts, one venv."""
    check((w.work / "pip").read_text().splitlines(), ["pip"], "pip runs")


def case_dead_database(w: World) -> None:
    for script in ("start_server.sh", "start_agent_team.sh"):
        calls = w.work / "start_falkordb"
        calls.unlink(missing_ok=True)
        w.preflight()
        out = subprocess.run(["bash", str(w.tree / "scripts" / script)], timeout=60,
                             env=w.env("d", FALKORDB_PORT=str(w.dead_db_port),
                                       UVICORN_ARGS=f"--port {w.port}"),
                             capture_output=True, text=True)
        check(out.returncode != 0, True, f"{script} without a database must fail")
        check(calls.read_text(), "-d\n", f"{script}: calls to start_falkordb.sh")
    check("ws:d" in w.redis("GRAPH.LIST"), False, "ws:d created")


CASES = [
    ("empty workspace, start_server.sh", case_start_server),
    ("load by hand, remove the channel, restart", case_load_and_restart),
    ("another workspace has the sample", case_other_workspace),
    ("empty workspace, start_agent_team.sh", case_agent_team),
    ("one install for all these starts", case_one_install),
    ("dead database: nothing real is started", case_dead_database),
]

# (what is broken, file, exact text, replacement, the case that must go red)
CONTROLS = [
    ("the demo seed runs in full", "scripts/start_server.sh",
     'seed_demo.sh" --agent-only', 'seed_demo.sh"', case_start_server),
    ("the workflow seed runs in full", "scripts/start_server.sh",
     'seed_workflows.sh" --only triage', 'seed_workflows.sh"', case_start_server),
    ("a restart loads the sample again", "scripts/start_server.sh",
     'seed_demo.sh" --agent-only', 'seed_demo.sh"', case_load_and_restart),
    ("absent is read from reference", "server/falkorchat/services.py",
     "if optional and not snap_present:", "if optional and not def_present:",
     case_other_workspace),
]


def run_case(w: World, title: str, case) -> str | None:
    print(f"[{title}]")
    try:
        case(w)
    except Failed as exc:
        print(f"      FAIL: {exc}")
        return str(exc)
    print("      ok")
    return None


def run_controls(w: World) -> bool:
    ok = True
    for title, name, old, new, case in CONTROLS:
        w.redis("FLUSHALL")
        w.build_tree()
        if case is case_other_workspace:  # it follows a load into ws:a
            w.run_script("load_sample_data.sh", "a")
        path = w.tree / name
        text = path.read_text()
        if text.count(old) != 1:
            raise Refused(f"control: {old!r} is not in {name} exactly once")
        path.write_text(text.replace(old, new))
        if run_case(w, f"control: {title}", case) is None:
            print("      FAIL: this control should have gone red")
            ok = False
        else:
            print("      red, as it must be")
    return ok


def live_container() -> str:
    out = subprocess.run(["docker", "inspect", "falkordb-dev", "--format",
                          "{{.Id}} {{.State.StartedAt}}"], capture_output=True, text=True)
    return out.stdout.strip() or "absent"


def main(argv: list[str]) -> int:
    if argv not in ([], ["--controls"]):
        print(__doc__, file=sys.stderr)
        return 0 if argv in (["-h"], ["--help"]) else 2
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    work = Path(tempfile.mkdtemp(prefix="no-sample-data-"))
    world = None
    try:
        for tool in ("docker", "redis-cli", "flock"):
            if not shutil.which(tool):
                raise Refused(f"{tool} is not installed")
        if not (VENV_BIN / "uvicorn").exists():
            raise Refused(f"no server venv at {VENV_BIN}")
        world = World(work)
        world.show_refusals()
        before = live_container()
        started = subprocess.run(
            ["docker", "run", "--rm", "-d", "--pull", "never", "--name", world.container,
             "--label", "falkor-chat-test=no-sample-data", "--memory", "1g",
             "-p", f"127.0.0.1:{world.db_port}:6379", IMAGE], capture_output=True, text=True)
        if started.returncode:
            raise Refused(f"the throwaway FalkorDB did not start: {started.stderr}")
        wait_for(lambda: world.redis("PING").strip() == "PONG", 60, "the throwaway FalkorDB")
        model = http.server.ThreadingHTTPServer(("127.0.0.1", world.model_port), StandIn)
        threading.Thread(target=model.serve_forever, daemon=True).start()

        ok = all([run_case(world, title, case) is None for title, case in CASES])
        if ok and argv:
            ok = run_controls(world)
        if live_container() != before:
            print("FAIL: falkordb-dev changed")
            ok = False
        print("PASS" if ok else "FAIL")
        return 0 if ok else 1
    except Refused as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    finally:
        if world is not None:  # by our own unique name; --rm drops the rest
            subprocess.run(["docker", "rm", "-f", world.container], capture_output=True)
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
