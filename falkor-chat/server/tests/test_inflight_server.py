"""GAL-F0080 U2, on a real uvicorn: MCP calls and event streams, clients that go away, runs
resumed from before the server started, and the shutdown. The rest is in `test_inflight.py`.
"""

from __future__ import annotations

import contextlib
import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time

import pytest
import uvicorn
from test_inflight import (
    CTX,
    IDLE,
    POST,
    Held,
    HeldTrigger,
    counts,
    refusal,
    start_drain,
    wait_until,
)
from test_inflight import Services as FakeServices

from falkorchat import inflight
from falkorchat import mcp as mcp_mod
from falkorchat.app import create_app
from falkorchat.executor import WorkflowExecutor
from falkorchat.repository import Repository
from falkorchat.services import Services
from falkorchat.trigger import WorkflowTrigger

MCP_HEADERS = {"Content-Type": "application/json",
               "Accept": "application/json, text/event-stream"}


class Caller:
    """Plain HTTP and just enough MCP, so that a test decides when a connection closes."""

    def __init__(self, port: int):
        self.port = port
        self.session: dict[str, str] = {}

    def open(self, method: str, path: str, body=None, headers=None) -> http.client.HTTPConnection:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=15)
        conn.request(method, path, None if body is None else json.dumps(body),
                     {"Content-Type": "application/json", **(headers or {})})
        return conn

    def send(self, method: str, path: str, body=None, headers=None) -> tuple[int, bytes, dict]:
        conn = self.open(method, path, body, headers)
        try:
            r = conn.getresponse()
            return r.status, r.read(), dict(r.getheaders())
        finally:
            conn.close()

    def health(self) -> dict:
        return json.loads(self.send("GET", "/health")[1])

    def in_flight(self) -> dict:
        return self.health()["inFlight"]

    def mcp(self, method: str, params: dict | None = None, notify: bool = False):
        body = {"jsonrpc": "2.0", "method": method, "params": params or {}}
        if not notify:
            body["id"] = 1
        return self.send("POST", "/mcp", body, {**MCP_HEADERS, **self.session})

    def connect_mcp(self) -> None:
        status, _, headers = self.mcp("initialize", {
            "protocolVersion": "2025-06-18", "capabilities": {},
            "clientInfo": {"name": "test", "version": "1"}})
        assert status == 200
        self.session = {"mcp-session-id": headers["mcp-session-id"]}
        assert self.mcp("notifications/initialized", notify=True)[0] == 202

    def call_tool(self, name: str, **arguments):
        return self.mcp("tools/call", {"name": name, "arguments": arguments})

    @contextlib.contextmanager
    def event_stream(self):
        """The long GET that every MCP client keeps open."""
        conn = self.open("GET", "/mcp", headers={**MCP_HEADERS, **self.session})
        try:
            r = conn.getresponse()
            assert (r.status, r.getheader("content-type")) == (200, "text/event-stream")
            yield r
        finally:
            conn.close()


@pytest.fixture()
def work(monkeypatch):
    fresh = inflight.InFlight()
    monkeypatch.setattr(inflight, "work", fresh)
    return fresh


@pytest.fixture()
def drain_file(tmp_path):
    return tmp_path / "state" / "drain"


@pytest.fixture()
def serve(work, drain_file, monkeypatch):
    """Serve an app on a spare port, in a thread."""
    running = []

    def start(services, **kwargs) -> Caller:
        # FastMCP's session manager runs once per instance.
        monkeypatch.setattr(mcp_mod.mcp, "_session_manager", None)
        app = create_app(services, context_provider=CTX, drain_file=str(drain_file), **kwargs)
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning",
                                               timeout_graceful_shutdown=1))
        thread = threading.Thread(target=server.run, args=([sock],), daemon=True)
        thread.start()
        running.append((server, thread))
        wait_until(lambda: server.started or not thread.is_alive())
        assert server.started
        return Caller(sock.getsockname()[1])

    yield start
    for server, thread in running:
        server.should_exit = True
        thread.join(15)
        assert not thread.is_alive()


# ── MCP ─────────────────────────────────────────────────────────────────────────────


def test_a_reply_asked_for_over_mcp_counts_until_it_is_written(serve):
    trigger = HeldTrigger()
    caller = serve(FakeServices(), trigger=trigger)
    caller.connect_mcp()
    status, body, _ = caller.call_tool("send_message", body="hi", re="t1")
    assert status == 200 and b'"isError":false' in body  # answered; the reply is not
    trigger.wait_entered()
    wait_until(lambda: caller.in_flight() == counts(mcpJobs=1))
    trigger.release.set()
    wait_until(lambda: caller.in_flight() == IDLE)


def test_an_mcp_client_that_only_listens_is_not_unfinished_work(serve, drain_file):
    services = FakeServices()
    caller = serve(services)
    caller.connect_mcp()
    with caller.event_stream():
        wait_until(lambda: caller.in_flight() == IDLE)  # a count ends just after its response
        start_drain(drain_file)
        for answer in (caller.call_tool("send_message", body="hi", re="t1"),
                       caller.call_tool("list_channels"),  # a read, but a POST
                       caller.send("DELETE", "/mcp", headers=caller.session)):
            assert (answer[0], json.loads(answer[1])) == (503, refusal(drain_file))
        assert caller.health() == {"status": "ok", "inFlight": IDLE, "draining": True}
        drain_file.unlink()
        assert caller.call_tool("send_message", body="hi", re="t1")[0] == 200
    assert services.posted == 1
    wait_until(lambda: caller.in_flight() == IDLE)


# ── clients that go away ────────────────────────────────────────────────────────────


@pytest.mark.parametrize("where", ["handler", "background work"])
def test_work_whose_client_went_away_counts_until_it_ends(serve, where):
    services, trigger = FakeServices(), HeldTrigger()
    if where == "handler":
        services.on_post = held = Held()
        trigger.release.set()
    else:
        held = trigger
    caller = serve(services, trigger=trigger)
    clients = [caller.open("POST", *POST) for _ in range(5)]
    held.wait_entered(5)
    for conn in clients:
        conn.close()
    time.sleep(0.2)  # the server has seen the connections close
    assert caller.in_flight() == counts(requests=5)
    held.release.set()
    wait_until(lambda: caller.in_flight() == IDLE)


def test_a_client_that_goes_away_in_the_middle_of_its_request_leaves_no_count(serve):
    caller = serve(FakeServices())
    with socket.create_connection(("127.0.0.1", caller.port)) as sock:
        sock.sendall(b"POST /threads/t1/messages HTTP/1.1\r\nHost: x\r\n"
                     b"Content-Type: application/json\r\nContent-Length: 1000\r\n\r\n{")
        wait_until(lambda: caller.in_flight() == counts(requests=1))
    wait_until(lambda: caller.in_flight() == IDLE)


def test_a_tool_whose_client_went_away_runs_counted_and_leaves_no_count(serve, work):
    """The tool still runs, but its request ends at once. A tool runs on the event loop, so a
    `/health` already in its own thread could read the counts at any moment of it."""
    services, seen = FakeServices(), []

    def on_post():
        seen.append(work.snapshot()["requests"])
        time.sleep(0.03)  # the others queue up behind this one

    services.on_post = on_post
    caller = serve(services)
    caller.connect_mcp()
    for _ in range(4):
        for conn in [caller.open("POST", "/mcp", {
                "jsonrpc": "2.0", "id": n, "method": "tools/call", "params": {
                    "name": "send_message", "arguments": {"body": "hi", "re": "t1"}}},
                {**MCP_HEADERS, **caller.session}) for n in range(5)]:
            conn.close()
    wait_until(lambda: len(seen) == 20)
    assert 0 not in seen, seen
    wait_until(lambda: caller.in_flight() == IDLE)


# ── runs from before the server started ─────────────────────────────────────────────


class Judge(Held):
    """The model that decides whether a parked run may go on."""

    def __call__(self, *args, **kwargs):
        super().__call__()
        return {"decision": True, "rationale": "yes"}


def _engine(repo, judge):
    services = Services(repo)
    services.set_executor(WorkflowExecutor(services, repo, llm=None, guard_judge=judge))
    return services


@pytest.fixture()
def parked(wf_repo):
    """A run that an earlier server left waiting in a thread, due for the sweep at once."""
    earlier = _engine(wf_repo, lambda *a, **kw: {"decision": False, "rationale": "no"})
    ctx = CTX()
    earlier.ensure_actor(ctx)
    channel = earlier.create_channel(ctx, name="c")
    thread = earlier.create_thread(ctx, channel_id=channel["channelId"], title="t")
    asked = earlier.post_message(ctx, thread_id=thread["threadId"], text="start")
    earlier.publish_workflow_def(
        ctx, key="parked", version="v1", name="parked", kind="conversation",
        steps=[{"key": "park", "type": "human", "start": True,
                "config": {"waitsForHuman": True, "waitForSeconds": 1}},
               {"key": "end", "type": "decision", "config": {}}],
        transitions=[
            {"from": "park", "to": "end", "on": "ok", "order": 0,
             "guard": {"kind": "llm", "text": "enough?"}},
            {"from": "park", "to": "end", "on": "timeout", "order": 1,
             "guard": {"kind": "cmp", "path": "ctx.timerFired", "op": "eq", "value": "park"}}])
    earlier.materialize_def(ctx, key="parked", version="v1")
    run = earlier.start_workflow_run(ctx, def_key="parked", version="v1",
                                     trigger_msg_id=asked["msgId"])
    assert run["status"] == "waiting"
    return wf_repo, thread["threadId"], run["runId"]


@pytest.mark.parametrize("way, kind", [
    ("mcp", "mcpJobs"), ("rest", "requests"), ("sweep", "sweep")])
def test_a_run_resumed_from_before_the_server_started_counts(serve, parked, way, kind):
    """A question to the database about runs started since the server did would miss it."""
    repo, thread_id, run_id = parked
    judge = Judge()
    services = _engine(repo, judge)
    caller = serve(
        services, trigger=WorkflowTrigger(services, agent_id="bot", def_key="", def_version=""),
        sweep_interval_s=0.05 if way == "sweep" else None)
    if way == "mcp":
        caller.connect_mcp()
        assert caller.call_tool("send_message", body="go on", re=thread_id)[0] == 200
    elif way == "rest":
        assert caller.send("POST", f"/threads/{thread_id}/messages",
                           {"text": "go on"})[0] == 201
    judge.wait_entered()
    wait_until(lambda: caller.in_flight() == counts(**{kind: 1}))
    assert services.get_workflow_run(CTX(), run_id=run_id)["status"] == "running"
    judge.release.set()
    wait_until(lambda: caller.in_flight() == IDLE)
    assert services.get_workflow_run(CTX(), run_id=run_id)["status"] == "done"


# ── the served app: the variable, and the shutdown ──────────────────────────────────


@pytest.fixture()
def served_app(conn, tmp_path, drain_file):
    """`uvicorn falkorchat.app:app` as the start scripts run it, with no model configured."""
    Services(Repository(conn)).ensure_actor(CTX())
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = {k: v for k, v in os.environ.items() if not k.startswith("FALKORCHAT_")}
    env |= {"HOME": str(tmp_path), "FALKORCHAT_WS_ID": "test", "FALKORCHAT_USER_ID": "u1",
            "FALKORCHAT_DRAIN_FILE": str(drain_file)}
    log = tmp_path / "server.log"
    with log.open("w") as out:
        proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "falkorchat.app:app", "--port", str(port),
             "--timeout-graceful-shutdown", str(SHUTDOWN_LIMIT)],
            env=env, stdout=out, stderr=out, start_new_session=True)
    caller = Caller(port)

    def ready():
        assert proc.poll() is None, log.read_text()
        with contextlib.suppress(OSError):
            return caller.send("GET", "/health")[0] == 200

    try:
        wait_until(ready, 30)
        yield proc, caller, log
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(10)


SHUTDOWN_LIMIT = 3


def test_the_served_app_drains(served_app, drain_file):
    _, caller, _ = served_app
    assert caller.health() == {"status": "ok", "inFlight": IDLE, "draining": False}
    start_drain(drain_file)
    assert caller.health() == {"status": "ok", "inFlight": IDLE, "draining": True}
    assert caller.send("POST", "/channels", {"name": "x"})[0] == 503
    assert caller.mcp("initialize")[0] == 503
    drain_file.unlink()
    assert caller.send("POST", "/channels", {"name": "x"})[0] == 201


def test_an_open_mcp_stream_does_not_hold_the_shutdown_past_its_limit(served_app, drain_file):
    proc, caller, log = served_app
    caller.connect_mcp()
    with caller.event_stream():
        start_drain(drain_file)
        wait_until(lambda: caller.in_flight() == IDLE)
        begun = time.monotonic()
        proc.send_signal(signal.SIGTERM)
        proc.wait(SHUTDOWN_LIMIT + 10)
        took = time.monotonic() - begun
    assert took < SHUTDOWN_LIMIT + 2, log.read_text()
    assert "Application shutdown complete" in log.read_text()


def test_a_request_that_never_ends_does_not_hold_the_shutdown_past_its_limit(served_app):
    """Here the limit itself does the work: uvicorn cancels the request."""
    proc, caller, log = served_app
    with socket.create_connection(("127.0.0.1", caller.port)) as sock:
        sock.sendall(b"POST /channels HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                     b"Content-Length: 1000\r\n\r\n{")
        wait_until(lambda: caller.in_flight() == counts(requests=1))
        begun = time.monotonic()
        proc.send_signal(signal.SIGTERM)
        proc.wait(SHUTDOWN_LIMIT + 10)
        took = time.monotonic() - begun
    assert SHUTDOWN_LIMIT - 1 < took < SHUTDOWN_LIMIT + 2, log.read_text()
    assert "Application shutdown complete" in log.read_text()
