"""GAL-F0080 U2: a server can stop accepting work and can say what is unfinished.

`falkorchat/inflight.py` counts requests, MCP jobs and sweeps; `FALKORCHAT_DRAIN_FILE` turns
on the drain and the two `/health` fields (`docs/plans/dev-environment-switch.md` §3.5). A
count that stays up makes every later stop ask; one that drops early loses work silently, so
both directions are asserted, work held open included.

Offline: fake services. The cases that need a real uvicorn or FalkorDB are in
`test_inflight_server.py`.
"""

from __future__ import annotations

import asyncio
import logging
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi import APIRouter
from fastapi.testclient import TestClient
from mcp.server.fastmcp import FastMCP

from falkorchat import app as app_mod
from falkorchat import config, inflight
from falkorchat import mcp as mcp_mod
from falkorchat.app import create_app
from falkorchat.config import CallContext

CTX = lambda: CallContext(ws="test", actor="u1")  # noqa: E731
IDLE = {"requests": 0, "mcpJobs": 0, "sweep": 0}
POST = ("/threads/t1/messages", {"text": "hello"})


def counts(**up: int) -> dict[str, int]:
    return {**IDLE, **up}


def wait_until(condition, seconds: float = 10) -> None:
    limit = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < limit, "not within the limit"
        time.sleep(0.005)


class Held:
    """Work that runs until released; stands for a model call or a slow query."""

    def __init__(self, error: Exception | None = None):
        self.entered = threading.Semaphore(0)
        self.release = threading.Event()
        self.error = error

    def __call__(self, *_args, **_kwargs):
        self.entered.release()
        assert self.release.wait(20), "never released"
        if self.error:
            raise self.error

    def wait_entered(self, times: int = 1) -> None:
        for _ in range(times):
            assert self.entered.acquire(timeout=10), "the work never started"


class HeldTrigger(Held):
    maybe_trigger = Held.__call__


class Services:
    """What the app touches at startup, on `/health`, on a post and on a sweep."""

    def __init__(self):
        self.reachable = True
        self.ping_error = None
        self.posted = 0
        self.on_post = lambda: None
        self.on_sweep = lambda: None

    def ensure_actor(self, ctx):
        pass

    def ping(self, ctx):
        if self.ping_error:
            raise self.ping_error
        return self.reachable

    def list_channels(self, ctx, *, limit):
        return []

    def post_message(self, ctx, *, thread_id, text, **_):
        self.posted += 1
        self.on_post()
        return {"msgId": "m1", "threadId": thread_id, "text": text, "role": "member"}

    def sweep_due_workflow_runs(self, ctx, *, limit):
        self.on_sweep()


@pytest.fixture()
def work(monkeypatch):
    """Fresh counters: a thread left by an earlier test cannot move them."""
    fresh = inflight.InFlight()
    monkeypatch.setattr(inflight, "work", fresh)
    return fresh


@pytest.fixture()
def drain_file(tmp_path):
    return tmp_path / "state" / "drain"  # its directory need not exist


@pytest.fixture()
def services():
    return Services()


@pytest.fixture()
def client(work, services, drain_file):
    """`client(...)` builds the app; `drain_file` is on unless overridden."""
    opened = []

    def build(**kwargs) -> TestClient:
        kwargs = {"drain_file": str(drain_file), "mount_mcp": False, **kwargs}
        c = TestClient(create_app(services, context_provider=CTX, **kwargs),
                       raise_server_exceptions=False)
        opened.append(c)
        return c.__enter__()

    yield build
    for c in opened:
        c.__exit__(None, None, None)


def start_drain(drain_file) -> None:
    drain_file.parent.mkdir(exist_ok=True)
    drain_file.touch()


# ── the counters ────────────────────────────────────────────────────────────────────


def test_nothing_is_in_flight_at_first():
    assert inflight.InFlight().snapshot() == IDLE


@pytest.mark.parametrize("kind", sorted(IDLE))
def test_tracked_work_counts_while_it_runs(kind):
    work = inflight.InFlight()
    with work.track(kind), work.track(kind):
        assert work.snapshot() == counts(**{kind: 2})
    assert work.snapshot() == IDLE


@pytest.mark.parametrize("error", [ValueError, asyncio.CancelledError, KeyboardInterrupt])
def test_tracked_work_that_fails_leaves_no_count(error):
    work = inflight.InFlight()
    with pytest.raises(error), work.track("requests"):
        raise error
    assert work.snapshot() == IDLE


class Yielding(dict):
    """Lets another thread run between a read of a count and whatever is done with it. The GIL
    alone hides a missing lock most of the time, not always."""

    def __getitem__(self, kind):
        count = super().__getitem__(kind)
        time.sleep(1e-6)
        return count


@pytest.fixture()
def contended():
    work = inflight.InFlight()
    work._counts = Yielding(work._counts)
    return work


def test_concurrent_work_neither_leaks_nor_loses_a_count(contended):
    def all_at_once(step):
        with ThreadPoolExecutor(8) as pool:
            for done in [pool.submit(lambda: [step("mcpJobs") for _ in range(250)])
                         for _ in range(8)]:
                done.result()

    all_at_once(contended.enter)
    assert contended.snapshot() == counts(mcpJobs=2000)
    all_at_once(contended.leave)
    assert contended.snapshot() == IDLE


def test_a_snapshot_never_misses_work_handed_from_one_kind_to_another(contended):
    """A request schedules its MCP job, then ends. Reading the job count before and the
    request count after would show an idle server: the work a stop would lose."""
    stop = threading.Event()

    def hand_over():
        contended.enter("requests")
        while not stop.is_set():
            contended.enter("mcpJobs")
            contended.leave("requests")
            contended.enter("requests")
            contended.leave("mcpJobs")

    thread = threading.Thread(target=hand_over, daemon=True)
    thread.start()
    wait_until(lambda: contended.snapshot() != IDLE)
    try:
        assert all(sum(contended.snapshot().values()) for _ in range(5000))
    finally:
        stop.set()
        thread.join()


# ── requests ────────────────────────────────────────────────────────────────────────


def test_health_shows_an_idle_server(client):
    r = client().get("/health")
    assert (r.status_code, r.json()) == (
        200, {"status": "ok", "inFlight": IDLE, "draining": False})


def test_a_write_request_counts_until_its_handler_returns(client, services):
    services.on_post = held = Held()
    c = client()
    with ThreadPoolExecutor() as pool:
        post = pool.submit(c.post, POST[0], json=POST[1])
        held.wait_entered()
        assert c.get("/health").json()["inFlight"] == counts(requests=1)
        held.release.set()
        assert post.result().status_code == 201
    wait_until(lambda: c.get("/health").json()["inFlight"] == IDLE)


def test_a_request_counts_until_its_background_work_ends(client, services):
    """The reply is a background task: the caller already has its 201."""
    trigger = HeldTrigger()
    c = client(trigger=trigger)
    with ThreadPoolExecutor() as pool:
        post = pool.submit(c.post, POST[0], json=POST[1])
        trigger.wait_entered()
        assert services.posted == 1
        assert c.get("/health").json()["inFlight"] == counts(requests=1)
        trigger.release.set()
        assert post.result().status_code == 201
    wait_until(lambda: c.get("/health").json()["inFlight"] == IDLE)


def test_concurrent_requests_that_end_well_or_badly_all_leave_the_count(client, services):
    held = Held()
    outcome = iter([None, RuntimeError("boom")] * 5)
    pick = threading.Lock()

    def on_post():
        with pick:
            error = next(outcome)
        held()
        if error:
            raise error

    services.on_post = on_post
    c = client()
    with ThreadPoolExecutor(10) as pool:
        posts = [pool.submit(c.post, POST[0], json=POST[1]) for _ in range(10)]
        held.wait_entered(10)
        assert c.get("/health").json()["inFlight"] == counts(requests=10)
        held.release.set()
        assert sorted(p.result().status_code for p in posts) == [201] * 5 + [500] * 5
    wait_until(lambda: c.get("/health").json()["inFlight"] == IDLE)


def test_a_cancelled_request_leaves_the_count(work, drain_file):
    """uvicorn cancels what is still open when its graceful shutdown limit passes."""
    async def never_ends(scope, receive, send):
        await asyncio.Event().wait()

    async def scenario():
        middleware = inflight.InFlightMiddleware(never_ends, inflight.Drain(drain_file))
        task = asyncio.create_task(
            middleware({"type": "http", "method": "POST"}, None, None))
        await asyncio.sleep(0)
        assert work.snapshot() == counts(requests=1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):  # passed on, or uvicorn would wait
            await task
        assert work.snapshot() == IDLE

    asyncio.run(scenario())


@pytest.mark.parametrize("method, up", [
    ("GET", 0), ("HEAD", 0), ("OPTIONS", 0),
    ("POST", 1), ("PUT", 1), ("PATCH", 1), ("DELETE", 1),
])
def test_only_a_request_that_is_not_a_read_counts(work, drain_file, method, up):
    """An MCP client keeps a GET event stream open for as long as it lives: counted, no
    server with a client would ever be idle."""
    seen = []

    async def app(scope, receive, send):
        seen.append(work.snapshot())

    asyncio.run(inflight.InFlightMiddleware(app, inflight.Drain(drain_file))(
        {"type": "http", "method": method}, None, None))
    assert seen == [counts(requests=up)]


def test_a_scope_that_is_not_a_request_passes_through(work, drain_file):
    start_drain(drain_file)
    seen = []

    async def app(scope, receive, send):
        seen.append((scope["type"], work.snapshot()))

    asyncio.run(inflight.InFlightMiddleware(app, inflight.Drain(drain_file))(
        {"type": "lifespan"}, None, None))
    assert seen == [("lifespan", IDLE)]


# ── MCP jobs ────────────────────────────────────────────────────────────────────────


def test_an_mcp_job_counts_for_its_whole_life(client):
    held = Held()
    c = client()
    mcp_mod._default_schedule(held, "arg")
    held.wait_entered()
    assert c.get("/health").json()["inFlight"] == counts(mcpJobs=1)
    held.release.set()
    wait_until(lambda: c.get("/health").json()["inFlight"] == IDLE)


def test_an_mcp_job_counts_before_its_thread_first_runs(work, monkeypatch):
    """Between the call that scheduled it and its first step, nothing else holds a count."""
    class NotYetRunning(threading.Thread):
        def start(self):
            pass

    monkeypatch.setattr(mcp_mod.threading, "Thread", NotYetRunning)
    mcp_mod._default_schedule(lambda: None)
    assert work.snapshot() == counts(mcpJobs=1)


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_concurrent_mcp_jobs_that_end_well_or_badly_all_leave_the_count(work):
    before = set(threading.enumerate())
    jobs = [Held(error=RuntimeError("boom") if n % 2 else None) for n in range(20)]
    for job in jobs:
        mcp_mod._default_schedule(job)
    for job in jobs:
        job.wait_entered()
    assert work.snapshot() == counts(mcpJobs=20)
    for job in jobs[:5]:
        job.release.set()
    wait_until(lambda: work.snapshot() == counts(mcpJobs=15))
    for job in jobs:
        job.release.set()
    wait_until(lambda: work.snapshot() == IDLE)
    for thread in set(threading.enumerate()) - before:
        thread.join(5)  # so that their errors are reported to this test, which expects them


def test_an_mcp_job_whose_thread_cannot_start_leaves_no_count(work, monkeypatch):
    class Failing(threading.Thread):
        def start(self):
            raise RuntimeError("can't start new thread")

    monkeypatch.setattr(mcp_mod.threading, "Thread", Failing)
    mcp_mod._default_schedule(lambda: None)
    assert work.snapshot() == IDLE


def async_tools(server: FastMCP) -> list[str]:
    return [tool.name for tool in server._tool_manager.list_tools() if tool.is_async]


def test_no_registered_tool_is_async():
    """An abandoned call is counted only because its tool, once started, holds the event loop
    until it returns. An `async` tool lets go of it at its first `await`, and would run on
    uncounted: `/health` would call the server idle, and a stop would cut the tool off."""
    assert mcp_mod.mcp._tool_manager.list_tools()
    assert async_tools(mcp_mod.mcp) == []


def test_the_check_above_sees_an_async_tool():
    server = FastMCP("planted")

    @server.tool()
    def blocks() -> str:
        return ""

    @server.tool()
    async def lets_go() -> str:
        return ""

    assert async_tools(server) == ["lets_go"]


# ── the sweep ───────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("error", [None, RuntimeError("boom")])
def test_a_sweep_counts_while_it_runs(client, services, error):
    services.on_sweep = held = Held(error=error)
    c = client(sweep_interval_s=0.01)
    held.wait_entered()
    assert c.get("/health").json()["inFlight"] == counts(sweep=1)
    services.on_sweep = lambda: None
    held.release.set()
    wait_until(lambda: c.get("/health").json()["inFlight"] == IDLE)


def test_a_waiting_sweep_loop_does_not_count(client, work):
    client(sweep_interval_s=3600)
    time.sleep(0.05)
    assert work.snapshot() == IDLE


# ── the drain ───────────────────────────────────────────────────────────────────────


def refusal(drain_file) -> dict[str, str]:
    """True during a stop and with a leftover file. Its reader may be an agent, which must
    neither remove the file nor undo the owner's stop."""
    return {
        "error": "ServerDraining",
        "detail": f"This server accepts no new work while the file {drain_file} exists. "
                  "Nothing was done for this request. Either the environment is being "
                  "stopped, or the file is a leftover, which `dev-env start` clears. Do not "
                  "run that command unasked: during a stop it waits, and then starts "
                  "everything again. Tell the person you work for.",
    }


def drain_warnings(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records
            if (r.name, r.levelno) == ("falkorchat.inflight", logging.WARNING)]


def test_while_draining_only_reads_are_served_and_removing_the_file_restores_it(
    client, services, drain_file,
):
    c = client()
    assert c.post(POST[0], json=POST[1]).status_code == 201

    start_drain(drain_file)
    refused = c.post(POST[0], json=POST[1])
    assert (refused.status_code, refused.json()) == (503, refusal(drain_file))
    assert refused.headers["content-type"] == "application/json"
    assert c.delete("/documents/d1").status_code == 503
    assert services.posted == 1
    assert c.get("/channels").status_code == 200
    assert c.get("/health").json() == {"status": "ok", "inFlight": IDLE, "draining": True}

    drain_file.unlink()
    assert c.post(POST[0], json=POST[1]).status_code == 201
    assert services.posted == 2
    assert c.get("/health").json()["draining"] is False


def test_a_started_request_ends_normally_during_a_drain(client, services, drain_file):
    services.on_post = held = Held()
    c = client()
    with ThreadPoolExecutor() as pool:
        post = pool.submit(c.post, POST[0], json=POST[1])
        held.wait_entered()
        start_drain(drain_file)
        assert c.post(POST[0], json=POST[1]).status_code == 503
        assert c.get("/health").json() == {
            "status": "ok", "inFlight": counts(requests=1), "draining": True}
        held.release.set()
        assert post.result().status_code == 201
    wait_until(lambda: c.get("/health").json()["inFlight"] == IDLE)


def test_the_sweep_pauses_while_draining_and_resumes_after(client, services, drain_file):
    swept = []
    services.on_sweep = lambda: swept.append(1)
    c = client(sweep_interval_s=0.01)
    wait_until(lambda: swept)

    start_drain(drain_file)
    wait_until(lambda: c.get("/health").json() == {
        "status": "ok", "inFlight": IDLE, "draining": True})
    before = len(swept)
    time.sleep(0.2)  # some 20 ticks
    assert len(swept) == before

    drain_file.unlink()
    wait_until(lambda: len(swept) > before)


def test_the_first_refusal_of_each_drain_logs_one_warning(client, drain_file, caplog):
    c = client()
    c.post(POST[0], json=POST[1])
    start_drain(drain_file)
    c.get("/health")
    assert drain_warnings(caplog) == []  # nothing refused yet

    for _ in range(3):
        assert c.post(POST[0], json=POST[1]).status_code == 503
    assert drain_warnings(caplog) == [
        f"Refusing new work: the drain file {drain_file} exists. If no `dev-env stop` is "
        "running, the file is a leftover, which `dev-env start` clears; during a stop it waits, "
        "and then starts everything again."]

    # Gone and back with no request in between, as on a server that nobody uses.
    drain_file.unlink()
    time.sleep(0.02)  # past the resolution of a file's time
    start_drain(drain_file)
    for _ in range(3):
        assert c.post(POST[0], json=POST[1]).status_code == 503
    assert len(drain_warnings(caplog)) == 2


def test_a_file_that_goes_away_during_a_refusal_is_not_reported(
    client, drain_file, monkeypatch, caplog,
):
    monkeypatch.setattr(inflight.Drain, "active", lambda self: True)
    assert client().post(POST[0], json=POST[1]).status_code == 503
    assert drain_warnings(caplog) == []


def _drain_seen_at(monkeypatch, work, moments):
    """Record what is counted at each look at the drain file."""
    looked = inflight.Drain.active

    def active(self):
        moments.append(work.snapshot())
        return looked(self)

    monkeypatch.setattr(inflight.Drain, "active", active)


def test_a_request_is_counted_before_it_looks_for_the_drain(work, drain_file, monkeypatch):
    """The other order leaves a gap: "not draining" is read, the drain starts, `/health`
    says draining and idle, and the request starts after all."""
    moments = []
    _drain_seen_at(monkeypatch, work, moments)

    async def app(scope, receive, send):
        pass

    asyncio.run(inflight.InFlightMiddleware(app, inflight.Drain(drain_file))(
        {"type": "http", "method": "POST"}, None, None))
    assert moments == [counts(requests=1)]


def test_a_sweep_is_counted_before_it_looks_for_the_drain(work, client, monkeypatch):
    moments = []
    _drain_seen_at(monkeypatch, work, moments)
    client(sweep_interval_s=0.01)
    wait_until(lambda: moments)
    assert moments[0] == counts(sweep=1)


def test_health_looks_for_the_drain_before_it_reads_the_counts(work, drain_file, monkeypatch):
    """`draining` true with a count read earlier could miss work accepted in between."""
    def active(self):
        work.enter("requests")
        return True

    monkeypatch.setattr(inflight.Drain, "active", active)
    assert inflight.Drain(drain_file).health_fields() == {
        "inFlight": counts(requests=1), "draining": True}


def test_a_refused_request_is_not_unfinished_while_its_answer_is_sent(work, drain_file):
    start_drain(drain_file)
    seen = []

    async def send(message):
        seen.append((message.get("status"), work.snapshot()))

    async def app(scope, receive, send):
        raise AssertionError("reached the app")

    asyncio.run(inflight.InFlightMiddleware(app, inflight.Drain(drain_file))(
        {"type": "http", "method": "POST"}, None, send))
    assert seen[0] == (503, IDLE)


# ── /health without a database ──────────────────────────────────────────────────────


NO_DATABASE = pytest.mark.parametrize("ping_error", [
    ConnectionError("no database"), None], ids=["ping raises", "ping is false"])


@NO_DATABASE
@pytest.mark.parametrize("dev_surface", [True, False])
def test_without_a_database_the_503_carries_both_fields(client, services, drain_file,
                                                        dev_surface, ping_error):
    c = client(dev_surface=dev_surface)
    services.reachable, services.ping_error = False, ping_error
    held = Held()
    mcp_mod._default_schedule(held)
    start_drain(drain_file)
    r = c.get("/health")
    held.release.set()
    assert (r.status_code, r.json()) == (503, {
        "detail": "FalkorDB unreachable", "inFlight": counts(mcpJobs=1), "draining": True})


# ── switched off ────────────────────────────────────────────────────────────────────


@NO_DATABASE
@pytest.mark.parametrize("dev_surface", [True, False])
def test_unset_health_is_byte_for_byte_what_it_was(client, services, dev_surface, ping_error):
    c = client(drain_file=None, dev_surface=dev_surface)
    r = c.get("/health")
    assert (r.status_code, r.content) == (200, b'{"status":"ok"}')
    assert dict(r.headers) == {"content-length": "15", "content-type": "application/json"}
    services.reachable, services.ping_error = False, ping_error
    r = c.get("/health")
    assert (r.status_code, r.content) == (503, b'{"detail":"FalkorDB unreachable"}')
    assert dict(r.headers) == {"content-length": "33", "content-type": "application/json"}


def test_unset_there_is_no_middleware():
    app = create_app(Services(), context_provider=CTX, mount_mcp=False)
    assert app.user_middleware == []


def test_the_middleware_is_the_outermost(drain_file):
    app = create_app(Services(), context_provider=CTX, drain_file=str(drain_file))
    assert [m.cls for m in app.user_middleware] == [
        inflight.InFlightMiddleware, app_mod._McpPathAlias]


@pytest.mark.parametrize("value, expected", [
    (None, None), ("", None), ("/tmp/x/drain", "/tmp/x/drain")])
def test_the_variable_names_the_file(value, expected):
    env = {k: v for k, v in os.environ.items() if k != "FALKORCHAT_DRAIN_FILE"}
    if value is not None:
        env["FALKORCHAT_DRAIN_FILE"] = value
    out = subprocess.run(
        [sys.executable, "-c", "from falkorchat import config; print(repr(config.DRAIN_FILE))"],
        env=env, capture_output=True, text=True, timeout=30, check=True)
    assert out.stdout.strip() == repr(expected)


@pytest.mark.parametrize("enable_agent, workflow", [(False, False), (True, False), (True, True)])
def test_every_shape_of_the_served_app_gets_the_file(monkeypatch, enable_agent, workflow):
    seen = {}
    monkeypatch.setattr(app_mod, "create_app", lambda *a, **kw: seen.update(kw))
    monkeypatch.setattr(config, "ENABLE_AGENT", enable_agent)
    monkeypatch.setattr(config, "WORKFLOW_ENABLED", workflow)
    monkeypatch.setattr(config, "DRAIN_FILE", "/x/drain")
    app_mod._build_default_app()
    assert seen["drain_file"] == "/x/drain"


def test_the_storefront_does_not_drain_and_says_so(monkeypatch, caplog, drain_file):
    """Its turns run on an executor that nothing here counts: the fields would call a
    server idle that is in the middle of a reply."""
    monkeypatch.setattr(app_mod, "Storefront", lambda *a, **kw: object())
    monkeypatch.setattr(app_mod.storefront_api, "build_storefront_router",
                        lambda shop, spend: APIRouter())
    app = create_app(Services(), context_provider=CTX, dev_surface=False, storefront=True,
                     drain_file=str(drain_file))
    assert app.user_middleware == []
    assert "FALKORCHAT_DRAIN_FILE is ignored" in caplog.text
    health = next(r for r in app.routes if getattr(r, "path", None) == "/health")
    assert health.endpoint().body == b'{"status":"ok"}'
