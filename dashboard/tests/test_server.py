"""D5: the HTTP server, against a fake `ResultStore` and a fake `compose`, over real sockets."""

from __future__ import annotations

import json
import socket
import threading
import time
from collections.abc import Iterator, Mapping
from pathlib import Path

import pytest

from dashboard.model import REASON_CLASSES, Check, CheckResult, Snapshot
from dashboard.server import (
    DEFAULT_MAX_PER_IP,
    HEADER_TIMEOUT_S,
    REQUEST_TIMEOUT_S,
    SECURITY_HEADERS,
    DashboardServer,
    Watchdog,
    allowed_host_names,
    host_allowed,
)

NAMES = allowed_host_names(("g15.lan",), hostname="g15")
REQUIRED = {k.lower(): v for k, v in SECURITY_HEADERS}


# -- fakes ---------------------------------------------------------------------------------
class Clock:
    def __init__(self, now: float = 1000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


class FakeStore:
    def __init__(self, results: Mapping[str, CheckResult] | None = None, sources=("a",)) -> None:
        self.results = dict(results or {})
        self._sources = {s: _FakeCheck(s) for s in sources}

    def latest(self) -> Mapping[str, CheckResult]:
        return dict(self.results)

    def sources(self) -> Mapping[str, Check]:
        return self._sources  # type: ignore[return-value]


class _FakeCheck:
    areas = ("health",)
    depends_on = ()
    timeout_s = 12.0

    def __init__(self, source: str) -> None:
        self.source = source

    def run(self) -> CheckResult:  # pragma: no cover - never run here
        raise AssertionError


def result(source: str, at: float, unreadable: str | None = None) -> CheckResult:
    return CheckResult(source=source, observed_at=at, findings=(), unreadable=unreadable)  # type: ignore[arg-type]


def fake_compose(results, checks, now) -> Snapshot:
    """Mimics compose's age rule: oldest result (or a missing one) older than 45 s is stale."""
    ages = [now - results[s].observed_at if s in results else 999.0 for s in checks]
    age = max(ages, default=0.0)
    return {
        "schemaVersion": 1,
        "ageS": age,
        "stale": age > 45.0,
        "pollS": 10,
        "areas": [],
    }


WEB = {"index.html": "<!doctype html><title>t</title>", "app.js": "1;", "style.css": "a{}"}


@pytest.fixture
def web_dir(tmp_path: Path) -> Path:
    for name, text in WEB.items():
        (tmp_path / name).write_text(text)
    return tmp_path


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def store(clock: Clock) -> FakeStore:
    return FakeStore({"a": result("a", clock.now - 1)})


def _serve(store, web_dir, clock, **kw) -> DashboardServer:
    kw.setdefault("allowed_hosts", ("g15.lan",))
    srv = DashboardServer(
        ("127.0.0.1", 0), store, fake_compose, hostname="g15", web_dir=web_dir, clock=clock, **kw
    )
    threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    return srv


@pytest.fixture
def server(store, web_dir, clock) -> Iterator[DashboardServer]:
    srv = _serve(store, web_dir, clock)
    yield srv
    srv.shutdown()
    srv.server_close()


def connect(srv: DashboardServer, source: str | None = None, timeout: float = 5.0) -> socket.socket:
    s = socket.socket()
    s.settimeout(timeout)
    if source:
        s.bind((source, 0))
    s.connect(("127.0.0.1", srv.server_address[1]))
    return s


def read_response(s: socket.socket) -> tuple[int, dict[str, str], bytes]:
    data = b""
    while True:
        chunk = s.recv(65536)
        if not chunk:
            break
        data += chunk
    head, _, body = data.partition(b"\r\n\r\n")
    lines = head.decode("latin-1").split("\r\n")
    status = int(lines[0].split()[1])
    headers = {}
    for line in lines[1:]:
        k, _, v = line.partition(":")
        headers[k.strip().lower()] = v.strip()
    return status, headers, body


def raw(srv, request: bytes, source: str | None = None):
    s = connect(srv, source)
    try:
        s.sendall(request)
        return read_response(s)
    finally:
        s.close()


def get(srv, path="/", host="127.0.0.1", method="GET", source=None):
    req = f"{method} {path} HTTP/1.1\r\nHost: {host}\r\n\r\n".encode()
    return raw(srv, req, source)


def assert_headers(headers: dict[str, str]) -> None:
    for name, value in REQUIRED.items():
        assert headers.get(name) == value, name
    assert not any(h.startswith("access-control-") for h in headers)


# -- routes and headers --------------------------------------------------------------------
def test_state_is_the_composed_snapshot(server):
    status, headers, body = get(server, "/api/state")
    assert status == 200
    assert headers["content-type"] == "application/json"
    snap = json.loads(body)
    assert snap["schemaVersion"] == 1 and snap["stale"] is False
    assert_headers(headers)


def test_state_is_composed_per_request(server, store, clock):
    assert json.loads(get(server, "/api/state")[2])["stale"] is False
    clock.now += 100  # the poller is "dead": nothing re-stamps the result
    assert json.loads(get(server, "/api/state")[2])["stale"] is True


@pytest.mark.parametrize("path", ["/", "/static/app.js", "/static/style.css", "/api/state?x=1"])
def test_get_routes_answer_200_with_headers(server, path):
    status, headers, body = get(server, path)
    assert status == 200 and body
    assert_headers(headers)


def test_index_and_static_content(server):
    assert get(server, "/")[2] == WEB["index.html"].encode()
    status, headers, body = get(server, "/static/app.js")
    assert body == b"1;" and headers["content-type"].startswith("text/javascript")


def test_head_has_headers_and_length_but_no_body(server):
    status, headers, body = get(server, "/", method="HEAD")
    assert status == 200 and body == b""
    assert int(headers["content-length"]) == len(WEB["index.html"])
    assert_headers(headers)


@pytest.mark.parametrize(
    "path",
    [
        "/nope",
        "/static/missing.js",
        "/static/",
        "/static/../config.py",
        "/static/%2e%2e/model.py",
        "/static/.hidden",
        "/static/sub/app.js",
        "/static/app.py",
        "/api/state/x",
    ],
)
def test_unknown_or_unsafe_paths_are_404_with_headers(server, path):
    status, headers, _ = get(server, path)
    assert status == 404
    assert_headers(headers)


@pytest.mark.parametrize("method", ["POST", "PUT", "PATCH", "DELETE", "OPTIONS", "FOO"])
def test_non_get_head_is_405_with_headers_and_changes_nothing(server, store, method):
    before = store.latest()
    req = f"{method} /api/state HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 2\r\n\r\nhi".encode()
    status, headers, _ = raw(server, req)
    assert status == 405 and headers["allow"] == "GET, HEAD"
    assert_headers(headers)
    assert store.latest() == before


def test_malformed_request_line_answers_400_with_headers(server):
    status, headers, _ = raw(server, b"garbage\r\n\r\n")
    assert status == 400
    assert_headers(headers)


def test_every_response_closes_the_connection(server):
    s = connect(server)
    s.sendall(b"GET / HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: keep-alive\r\n\r\n")
    status, headers, _ = read_response(s)  # read_response returns only at EOF
    assert headers["connection"] == "close" and status == 200
    s.close()


def test_no_server_or_date_header_leaks_versions(server):
    headers = get(server, "/")[1]
    assert "server" not in headers


def test_handler_failure_is_500_with_headers_and_no_detail(store, web_dir, clock):
    def boom(*a):
        raise RuntimeError("secret /home/x/path")

    srv = DashboardServer(
        ("127.0.0.1", 0), store, boom, hostname="g15", web_dir=web_dir, clock=clock
    )
    threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    try:
        status, headers, body = get(srv, "/api/state")
        assert status == 500 and b"secret" not in body and b"/home" not in body
        assert_headers(headers)
    finally:
        srv.shutdown()
        srv.server_close()


# -- /healthz ------------------------------------------------------------------------------
def test_healthz_200_when_fresh_and_503_when_stale(server, clock):
    status, headers, body = get(server, "/healthz")
    assert status == 200 and json.loads(body) == {"status": "ok"}
    assert_headers(headers)
    clock.now += 60  # result is now 61 s old
    status, headers, body = get(server, "/healthz")
    assert status == 503 and json.loads(body) == {"status": "stale"}
    assert_headers(headers)


def test_healthz_boundary_follows_the_snapshot_stale_flag(server, clock):
    clock.now += 44  # age 45.0 exactly: not stale
    assert get(server, "/healthz")[0] == 200
    clock.now += 1.5  # 46.5 s
    assert get(server, "/healthz")[0] == 503


def test_healthz_503_when_a_source_has_no_result(store, web_dir, clock):
    srv = _serve(FakeStore({}, sources=("a",)), web_dir, clock)
    try:
        assert get(srv, "/healthz")[0] == 503
    finally:
        srv.shutdown()
        srv.server_close()


def test_healthz_is_host_checked(server):
    assert get(server, "/healthz", host="evil.example")[0] == 421


# -- Host check ----------------------------------------------------------------------------
@pytest.mark.parametrize(
    "host",
    [
        "127.0.0.1",
        "127.0.0.1:8300",
        "192.168.0.65:8300",
        "10.1.2.3",
        "localhost",
        "localhost:8300",
        "LOCALHOST",
        "LocalHost:8300",
        "g15",
        "g15:8300",
        "G15",
        "g15.local",
        "g15.local:8300",
        "g15.lan",
        "g15.lan:8300",
        "G15.LAN",
        "[::1]",
        "[::1]:8300",
        "[fe80::1]:8300",
        "[2001:db8::1]",
        "::1",
    ],
)
def test_host_accepted(host):
    assert host_allowed(host, NAMES), host


@pytest.mark.parametrize(
    "host",
    [
        None,
        "",
        " ",
        "127.0.0.1.evil.example",
        "localhost.evil.example",
        "evil.example:8300@127.0.0.1",
        "evil.example",
        "evil.example:8300",
        "localhost.",
        "localhost.:8300",
        "g15.",
        "g15.evil.example",
        "g15.local.evil.example",
        "127.0.0.1:",
        "127.0.0.1:abc",
        "127.0.0.1:99999",
        "127.0.0.1:0",
        "localhost:8300x",
        "127.0.0.1@evil.example",
        "evil.example/127.0.0.1",
        "1.2.3.4.5",
        "127.1.1",
        "[::1",
        "[::1]x",
        "[::1]:",
        "[::1]:abc",
        "[127.0.0.1]",
        "[evil.example]",
        " localhost",
        "localhost ",
        "a.lan",
        "g15.lan.evil.example",
        "10.0.0.1,evil.example",
    ],
)
def test_host_refused(host):
    assert not host_allowed(host, NAMES), host


def test_ip_literal_uses_ip_address_not_prefix():
    # a prefix/startswith rule would accept all of these
    for host in ("127.0.0.1.evil.example", "10.0.0.1.nip.io", "192.168.0.65.evil.example:8300"):
        assert not host_allowed(host, NAMES)


@pytest.mark.parametrize(
    "request_bytes",
    [
        b"GET /api/state HTTP/1.0\r\n\r\n",  # missing Host
        b"GET /api/state HTTP/1.1\r\n\r\n",
        b"GET /api/state HTTP/1.1\r\nHost: 127.0.0.1\r\nHost: 127.0.0.1\r\n\r\n",  # duplicate
        b"GET /api/state HTTP/1.1\r\nHost: 127.0.0.1\r\nHost: evil.example\r\n\r\n",
        b"GET /api/state HTTP/1.1\r\nHost: evil.example\r\nHost: 127.0.0.1\r\n\r\n",
        b"GET /api/state HTTP/1.1\r\nHost: \r\n\r\n",
    ],
)
def test_missing_empty_or_duplicate_host_is_421(server, request_bytes):
    status, headers, _ = raw(server, request_bytes)
    assert status == 421
    assert_headers(headers)


@pytest.mark.parametrize("path", ["/", "/api/state", "/healthz", "/static/app.js", "/nope"])
def test_foreign_host_is_421_on_every_route_with_headers(server, path):
    status, headers, body = get(server, path, host="127.0.0.1.evil.example")
    assert status == 421
    assert_headers(headers)
    assert b"state" not in body and b"schemaVersion" not in body


def test_foreign_host_on_a_forbidden_method_is_421(server):
    status, headers, _ = get(server, "/api/state", host="evil.example", method="POST")
    assert status == 421
    assert_headers(headers)


@pytest.mark.parametrize(
    "host",
    ["127.0.0.1:8300", "localhost", "LOCALHOST:1", "g15", "g15.local", "g15.lan", "[::1]:8300"],
)
def test_allowed_hosts_get_200_without_credentials(server, host):
    status, headers, _ = get(server, "/api/state", host=host)
    assert status == 200 and "www-authenticate" not in headers


def test_allowlist_env_names_are_case_folded_and_not_ports():
    names = allowed_host_names(("Router.Lan",), hostname="Box")
    assert host_allowed("router.lan:8300", names) and host_allowed("BOX.local", names)


# -- connection caps -----------------------------------------------------------------------
def test_defaults_match_the_plan():
    assert DEFAULT_MAX_PER_IP == 12
    assert REQUEST_TIMEOUT_S == 10.0 and HEADER_TIMEOUT_S < REQUEST_TIMEOUT_S


def _hold(srv, n: int, source: str | None = None) -> list[socket.socket]:
    socks = [connect(srv, source) for _ in range(n)]
    time.sleep(0.3)  # let the accept loop register them
    return socks


def _close(socks) -> None:
    for s in socks:
        s.close()


def test_one_source_cannot_lock_out_another(store, web_dir, clock):
    srv = _serve(store, web_dir, clock, header_timeout_s=30)  # silent sockets stay held
    try:
        held = _hold(srv, 32)
        # the first 12 are held; the rest were refused on arrival
        status, headers, _ = get(srv, "/", source="127.0.0.2")
        assert status == 200  # another source address still answers
        assert get(srv, "/")[0] == 503  # the noisy source is over its own cap
        _close(held)
    finally:
        srv.shutdown()
        srv.server_close()


def test_over_cap_gets_503_with_headers_and_no_handler_thread(store, web_dir, clock):
    srv = _serve(store, web_dir, clock, max_per_ip=2, header_timeout_s=30)
    try:
        held = _hold(srv, 2)
        threads_before = threading.active_count()
        refused = []
        for _ in range(10):
            s = connect(srv)
            refused.append(read_response(s))  # reads to EOF: the server closes after the 503
            s.close()
        assert all(r[0] == 503 for r in refused)
        assert_headers(refused[0][1])
        assert threading.active_count() == threads_before
        _close(held)
    finally:
        srv.shutdown()
        srv.server_close()


def test_total_cap_refuses_across_sources(store, web_dir, clock):
    srv = _serve(store, web_dir, clock, max_connections=3, max_per_ip=3, header_timeout_s=30)
    try:
        held = _hold(srv, 3)
        assert get(srv, "/", source="127.0.0.2")[0] == 503
        _close(held)
    finally:
        srv.shutdown()
        srv.server_close()


def test_slots_are_released_after_requests_and_after_silent_drops(store, web_dir, clock):
    srv = _serve(store, web_dir, clock, max_per_ip=2, header_timeout_s=0.5)
    try:
        for _ in range(6):  # sequential requests each release their slot
            assert get(srv, "/")[0] == 200
        held = _hold(srv, 2)
        assert get(srv, "/")[0] == 503
        time.sleep(0.9)  # the silent sockets are dropped at the header timeout
        assert get(srv, "/")[0] == 200
        _close(held)
    finally:
        srv.shutdown()
        srv.server_close()


def test_three_tabs_with_speculative_sockets_all_get_through(server):
    silent = _hold(server, 6)  # two idle speculative sockets per tab, three tabs
    results = []

    def tab() -> None:
        for path in ("/", "/static/app.js", "/static/style.css", "/api/state"):
            results.append(get(server, path)[0])

    threads = [threading.Thread(target=tab) for _ in range(3)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    _close(silent)
    assert results == [200] * 12


# -- timeouts ------------------------------------------------------------------------------
def test_silent_connection_is_dropped_at_the_header_timeout(store, web_dir, clock):
    srv = _serve(store, web_dir, clock, header_timeout_s=0.4)
    try:
        s = connect(srv, timeout=3)
        t0 = time.monotonic()
        assert s.recv(10) == b""  # closed by the server without a response
        assert 0.3 < time.monotonic() - t0 < 2.0
        s.close()
    finally:
        srv.shutdown()
        srv.server_close()


def test_partial_head_is_dropped_at_the_header_timeout(store, web_dir, clock):
    srv = _serve(store, web_dir, clock, header_timeout_s=0.4)
    try:
        s = connect(srv, timeout=3)
        s.sendall(b"GET / HTTP/1.1\r\nHost: 127.0.0.1\r\n")  # never finishes the head
        assert s.recv(10) == b""
        s.close()
    finally:
        srv.shutdown()
        srv.server_close()


# -- exit rule -----------------------------------------------------------------------------
def make_dog(store, clock, start=1000.0, fired=None):
    fired = [] if fired is None else fired
    return Watchdog(store, start=start, clock=clock, on_expire=fired.append), fired


def test_watchdog_quiet_while_results_are_fresh(clock):
    store = FakeStore({"a": result("a", 1000.0)})
    dog, fired = make_dog(store, clock, start=900.0)
    clock.now = 1119.0
    assert not dog.check() and fired == []


def test_watchdog_fires_after_120s_without_a_fresh_result(clock):
    store = FakeStore({"a": result("a", 1000.0)})
    dog, fired = make_dog(store, clock, start=900.0)
    clock.now = 1121.0
    assert dog.check() and len(fired) == 1 and fired[0] > 120


def test_watchdog_uses_the_oldest_result_across_sources(clock):
    store = FakeStore({"a": result("a", 1100.0), "b": result("b", 1000.0)}, sources=("a", "b"))
    dog, _ = make_dog(store, clock, start=900.0)
    clock.now = 1119.0
    assert not dog.expired()
    clock.now = 1121.0
    assert dog.expired()


def test_watchdog_measures_from_process_start_while_no_result_exists(clock):
    store = FakeStore({})
    dog, fired = make_dog(store, clock, start=1000.0)
    clock.now = 1119.0  # slow first cycle: no restart loop
    assert not dog.check()
    clock.now = 1121.0
    assert dog.check() and fired


def test_watchdog_counts_a_source_that_never_reported_from_start(clock):
    store = FakeStore({"a": result("a", 1110.0)}, sources=("a", "b"))
    dog, _ = make_dog(store, clock, start=1000.0)
    clock.now = 1121.0
    assert dog.expired()  # b has no result since start


def test_watchdog_ignores_a_hung_dependency_whose_timeouts_are_re_stamped(clock):
    """AC-5 docker pause: every cycle stamps a fresh 'timeout' result; the process stays up."""
    store = FakeStore({"a": result("a", 1000.0)})
    dog, fired = make_dog(store, clock, start=900.0)
    for t in range(1000, 1101, 15):  # 100 s of pause, a timeout result each cycle
        clock.now = float(t)
        store.results["a"] = result("a", clock.now, unreadable="timeout")
        assert not dog.check()
    assert fired == []
    assert "timeout" in REASON_CLASSES


def test_watchdog_thread_calls_on_expire(clock):
    store = FakeStore({})
    clock.now = 2000.0
    fired: list[float] = []
    dog = Watchdog(store, start=1000.0, clock=clock, on_expire=fired.append)
    dog.start_thread(interval_s=0.05).join(timeout=2)
    assert fired and fired[0] == 1000.0


def test_default_watchdog_exit_is_nonzero(monkeypatch, clock):
    import dashboard.server as mod

    calls = []
    monkeypatch.setattr(mod.os, "_exit", calls.append)
    Watchdog(FakeStore({}), start=0.0, clock=clock).on_expire(500.0)
    assert calls == [1]


def test_watchdog_with_no_sources_and_no_results_measures_from_start(clock):
    dog, fired = make_dog(FakeStore({}, sources=()), clock, start=1000.0)
    clock.now = 1100.0
    assert not dog.check()
    clock.now = 1121.0
    assert dog.check() and fired


def test_dripping_head_is_dropped_at_the_total_header_deadline(store, web_dir, clock):
    srv = _serve(store, web_dir, clock, header_timeout_s=0.6)
    try:
        s = connect(srv, timeout=5)
        s.sendall(b"GET / HTTP/1.1\r\n")
        t0 = time.monotonic()
        dropped = False
        while time.monotonic() - t0 < 4:  # a header byte every 0.2 s: each recv stays fresh
            try:
                s.sendall(b"X")
            except OSError:
                dropped = True
                break
            time.sleep(0.2)
        elapsed = time.monotonic() - t0
        assert dropped or s.recv(10) == b""
        assert elapsed < 2.5
        s.close()
    finally:
        srv.shutdown()
        srv.server_close()


def test_slot_is_released_after_a_drip_drop(store, web_dir, clock):
    srv = _serve(store, web_dir, clock, max_per_ip=1, header_timeout_s=0.5)
    try:
        s = connect(srv)
        s.sendall(b"GET / HTTP/1.1\r\n")
        for _ in range(5):
            try:
                s.sendall(b"X")
            except OSError:
                break
            time.sleep(0.2)
        s.close()
        time.sleep(0.3)
        assert get(srv, "/")[0] == 200
    finally:
        srv.shutdown()
        srv.server_close()


def test_post_with_unread_body_gets_405_and_closes(server):
    s = connect(server)
    s.sendall(b"POST /api/state HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 1000000\r\n\r\nabc")
    status, headers, _ = read_response(s)
    assert status == 405 and headers["connection"] == "close"
    s.close()


def test_absolute_form_target_is_host_checked_and_routed_by_path(server):
    ok = raw(server, b"GET http://evil.example/api/state HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
    assert ok[0] == 200  # routed by path; the Host header is what is checked
    bad = raw(server, b"GET http://127.0.0.1/api/state HTTP/1.1\r\nHost: evil.example\r\n\r\n")
    assert bad[0] == 421


def test_watchdog_thread_survives_store_and_callback_exceptions(clock):
    calls = {"n": 0}

    class Flaky(FakeStore):
        def latest(self):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("store hiccup")
            return super().latest()

    fired: list[float] = []

    def on_expire(age: float) -> None:
        fired.append(age)
        if len(fired) == 1:
            raise RuntimeError("callback failed")

    clock.now = 5000.0
    dog = Watchdog(Flaky({}), start=1000.0, clock=clock, on_expire=on_expire)
    thread = dog.start_thread(interval_s=0.05)
    time.sleep(0.5)
    thread.join(timeout=2)
    # survived the store error and the failing callback, and fired again
    assert len(fired) >= 2 and calls["n"] >= 3
    dog.stop()


def test_stalled_handler_is_cut_at_the_total_request_deadline(store, web_dir, clock):
    def slow(*a):
        time.sleep(1.5)
        return fake_compose(*a)

    srv = DashboardServer(
        ("127.0.0.1", 0),
        store,
        slow,
        hostname="g15",
        web_dir=web_dir,
        clock=clock,
        request_timeout_s=0.4,
    )
    threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    try:
        t0 = time.monotonic()
        s = connect(srv)
        s.sendall(b"GET /api/state HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
        assert s.recv(100) == b""  # shut down before the handler could answer
        assert time.monotonic() - t0 < 1.2
        s.close()
    finally:
        srv.shutdown()
        srv.server_close()


def test_deadline_timers_are_cancelled_when_a_request_finishes(server):
    time.sleep(0.2)
    before = threading.active_count()
    for _ in range(15):
        assert get(server, "/")[0] == 200
    time.sleep(0.3)
    assert threading.active_count() <= before + 1  # 10 s timers would pile up otherwise


@pytest.mark.parametrize("method", ["GET", "HEAD"])
def test_favicon_is_204_empty_with_headers(server, method):
    status, headers, body = get(server, "/favicon.ico", method=method)
    assert status == 204 and body == b""
    assert_headers(headers)


def test_favicon_is_host_checked(server):
    assert get(server, "/favicon.ico", host="evil.example")[0] == 421
