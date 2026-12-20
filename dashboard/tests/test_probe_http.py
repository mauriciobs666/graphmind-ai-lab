"""falkor-chat HTTP probe (plan 3.3, section 6 probe cases) against a local fake server."""

from __future__ import annotations

import json
import socket
import sys
import threading
import time
from dataclasses import asdict
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent / "fakes"))
from fake_tcp import FakeHttp, FakeTcp, free_port  # noqa: E402

from dashboard.checks import probe_http  # noqa: E402
from dashboard.checks.probe_http import HttpHealthProbe  # noqa: E402
from dashboard.config import load  # noqa: E402


def probe(url: str, **kw) -> HttpHealthProbe:
    kw.setdefault("io_timeout_s", 0.6)
    return HttpHealthProbe("falkor-chat", url, **kw)


def reason_of(result) -> str:
    assert result.unreadable is None
    (finding,) = result.findings
    assert (finding.area, finding.kind, finding.source) == (
        "health",
        "service-unhealthy",
        "falkor-chat",
    )
    return finding.detail["reason"]


def test_200_is_healthy_and_only_get_health_is_requested():
    with FakeHttp(200) as srv:
        result = probe(srv.url).run()
    assert result.findings == () and result.unreadable is None
    assert srv.requests == [("GET", "/health")]


def test_trailing_slash_in_the_base_url_does_not_double_up():
    with FakeHttp(200) as srv:
        probe(srv.url + "/").run()
    # the raw request line: the handler's `.path` would hide a `//health`
    assert srv.request_lines == ["GET /health HTTP/1.1"]


@pytest.mark.parametrize("status", [500, 503])
def test_server_error_is_http_5xx(status):
    with FakeHttp(status, b'{"detail":"FalkorDB unreachable at /home/x/y"}') as srv:
        result = probe(srv.url).run()
    assert reason_of(result) == "http-5xx"
    assert "FalkorDB" not in json.dumps(asdict(result))  # body text never leaves


@pytest.mark.parametrize("status", [204, 301, 404])
def test_other_statuses_are_bad_reply(status):
    with FakeHttp(status) as srv:
        assert reason_of(probe(srv.url).run()) == "bad-reply"


def test_redirect_is_not_followed():
    with FakeHttp(302) as srv:
        assert reason_of(probe(srv.url).run()) == "bad-reply"
        assert len(srv.requests) == 1


def test_refused():
    assert reason_of(probe(f"http://127.0.0.1:{free_port()}").run()) == "refused"


def test_hang_times_out_within_timeout_plus_one_second():
    with FakeTcp(mode="silent") as srv:
        start = time.monotonic()
        result = probe(f"http://127.0.0.1:{srv.port}", io_timeout_s=0.5).run()
        elapsed = time.monotonic() - start
    assert reason_of(result) == "timeout"
    assert 0.4 <= elapsed <= 1.5


def test_garbage_reply_is_bad_reply():
    with FakeTcp(reply=b"this is not http\r\n\r\n") as srv:
        assert reason_of(probe(f"http://127.0.0.1:{srv.port}").run()) == "bad-reply"


@pytest.mark.parametrize("url", ["https://127.0.0.1:8200", "ftp://x", "not a url", ""])
def test_non_http_url_is_invalid_config_and_connects_nowhere(url):
    assert reason_of(probe(url).run()) == "invalid-config"


def test_proxy_environment_is_ignored(monkeypatch):
    with FakeHttp(200) as srv:
        monkeypatch.setenv("http_proxy", f"http://127.0.0.1:{free_port()}")
        monkeypatch.setenv("HTTP_PROXY", f"http://127.0.0.1:{free_port()}")
        assert probe(srv.url).run().findings == ()


def test_factory_follows_the_plan():
    cfg = load({})
    p = probe_http.falkor_chat_probe(cfg)
    assert (p.source, p.url, p.depends_on, p.areas) == (
        "falkor-chat",
        "http://127.0.0.1:8200",
        ("falkordb-dev",),
        ("health",),
    )
    assert p.timeout_s == cfg.check_timeout_s


def test_dribbled_reply_ends_inside_the_probes_own_deadline_as_unhealthy():
    # status line, then one header byte every 0.2 s: per-operation timeouts never trip
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)

    def drip():
        conn, _ = srv.accept()
        conn.recv(1000)
        try:
            conn.sendall(b"HTTP/1.1 200 OK\r\n")
            for _ in range(60):
                conn.sendall(b"X")
                time.sleep(0.2)
        except OSError:
            pass

    threading.Thread(target=drip, daemon=True).start()
    start = time.monotonic()
    result = probe(f"http://127.0.0.1:{srv.getsockname()[1]}", io_timeout_s=0.6).run()
    elapsed = time.monotonic() - start
    srv.close()
    assert reason_of(result) == "timeout"
    assert elapsed < 1.6


def test_timed_out_probes_release_their_threads_and_file_descriptors():
    import os

    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(64)
    port = srv.getsockname()[1]

    def serve(conn):
        try:
            conn.recv(1000)
            conn.sendall(b"HTTP/1.1 200 OK\r\n")
            for _ in range(100):
                conn.sendall(b"X")
                time.sleep(0.2)
        except OSError:
            pass
        finally:
            conn.close()

    def accept():
        while True:
            try:
                conn, _ = srv.accept()
            except OSError:
                return
            threading.Thread(target=serve, args=(conn,), daemon=True).start()

    threading.Thread(target=accept, daemon=True).start()
    p = probe(f"http://127.0.0.1:{port}", io_timeout_s=0.3)
    p.run()  # warm up: the accept thread and first handler exist now
    time.sleep(0.5)

    def usage():
        return threading.active_count(), len(os.listdir("/proc/self/fd"))

    base_threads, base_fds = usage()
    for _ in range(12):
        assert reason_of(p.run()) == "timeout"
    deadline = time.monotonic() + 8
    while usage() > (base_threads + 1, base_fds + 2) and time.monotonic() < deadline:
        time.sleep(0.1)
    threads, fds = usage()
    srv.close()
    assert threads <= base_threads + 1 and fds <= base_fds + 2, (
        threads,
        fds,
        base_threads,
        base_fds,
    )
