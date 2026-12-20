"""D5 against the real `compose` and the real `Scheduler` (fake checks)."""

from __future__ import annotations

import json
import socket
import threading

from fakes import FakeCheck, finding, result

from dashboard.compose import compose
from dashboard.scheduler import Scheduler
from dashboard.server import DashboardServer, Watchdog


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def fetch(srv: DashboardServer, path: str) -> tuple[int, bytes]:
    s = socket.create_connection(("127.0.0.1", srv.server_address[1]), timeout=5)
    s.sendall(f"GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n".encode())
    data = b""
    while chunk := s.recv(65536):
        data += chunk
    s.close()
    head, _, body = data.partition(b"\r\n\r\n")
    return int(head.split()[1]), body


def serve(checks, clock, tmp_path):
    sched = Scheduler(checks, cycle_s=15, clock=clock)
    (tmp_path / "index.html").write_text("x")
    srv = DashboardServer(
        ("127.0.0.1", 0), sched, compose, web_dir=tmp_path, hostname="g15", clock=clock
    )
    threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    return sched, srv


def test_stopped_poller_never_reads_clear_and_healthz_503(tmp_path):
    clock = Clock()
    check = FakeCheck("falkordb-dev", behaviour=lambda: result("falkordb-dev", 0.0))
    sched, srv = serve([check], clock, tmp_path)
    try:
        sched.run_cycle()
        assert fetch(srv, "/healthz")[0] == 200
        snap = json.loads(fetch(srv, "/api/state")[1])
        assert snap["stale"] is False
        assert {a["id"]: a["state"] for a in snap["areas"]}["health"] == "clear"

        clock.now += 60  # the poller stopped: nothing re-stamps
        assert fetch(srv, "/healthz")[0] == 503
        snap = json.loads(fetch(srv, "/api/state")[1])
        assert snap["stale"] is True
        assert {a["id"]: a["state"] for a in snap["areas"]}["health"] != "clear"
    finally:
        srv.shutdown()
        srv.server_close()


def test_a_finding_reaches_the_json_and_a_hung_check_keeps_the_process_alive(tmp_path):
    clock = Clock()
    bad = FakeCheck(
        "falkordb-dev", behaviour=lambda: result("falkordb-dev", 0.0, finding("falkordb-dev"))
    )
    sched, srv = serve([bad], clock, tmp_path)
    dog = Watchdog(sched, start=clock.now, clock=clock, on_expire=lambda age: None)
    try:
        sched.run_cycle()
        snap = json.loads(fetch(srv, "/api/state")[1])
        health = next(a for a in snap["areas"] if a["id"] == "health")
        assert health["state"] == "problems" and health["count"] == 1
        # a hung check is re-stamped fresh every cycle: no exit, even after 100 s
        bad.behaviour = lambda: threading.Event().wait(5) or result("falkordb-dev", 0.0)
        bad.timeout_s = 0.05
        for _ in range(7):
            clock.now += 15
            sched.run_cycle()
            assert not dog.expired()
        assert sched.latest()["falkordb-dev"].unreadable == "timeout"
    finally:
        srv.shutdown()
        srv.server_close()
