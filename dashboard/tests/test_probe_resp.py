"""Raw RESP probe (plan 3.3, section 6 probe cases) against local fake servers."""

from __future__ import annotations

import json
import re
import sys
import time
from dataclasses import asdict
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent / "fakes"))
from fake_tcp import FakeTcp, free_port  # noqa: E402

from dashboard.checks import probe_resp  # noqa: E402
from dashboard.checks.probe_resp import RespProbe  # noqa: E402
from dashboard.config import load  # noqa: E402

PKG = Path(probe_resp.__file__).parent  # dashboard/checks
SRC = PKG.parent  # every module of the package


def probe(port: int, **kw) -> RespProbe:
    kw.setdefault("io_timeout_s", 0.6)
    return RespProbe("falkordb-dev", "127.0.0.1", port, **kw)


def reason_of(result) -> str:
    assert result.unreadable is None
    (finding,) = result.findings
    assert (finding.area, finding.kind, finding.source) == (
        "health",
        "service-unhealthy",
        "falkordb-dev",
    )
    return finding.detail["reason"]


def test_pong_is_healthy_and_sends_exactly_ping():
    with FakeTcp(reply=b"+PONG\r\n") as srv:
        result = probe(srv.port).run()
        time.sleep(0.05)
    assert result.findings == () and result.unreadable is None
    assert srv.received == [b"PING\r\n"]


def test_result_uses_the_injected_clock():
    with FakeTcp() as srv:
        assert probe(srv.port, clock=lambda: 123.5).run().observed_at == 123.5


def test_noauth_is_alive_for_the_authenticated_store():
    with FakeTcp(reply=b"-NOAUTH Authentication required.\r\n") as srv:
        assert probe(srv.port, accept_noauth=True).run().findings == ()


def test_noauth_is_unhealthy_for_falkordb_dev():
    with FakeTcp(reply=b"-NOAUTH Authentication required.\r\n") as srv:
        assert reason_of(probe(srv.port).run()) == "bad-reply"


def test_loading_is_unhealthy_even_for_the_authenticated_store():
    with FakeTcp(reply=b"-LOADING Redis is loading the dataset in memory\r\n") as srv:
        assert reason_of(probe(srv.port, accept_noauth=True).run()) == "loading"


@pytest.mark.parametrize("reply", [b"garbage\r\n", b"-ERR boom\r\n", b"+pong\r\n", b"+PONGX\r\n"])
def test_any_other_reply_is_bad_reply(reply):
    with FakeTcp(reply=reply) as srv:
        assert reason_of(probe(srv.port, accept_noauth=True).run()) == "bad-reply"


def test_connection_closed_without_reply_is_bad_reply():
    with FakeTcp(mode="close") as srv:
        assert reason_of(probe(srv.port).run()) == "bad-reply"


def test_refused_connection():
    assert reason_of(probe(free_port()).run()) == "refused"


def test_accepts_and_never_replies_times_out_within_timeout_plus_one_second():
    with FakeTcp(mode="silent") as srv:
        start = time.monotonic()
        result = probe(srv.port, io_timeout_s=0.5).run()
        elapsed = time.monotonic() - start
    assert reason_of(result) == "timeout"
    assert 0.4 <= elapsed <= 1.5


def test_dribbled_reply_cannot_outlast_the_overall_deadline():
    # one byte every 0.2 s never completes a line; the deadline is overall, not per recv
    import socket
    import threading

    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)

    def drip():
        conn, _ = srv.accept()
        conn.recv(100)
        try:
            for _ in range(40):
                conn.sendall(b"+")
                time.sleep(0.2)
        except OSError:
            pass

    threading.Thread(target=drip, daemon=True).start()
    start = time.monotonic()
    result = probe(srv.getsockname()[1], io_timeout_s=0.6).run()
    srv.close()
    assert reason_of(result) == "timeout"
    assert time.monotonic() - start < 1.6


def test_raw_reply_text_never_reaches_the_result(caplog):
    secret = "/home/x/.docker/config.json ghp_" + "a1B2c3D4" * 5
    with FakeTcp(reply=f"-ERR {secret}\r\n".encode()) as srv:
        with caplog.at_level("WARNING", logger="dashboard.probe"):
            result = probe(srv.port).run()
    blob = json.dumps(asdict(result))
    assert "/home/x" not in blob and "ghp_" not in blob
    assert "ghp_" in caplog.text  # positive control: the raw text went to the log


def test_a_reply_without_a_newline_is_cut_at_512_bytes_not_waited_for():
    with FakeTcp(reply=b"A" * 4096) as srv:
        start = time.monotonic()
        result = probe(srv.port, io_timeout_s=2.0).run()
        elapsed = time.monotonic() - start
    assert reason_of(result) == "bad-reply"
    assert elapsed < 1.0


def test_factories_follow_the_plan():
    cfg = load({})
    dev, ccg = probe_resp.falkordb_dev_probe(cfg), probe_resp.ccg_probe(cfg)
    assert (dev.source, dev.port, dev.accept_noauth, dev.depends_on) == (
        "falkordb-dev",
        6379,
        False,
        (),
    )
    assert (ccg.source, ccg.port, ccg.accept_noauth, ccg.depends_on) == (
        "ccg-falkordb",
        6390,
        True,
        (),
    )
    assert dev.areas == ccg.areas == ("health",)
    assert dev.timeout_s == ccg.timeout_s == cfg.check_timeout_s


AUTH_GUARD = re.compile(r"\bAUTH\b|requirepass|\.config/ccg")


def test_auth_guard_regex_has_a_positive_control():
    assert AUTH_GUARD.search("sock.sendall(b'AUTH foo')")
    assert AUTH_GUARD.search("requirepass x")
    assert not AUTH_GUARD.search("-NOAUTH Authentication required")


def test_package_sources_never_mention_auth_or_credential_files():
    paths = sorted(SRC.rglob("*.py"))
    assert PKG / "probe_resp.py" in paths
    for path in paths:
        assert not AUTH_GUARD.search(path.read_text()), str(path.relative_to(SRC))
