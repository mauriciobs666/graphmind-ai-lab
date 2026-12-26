"""The test spending record (cyber-storefront plan §3.10): a record whose file name ends in
`.test.sqlite3`. Calls to this machine are counted in it by the usual rules, and no call can
leave for anywhere else.

The provider is a real HTTP server on 127.0.0.1, reached through the real `ModelGateway` and
the real transport. Nothing here uses an outside address: `getaddrinfo` is replaced, and
`reached` holds every address a socket was really asked to connect to.
"""

from __future__ import annotations

import json
import logging
import socket
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from test_spend_wiring import (
    MESSAGES,
    ONE_ANSWER,
    PRICE,
    REF,
    FakeProvider,
    _answer,
    _gateway,
    _statuses,
)

from falkorchat import config, spend
from falkorchat.modelconfig import ModelGateway
from falkorchat.retry import is_transient
from falkorchat.spend import PaidCallBlockedError, SpendCounter, SpendRecord
from falkorchat.transport import ProviderCallError

PUBLIC = "93.184.216.34"


@pytest.fixture()
def net(monkeypatch):
    """`names`: what each name leads to, one entry per question asked (the last one stays).
    `reached`: each address a socket connected to; one outside this machine is refused."""
    names: dict[str, list[list[str]]] = {}
    reached: list[str] = []
    real_info, real_connect = socket.getaddrinfo, socket.socket.connect

    def info(host, port, *args, **kwargs):
        if host in names:
            answers = names[host].pop(0) if len(names[host]) > 1 else names[host][0]
            return [
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", (a, port or 0)) for a in answers
            ]
        return real_info(host, port, *args, **kwargs)

    def connect(self, address):
        reached.append(address[0])
        if address[0] != "127.0.0.1":
            raise ConnectionRefusedError("a test never leaves this machine")
        return real_connect(self, address)

    monkeypatch.setattr(socket, "getaddrinfo", info)
    monkeypatch.setattr(socket.socket, "connect", connect)
    net = type("Net", (), {})()
    net.names, net.reached = names, reached
    return net


@pytest.fixture()
def stub(net):
    server = FakeProvider()
    yield server
    server.close()


@pytest.fixture()
def dry_counter(tmp_path) -> SpendCounter:
    return SpendCounter(SpendRecord(tmp_path / "dry-run.test.sqlite3"))


@pytest.fixture()
def usual_counter(tmp_path) -> SpendCounter:
    return SpendCounter(SpendRecord(tmp_path / "spend.sqlite3"))


def _here(stub) -> str:
    return f"http://127.0.0.1:{stub.port}/v1"


def _rows(counter) -> list[tuple]:
    counter.record.write([])  # creates the file, so that "no row" can be read
    return _statuses(counter)


# ── the name is the switch ───────────────────────────────────────────────────


@pytest.mark.parametrize("name, test", [
    ("x.test.sqlite3", True), (".test.sqlite3", True),
    ("spend.sqlite3", False), ("test.sqlite3", False), ("x.test.sqlite3.bak", False),
    ("x.test.sqlite", False), ("xtest.sqlite3", False), ("x.TEST.sqlite3", False),
])
def test_only_the_end_of_the_file_name_makes_a_test_record(tmp_path, name, test):
    assert SpendRecord(tmp_path / name).is_test is test


def test_a_folder_named_like_a_test_record_does_not(tmp_path):
    assert SpendRecord(tmp_path / "x.test.sqlite3" / "spend.sqlite3").is_test is False


def test_a_test_name_that_leads_to_the_real_record_never_writes_into_it(tmp_path, stub):
    real = tmp_path / "spend.sqlite3"
    SpendRecord(real).write([])
    link = tmp_path / "x.test.sqlite3"
    link.symlink_to(real)
    counter = SpendCounter(SpendRecord(link))
    stub.replies = [_answer()]
    assert _gateway(_here(stub), counter).llm("step").complete(MESSAGES) == "ok"
    assert (counter.counting, counter.waiting) == (False, 1)
    assert SpendRecord(real).read().calls == 0


def test_an_ordinary_name_that_leads_to_a_test_record_blocks_paid_calls(tmp_path):
    link = tmp_path / "spend.sqlite3"
    link.symlink_to(tmp_path / "x.test.sqlite3")
    assert SpendRecord(link).is_test is True


# ── calls to this machine ────────────────────────────────────────────────────


@pytest.mark.parametrize("reply, status, cost", [
    (_answer(), "known", ONE_ANSWER),
    ((400, b"{}"), "free", None),
    ((408, b"{}"), "unknown", None),
    ((500, b"{}"), "unknown", None),
    ("reset", "unknown", None),
    (_answer(usage=None), "unknown", None),
])
def test_a_local_call_is_counted_by_the_same_rules(stub, dry_counter, reply, status, cost):
    stub.replies = [reply]
    try:
        _gateway(_here(stub), dry_counter).llm("step").complete(MESSAGES)
    except ProviderCallError:
        pass
    assert _rows(dry_counter) == [(status, cost, REF)]


def test_with_an_ordinary_record_a_local_call_is_still_not_counted(stub, usual_counter):
    stub.replies = [_answer()]
    _gateway(_here(stub), usual_counter).llm("step").complete(MESSAGES)
    assert _rows(usual_counter) == []


def test_a_local_embedder_is_counted_too(stub, dry_counter):
    stub.replies = [
        (200, b'{"data": [{"embedding": [0.5]}],'
              b' "usage": {"prompt_tokens": 1000, "completion_tokens": 0}}')
    ]
    _gateway(_here(stub), dry_counter).embedder("embedding").embed("text")
    assert _rows(dry_counter) == [("known", 2_000_000, REF)]


def test_the_warnings_work_on_a_test_record(stub, dry_counter):
    """US$5 is 2.5 million input tokens at US$2 per million."""
    stub.replies = [_answer(usage=(2_500_000, 0))]
    _gateway(_here(stub), dry_counter).llm("step").complete(MESSAGES)
    assert [n.id for n in dry_counter.record.read().notices] == ["5"]


def test_a_local_call_is_kept_when_the_test_record_cannot_be_written(tmp_path, stub):
    (tmp_path / "file").write_text("")
    counter = SpendCounter(SpendRecord(tmp_path / "file" / "x.test.sqlite3"))
    stub.replies = [_answer()]
    _gateway(_here(stub), counter).llm("step").complete(MESSAGES)
    assert (counter.counting, counter.waiting) == (False, 1)


# ── nothing leaves ───────────────────────────────────────────────────────────


def _call_both(gateway: ModelGateway) -> None:
    with pytest.raises(PaidCallBlockedError):
        gateway.llm("step").complete(MESSAGES)
    with pytest.raises(PaidCallBlockedError):
        gateway.embedder("embedding").embed("text")


@pytest.mark.parametrize("url", [
    f"http://{PUBLIC}/v1", "https://api.anthropic.com/v1", "http://localhost.example.com/v1",
    "http://127.0.0.1.example.com/v1",
    "http://mixed.example.com/v1", "http://[2606:4700::1111]/v1", "http://[::ffff:8.8.8.8]/v1",
    "http://[64:ff9b::808:808]/v1", "http://100.64.0.1/v1", "http://0.0.0.0:1/v1",
])
def test_a_call_to_anywhere_else_is_refused_before_it_is_sent(net, dry_counter, url):
    for name in ("api.anthropic.com", "localhost.example.com", "127.0.0.1.example.com"):
        net.names[name] = [[PUBLIC]]
    net.names["mixed.example.com"] = [["127.0.0.1", PUBLIC]]
    _call_both(_gateway(url, dry_counter))
    assert net.reached == []
    assert _rows(dry_counter) == []


@pytest.mark.parametrize("then", [[PUBLIC], ["127.0.0.1", PUBLIC], [PUBLIC, "127.0.0.1"]])
def test_a_name_that_leads_elsewhere_between_the_check_and_the_call_is_refused(
    net, dry_counter, then
):
    """The check asks the name server once, the connection asks again."""
    for scheme in ("http", "https"):
        net.names["moves.example.com"] = [["127.0.0.1"], then]
        with pytest.raises(PaidCallBlockedError):
            _gateway(f"{scheme}://moves.example.com/v1", dry_counter).llm("step").complete(
                MESSAGES
            )
    assert net.reached == []
    assert _rows(dry_counter) == [("free", None, REF)] * 2


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
def test_a_redirect_is_not_followed(net, dry_counter, status):
    paths: list[str] = []

    class Redirect(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            self.rfile.read(int(self.headers["Content-Length"]))
            paths.append(self.command)
            self.send_response(status)
            self.send_header("Location", f"http://127.0.0.1:{server.server_address[1]}/paid")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self):  # noqa: N802
            paths.append(self.command)
            self.send_error(500)

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Redirect)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        with pytest.raises(ProviderCallError) as caught:
            _gateway(f"http://127.0.0.1:{server.server_address[1]}/v1", dry_counter).llm(
                "step"
            ).complete(MESSAGES)
    finally:
        server.shutdown()
        server.server_close()
    assert caught.value.status == status
    assert paths == ["POST"]
    assert _rows(dry_counter) == [("unknown", None, REF)]


def test_a_proxy_from_the_environment_is_not_used(net, stub, dry_counter, monkeypatch):
    """`http_proxy` would send a call to this machine through someone else's."""
    for name in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY"):
        monkeypatch.setenv(name, f"http://{PUBLIC}:3128")
    for name in ("no_proxy", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
    stub.replies = [_answer()]
    assert _gateway(_here(stub), dry_counter).llm("step").complete(MESSAGES) == "ok"
    assert net.reached == ["127.0.0.1"]


def test_with_an_ordinary_record_a_hosted_call_goes_out_and_is_counted(net, usual_counter):
    net.names["paid.example.com"] = [[PUBLIC]]
    with pytest.raises(ProviderCallError):
        _gateway("http://paid.example.com/v1", usual_counter).llm("step").complete(MESSAGES)
    assert net.reached == [PUBLIC]
    assert _rows(usual_counter) == [("free", None, REF)]


def test_with_an_ordinary_record_a_name_that_leads_elsewhere_after_the_check_is_refused(
    net, usual_counter
):
    """It was found to be local, so the call has no row: it must not reach a provider."""
    net.names["moves.example.com"] = [["127.0.0.1"], [PUBLIC]]
    with pytest.raises(PaidCallBlockedError):
        _gateway("http://moves.example.com/v1", usual_counter).llm("step").complete(MESSAGES)
    assert net.reached == []
    assert _rows(usual_counter) == []


def test_the_connection_to_local_addresses_is_prepared_once(stub, usual_counter, monkeypatch):
    """Preparing it loads all certificates, which takes longer than a local call."""
    built, build = [], urllib.request.build_opener
    monkeypatch.setattr(
        urllib.request, "build_opener", lambda *a: built.append(a) or build(*a)
    )
    stub.replies = [_answer()] * 3
    for _ in range(3):
        assert _gateway(_here(stub), usual_counter).llm("step").complete(MESSAGES) == "ok"
    assert len(built) <= 1


def test_local_calls_at_the_same_time_each_get_their_own_answer(net, usual_counter):
    class Echo(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            sent = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            said = {"choices": [{"message": {"content": sent["messages"][0]["content"]}}]}
            data = json.dumps(said).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Echo)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    llm = _gateway(f"http://127.0.0.1:{server.server_address[1]}/v1", usual_counter).llm("step")
    start = threading.Barrier(8)

    def talk(visitor: int) -> list[str]:
        start.wait(30)
        return [
            llm.complete([{"role": "user", "content": f"{visitor}-{n}"}]) for n in range(10)
        ]

    try:
        with ThreadPoolExecutor(8) as pool:
            heard = list(pool.map(talk, range(8)))
    finally:
        server.shutdown()
        server.server_close()
    assert heard == [[f"{visitor}-{n}" for n in range(10)] for visitor in range(8)]


def test_a_link_local_address_keeps_its_network_interface(usual_counter, monkeypatch):
    """`fe80::…` exists on each interface; without the number connecting fails."""
    reached, real = [], socket.getaddrinfo

    def info(host, port, *args, **kwargs):
        if host == "box.local":
            return [(socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("fe80::1", port or 0, 0, 7))]
        return real(host, port, *args, **kwargs)

    def connect(self, address):
        reached.append(address)
        raise ConnectionRefusedError("nobody there")

    monkeypatch.setattr(socket, "getaddrinfo", info)
    monkeypatch.setattr(socket.socket, "connect", connect)
    with pytest.raises(ProviderCallError):
        _gateway("http://box.local:1234/v1", usual_counter).llm("step").complete(MESSAGES)
    assert reached == [("fe80::1", 1234, 0, 7)]


def test_a_refused_call_is_not_retried_and_does_not_name_the_address(net, dry_counter):
    net.names["paid.example.com"] = [[PUBLIC]]
    with pytest.raises(PaidCallBlockedError) as caught:
        _gateway("http://paid.example.com/v1", dry_counter).llm("step").complete(MESSAGES)
    assert is_transient(caught.value) is False
    assert REF in str(caught.value) and "test spending record" in str(caught.value)
    assert "paid.example.com" not in str(caught.value)


def test_a_fallback_chain_does_not_hide_the_refusal(net, stub, dry_counter):
    net.names["paid.example.com"] = [[PUBLIC]]
    from falkorchat.modelconfig import Overlay, ProviderCatalog

    gateway = ModelGateway(
        ProviderCatalog({
            "paid": {"options": {"baseURL": "http://paid.example.com/v1"}},
            "hosted": {"options": {"baseURL": _here(stub)}},
        }, path="opencode.json"),
        Overlay({"roles": {"shop": {"models": ["paid/m", REF]}},
                 "models": {REF: {"price": PRICE}}}, path="models.json"),
        spend=dry_counter,
    )
    with pytest.raises(PaidCallBlockedError):
        gateway.llm("step", requested="shop").complete(MESSAGES)
    assert stub.requests == []


# ── said, and never bypassed ─────────────────────────────────────────────────


def test_the_server_says_at_start_that_paid_models_are_blocked(
    dry_counter, usual_counter, caplog
):
    usual_counter.check(start=True)
    assert "Test spending record" not in caplog.text
    dry_counter.check()
    assert "Test spending record" not in caplog.text
    dry_counter.check(start=True)
    said = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert [r.getMessage() for r in said] == ["Test spending record: paid models are blocked"]


def test_a_gateway_built_without_a_counter_is_blocked_too(net, monkeypatch, tmp_path):
    """The development server and the scripts count nothing; the variable still holds."""
    net.names["paid.example.com"] = [[PUBLIC]]
    opencode = tmp_path / "opencode.json"
    opencode.write_text(
        '{"provider": {"hosted": {"options": {"baseURL": "http://paid.example.com/v1"}}}}'
    )
    monkeypatch.setattr(config, "OPENCODE_CONFIG_PATH", str(opencode))
    monkeypatch.setattr(config, "SPEND_DB", str(tmp_path / "x.test.sqlite3"))
    with pytest.raises(PaidCallBlockedError):
        ModelGateway.from_env().llm("step", requested=REF).complete(MESSAGES)
    monkeypatch.setattr(config, "SPEND_DB", str(tmp_path / "x.sqlite3"))
    with pytest.raises(ProviderCallError):
        ModelGateway.from_env().llm("step", requested=REF).complete(MESSAGES)
    assert net.reached == [PUBLIC]
    assert not (tmp_path / "x.sqlite3").exists()
    assert spend.is_test_record(tmp_path / "x.test.sqlite3")
