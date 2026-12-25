"""``structured.exchange``'s two additions for the simple key mode (docs/plans/simple-hosted-key.md §3.5): extra headers, whose values no
printed local variable shows, and the status of a reply that was not taken in full."""
from __future__ import annotations

import socket

from broker_helpers import Upstream, http_reply
from ccg.broker import framing, structured
from simple_key_helpers import random_key, real_private_folder_untouched  # noqa: F401

PLAIN = (b"POST /p HTTP/1.1\r\nHost: h:1\r\nContent-Type: application/json\r\nContent-Length: 2\r\nAccept: application/json\r\n"
         b"Accept-Encoding: identity\r\nUser-Agent: ccg-broker/1\r\n")


def test_without_extra_headers_the_request_is_the_fixed_one():
    got = structured.build_request("POST", "/p", "h:1", b"{}")
    assert got == PLAIN + b"\r\n{}" and type(got) is bytes


def test_extra_headers_follow_the_fixed_ones_and_the_request_does_not_show_itself():
    got = structured.build_request("POST", "/p", "h:1", b"{}", {"x-one": "1", "x-two": "b c"})
    assert got == PLAIN + b"x-one: 1\r\nx-two: b c\r\n\r\n{}"
    assert "b c" not in repr(got) and "b c" not in repr(got[:-1])  # some printers cut a long value first


def sent(port, headers):
    return structured.exchange("http", "127.0.0.1", port, "127.0.0.1", "POST", "/p", b"{}", extra_headers=headers)


def test_the_extra_headers_are_sent():
    up = Upstream(http_reply())
    try:
        assert sent(up.port, {"x-one": "1"}).status == 200
        assert b"\r\nx-one: 1\r\n" in up.requests[0].partition(b"\r\n\r\n")[0] + b"\r\n"
    finally:
        up.close()


def test_no_local_variable_shows_an_extra_header_while_it_is_sent_or_answered():
    key, seen = random_key(), []

    class Stop(BaseException):
        pass

    class Sock:
        def __init__(self, at):
            self.at = at

        def settimeout(self, value):
            pass

        def close(self):
            pass

        def sendall(self, data):
            assert key.encode() in bytes(data)
            if self.at == "send":
                raise Stop

        def recv(self, n):
            raise Stop

    for at in ("send", "receive"):
        try:
            structured.exchange("http", "h", 1, "h", "POST", "/p", b"{}", extra_headers={"x-api-key": Hidden(key)}, connect=lambda *a, **k: Sock(at))
        except Stop as exc:
            tb = exc.__traceback__.tb_next
            while tb:
                if tb.tb_frame.f_code.co_filename == structured.__file__:
                    seen.append(at)
                    assert key[:12] not in repr(tb.tb_frame.f_locals)
                tb = tb.tb_next
    assert {"send", "receive"} == set(seen)


class Hidden(str):
    def __repr__(self):
        return "<hidden>"


def test_a_reply_not_taken_in_full_names_its_status(monkeypatch):
    monkeypatch.setattr(framing, "MAX_RESPONSE_BYTES", 70_000)  # more than one read, so the head is seen
    up = Upstream(http_reply(200, b"x" * 100_000))
    try:
        ex = sent(up.port, {})
    finally:
        up.close()
    assert (ex.close_reason, ex.status, ex.body, ex.head_status) == ("response-too-large", None, None, 200)


def test_a_call_without_an_answer_has_no_status_at_all():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ex = sent(port, {})
    assert (ex.close_reason, ex.status, ex.head_status) == ("upstream-error", None, None)
