"""Asking a service that `identity` has found to be ours whether it answers. No proxy is used.

Each limit covers the whole reply: a peer that sends a byte now and then does not outlast it.
"""

from __future__ import annotations

import contextlib
import http.client
import socket
import threading
from collections.abc import Iterator

from devenv.clock import Clock

HOST = "127.0.0.1"


def redis(port: int, *command: str, timeout_s: float) -> str:
    """The first line of the reply, or "" when there was none in time."""
    request = f"*{len(command)}\r\n" + "".join(f"${len(w)}\r\n{w}\r\n" for w in command)
    clock = Clock(max(timeout_s, 0.01))
    try:
        with socket.create_connection((HOST, port), timeout=clock.left()) as s:
            s.sendall(request.encode())
            reply = b""
            while b"\n" not in reply:
                if not (left := clock.left()):
                    return ""
                s.settimeout(left)
                got = s.recv(4096)
                if not got:
                    return ""
                reply += got
    except OSError:
        return ""
    return reply.split(b"\r\n", 1)[0].decode(errors="replace")[:200]


@contextlib.contextmanager
def _asked(host: str, port: int, path: str, timeout_s: float) -> Iterator[tuple]:
    """(the response, a list that is filled when the limit passed). `http.client` limits each read
    only, so a timer ends the connection."""
    clock, late = Clock(max(timeout_s, 0.01)), []
    connection = http.client.HTTPConnection(host, port, timeout=clock.left())

    def end() -> None:
        late.append(True)
        with contextlib.suppress(OSError):
            peer.shutdown(socket.SHUT_RDWR)
    timer = None
    try:
        connection.connect()
        peer = connection.sock  # kept: `http.client` lets go of it before the body is read
        timer = threading.Timer(clock.left(), end)
        timer.daemon = True
        timer.start()
        connection.request("GET", path)
        yield connection.getresponse(), late
    finally:
        if timer:
            timer.cancel()
        connection.close()


def http_get(port: int, path: str, timeout_s: float) -> tuple[int, bytes] | None:
    """Status and body, or None without an answer. A busy server may take 30 s: one long read is
    right, because short ones would only queue behind each other."""
    try:
        with _asked(HOST, port, path, timeout_s) as (reply, late):
            body = reply.read(65536)
            return None if late else (reply.status, body)
    except (OSError, http.client.HTTPException):
        return None


def speaks_http(host: str, port: int, path: str, timeout_s: float) -> bool:
    """Whether anything answers a GET, with whatever status."""
    try:
        with _asked(host, port, path, timeout_s) as (_, late):
            return not late
    except (OSError, http.client.HTTPException):
        return False
