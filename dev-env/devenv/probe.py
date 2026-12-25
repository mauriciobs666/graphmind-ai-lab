"""Asking a service that `identity` has found to be ours whether it answers. No proxy is used."""

from __future__ import annotations

import http.client
import socket

HOST = "127.0.0.1"


def redis(port: int, *command: str, timeout_s: float) -> str:
    """The first line of the reply, or "" when there was none in time."""
    request = f"*{len(command)}\r\n" + "".join(f"${len(w)}\r\n{w}\r\n" for w in command)
    try:
        with socket.create_connection((HOST, port), timeout=timeout_s) as s:
            s.sendall(request.encode())
            reply = b""
            while b"\n" not in reply:
                got = s.recv(4096)
                if not got:
                    return ""
                reply += got
    except OSError:
        return ""
    return reply.split(b"\r\n", 1)[0].decode(errors="replace")[:200]


def http_get(port: int, path: str, timeout_s: float) -> tuple[int, bytes] | None:
    """Status and body, or None without an answer. A busy server may take 30 s: one long read is
    right, because short ones would only queue behind each other."""
    connection = http.client.HTTPConnection(HOST, port, timeout=timeout_s)
    try:
        connection.request("GET", path)
        reply = connection.getresponse()
        return reply.status, reply.read(65536)
    except (OSError, http.client.HTTPException):
        return None
    finally:
        connection.close()
