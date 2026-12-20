"""Local fake servers for the probe tests: a raw TCP server and an HTTP status server."""

from __future__ import annotations

import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def free_port() -> int:
    """A port nobody listens on (bound then closed)."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class FakeTcp:
    """Accepts connections; `mode` is 'reply' (send `reply` after one line), 'silent' (accept,
    read, never answer) or 'close' (accept and close). Records every byte received."""

    def __init__(self, mode: str = "reply", reply: bytes = b"+PONG\r\n") -> None:
        self.mode, self.reply = mode, reply
        self.received: list[bytes] = []
        self._srv = socket.socket()
        self._srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._srv.bind(("127.0.0.1", 0))
        self._srv.listen(16)
        self.port = self._srv.getsockname()[1]
        self._conns: list[socket.socket] = []
        self._stop = False
        self._t = threading.Thread(target=self._accept, daemon=True)
        self._t.start()

    def _accept(self) -> None:
        while not self._stop:
            try:
                conn, _ = self._srv.accept()
            except OSError:
                return
            self._conns.append(conn)
            threading.Thread(target=self._serve, args=(conn,), daemon=True).start()

    def _serve(self, conn: socket.socket) -> None:
        try:
            if self.mode == "close":
                conn.close()
                return
            data = conn.recv(4096)
            self.received.append(data)
            if self.mode == "reply":
                conn.sendall(self.reply)
        except OSError:
            pass

    def close(self) -> None:
        self._stop = True
        self._srv.close()
        for c in self._conns:
            try:
                c.close()
            except OSError:
                pass

    def __enter__(self) -> FakeTcp:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class FakeHttp:
    """HTTP server answering every GET with `status` and `body`; records (method, path)."""

    def __init__(self, status: int = 200, body: bytes = b'{"status":"ok"}') -> None:
        outer = self
        self.requests: list[tuple[str, str]] = []
        self.request_lines: list[str] = []  # the raw request line, before any path cleanup

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                outer.requests.append(("GET", self.path))
                outer.request_lines.append(self.requestline)
                self.send_response(status)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args: object) -> None:
                pass

        self._srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._srv.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        threading.Thread(target=self._srv.serve_forever, daemon=True).start()

    def close(self) -> None:
        self._srv.shutdown()
        self._srv.server_close()

    def __enter__(self) -> FakeHttp:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
