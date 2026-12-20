"""The HTTP server (plan 3.6): stdlib, one process, GET/HEAD only.

Routes: `GET /` and `/static/<file>` (the page, from `web/`; static rules: a flat name only, no
subdirectory, no leading dot or traversal, extension in an allowlist, otherwise 404; query strings
are ignored; absolute-form request targets (`GET http://h/x`) are routed by path and still
Host-checked), `GET /api/state` (the composed
snapshot, composed per request), `GET /healthz` (200, or 503 when the snapshot is stale).

Every response, error responses included, carries the same security headers. Every request
passes the Host allowlist first (DNS-rebinding defence). Availability controls: total and
per-source-IP connection caps answered without a handler thread, a short header-read timeout,
a full-request timeout, and `Connection: close` everywhere.

`Watchdog` is the 120 s dead-poller exit rule; D7 wires both into the process.
"""

from __future__ import annotations

import ipaddress
import json
import logging
import os
import re
import socket
import threading
import time
from collections.abc import Callable, Mapping
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from dashboard.model import CheckResult, ComposeFn, ResultStore, Snapshot

log = logging.getLogger("dashboard.server")

DEFAULT_WEB_DIR = Path(__file__).resolve().parent / "web"
DEFAULT_MAX_CONNECTIONS = 32
DEFAULT_MAX_PER_IP = 12  # one device with several tabs and speculative sockets (plan N3)
HEADER_TIMEOUT_S = 3.0  # reading the request line and headers
REQUEST_TIMEOUT_S = 10.0  # the rest of a request
EXIT_AFTER_S = 120.0  # no fresh result for this long: the process exits (plan 3.6)

SECURITY_HEADERS: tuple[tuple[str, str], ...] = (
    ("Cache-Control", "no-store"),
    ("X-Content-Type-Options", "nosniff"),
    (
        "Content-Security-Policy",
        "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
    ),
    ("Referrer-Policy", "no-referrer"),
    ("Cross-Origin-Resource-Policy", "same-origin"),
    ("Connection", "close"),
)

_CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json",
    ".svg": "image/svg+xml",
    ".ico": "image/x-icon",
    ".png": "image/png",
}
_STATIC_NAME = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._-]*$")
_PORT = re.compile(r"^[0-9]{1,5}$")


def allowed_host_names(extra: tuple[str, ...] = (), hostname: str | None = None) -> frozenset[str]:
    """Names (not IP literals) a Host header may carry: localhost, this machine, the allowlist."""
    own = (socket.gethostname() if hostname is None else hostname).strip().lower()
    names = {"localhost"}
    if own:
        names.update({own, own + ".local"} if not own.endswith(".local") else {own})
    names.update(h.strip().lower() for h in extra if h.strip())
    return frozenset(names)


def _is_ip(text: str) -> bool:
    try:
        ipaddress.ip_address(text)
    except ValueError:
        return False
    return True


def host_allowed(value: str | None, names: frozenset[str]) -> bool:
    """True when a single `Host` header value names an IP literal or an allowed name.

    The literal test is `ipaddress.ip_address` on the host part, never a prefix match. The port
    is split off with `rpartition`; it must be 1-5 digits and in range, and does not change the
    verdict. Names compare case-folded and exactly (`localhost.` is not `localhost`).
    """
    if not value or value != value.strip() or any(c in value for c in " \t\r\n,/@\\"):
        return False
    if value.startswith("["):
        inner, bracket, rest = value[1:].partition("]")
        if not bracket or (rest and not (rest[0] == ":" and _valid_port(rest[1:]))):
            return False
        try:
            return ipaddress.ip_address(inner).version == 6
        except ValueError:
            return False
    if _is_ip(value):  # bare IPv6 (no port is possible) or bare IPv4
        return True
    name, colon, port = value.rpartition(":")
    if not colon:
        name = value
    elif not _valid_port(port):
        return False
    name = name.lower()
    return _is_ip(name) or name in names


def _valid_port(text: str) -> bool:
    return bool(_PORT.match(text)) and 1 <= int(text) <= 65535


def _client_key(address: tuple) -> str:
    host = address[0]
    try:
        ip = ipaddress.ip_address(host.split("%")[0])
    except ValueError:
        return host
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        return str(ip.ipv4_mapped)
    return str(ip)


def _head(status: int, length: int, content_type: str, extra: tuple[tuple[str, str], ...]) -> bytes:
    phrase = HTTPStatus(status).phrase
    lines = [f"HTTP/1.1 {status} {phrase}", f"Content-Type: {content_type}"]
    lines.append(f"Content-Length: {length}")
    lines += [f"{k}: {v}" for k, v in (*SECURITY_HEADERS, *extra)]
    return ("\r\n".join(lines) + "\r\n\r\n").encode("latin-1")


class DashboardServer(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 64

    def __init__(
        self,
        address: tuple[str, int],
        store: ResultStore,
        compose: ComposeFn,
        *,
        allowed_hosts: tuple[str, ...] = (),
        hostname: str | None = None,
        web_dir: Path = DEFAULT_WEB_DIR,
        max_connections: int = DEFAULT_MAX_CONNECTIONS,
        max_per_ip: int = DEFAULT_MAX_PER_IP,
        header_timeout_s: float = HEADER_TIMEOUT_S,
        request_timeout_s: float = REQUEST_TIMEOUT_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.store = store
        self.compose = compose
        self.host_names = allowed_host_names(allowed_hosts, hostname)
        self.web_dir = Path(web_dir)
        self.max_connections = max_connections
        self.max_per_ip = max_per_ip
        self.header_timeout_s = header_timeout_s
        self.request_timeout_s = request_timeout_s
        self.clock = clock
        self._lock = threading.Lock()
        self._total = 0
        self._per_ip: dict[str, int] = {}
        if ":" in address[0]:
            self.address_family = socket.AF_INET6
        super().__init__(address, _Handler)

    # -- snapshot ----------------------------------------------------------------------
    def snapshot(self) -> Snapshot:
        return self.compose(self.store.latest(), self.store.sources(), self.clock())

    # -- connection caps: refused before any handler thread exists ------------------------
    def process_request(self, request, client_address) -> None:  # type: ignore[override]
        key = _client_key(client_address)
        with self._lock:
            over = (
                self._total >= self.max_connections or self._per_ip.get(key, 0) >= self.max_per_ip
            )
            if not over:
                self._total += 1
                self._per_ip[key] = self._per_ip.get(key, 0) + 1
        if over:
            self._refuse(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._release(key)
            raise

    def process_request_thread(self, request, client_address) -> None:  # type: ignore[override]
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._release(_client_key(client_address))

    def _release(self, key: str) -> None:
        with self._lock:
            self._total -= 1
            left = self._per_ip.get(key, 1) - 1
            if left <= 0:
                self._per_ip.pop(key, None)
            else:
                self._per_ip[key] = left

    def _refuse(self, request: socket.socket) -> None:
        body = b"busy\n"
        try:
            request.settimeout(1.0)
            request.sendall(
                _head(503, len(body), "text/plain; charset=utf-8", (("Retry-After", "5"),)) + body
            )
        except OSError:
            pass
        finally:
            self.shutdown_request(request)

    def handle_error(self, request, client_address) -> None:  # type: ignore[override]
        log.debug("request from %s failed", client_address, exc_info=True)


class _Handler(BaseHTTPRequestHandler):
    server: DashboardServer
    protocol_version = "HTTP/1.1"
    timeout = REQUEST_TIMEOUT_S

    def version_string(self) -> str:
        return "dashboard"

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        log.debug("%s %s", self.address_string(), format % args)

    # -- timeouts: whole-connection deadlines, not just per-recv ----------------------------
    # A socket timeout restarts on every byte, so a client dripping one header byte at a time
    # would hold a slot forever. A timer shuts the socket down at the deadline instead: one for
    # reading the head, a second for the rest of the request (the response write included).
    def setup(self) -> None:
        self.timeout = self.server.request_timeout_s
        super().setup()
        self.connection.settimeout(self.server.header_timeout_s)
        self._deadline: threading.Timer | None = None
        self._arm(self.server.header_timeout_s)

    def _arm(self, seconds: float) -> None:
        self._disarm()
        sock = self.connection

        def expire() -> None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

        self._deadline = threading.Timer(seconds, expire)
        self._deadline.daemon = True
        self._deadline.start()

    def _disarm(self) -> None:
        if self._deadline is not None:
            self._deadline.cancel()
            self._deadline = None

    def parse_request(self) -> bool:
        ok = super().parse_request()
        self.connection.settimeout(self.server.request_timeout_s)
        self._arm(self.server.request_timeout_s)
        return ok

    def finish(self) -> None:
        self._disarm()
        super().finish()

    # -- responses: one path, so the headers are on every one ------------------------------
    def _respond(
        self,
        status: int,
        body: bytes,
        content_type: str = "text/plain; charset=utf-8",
        extra: tuple[tuple[str, str], ...] = (),
    ) -> None:
        self.close_connection = True
        head = _head(status, len(body), content_type, extra)
        try:
            self.wfile.write(head)
            if getattr(self, "command", None) != "HEAD":
                self.wfile.write(body)
            self.wfile.flush()
        except OSError:
            log.debug("client went away before the response was written")

    def send_error(self, code, message=None, explain=None) -> None:  # type: ignore[override]
        if code == HTTPStatus.NOT_IMPLEMENTED:  # an unknown method is still "not GET/HEAD"
            code = HTTPStatus.METHOD_NOT_ALLOWED
        extra = (("Allow", "GET, HEAD"),) if code == HTTPStatus.METHOD_NOT_ALLOWED else ()
        self._respond(int(code), (HTTPStatus(code).phrase + "\n").encode(), extra=extra)

    # -- routing -----------------------------------------------------------------------
    def _host_ok(self) -> bool:
        values = self.headers.get_all("Host") or []
        return len(values) == 1 and host_allowed(values[0], self.server.host_names)

    def _handle(self) -> None:
        if not self._host_ok():
            self.send_error(HTTPStatus.MISDIRECTED_REQUEST)
            return
        path = urlsplit(self.path).path
        try:
            if path == "/api/state":
                self._json(self.server.snapshot())
            elif path == "/healthz":
                stale = bool(self.server.snapshot()["stale"])
                self._json({"status": "stale" if stale else "ok"}, 503 if stale else 200)
            elif path == "/":
                self._static("index.html")
            elif path == "/favicon.ico":
                self._respond(204, b"")
            elif path.startswith("/static/"):
                self._static(path[len("/static/") :])
            else:
                self.send_error(HTTPStatus.NOT_FOUND)
        except Exception:
            log.exception("handler failed for %s", path)
            self._respond(500, b"internal error\n")

    def _json(self, payload: object, status: int = 200) -> None:
        self._respond(status, json.dumps(payload).encode(), "application/json")

    def _static(self, name: str) -> None:
        suffix = Path(name).suffix.lower()
        file = self.server.web_dir / name
        if not _STATIC_NAME.match(name) or suffix not in _CONTENT_TYPES or not file.is_file():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        self._respond(200, file.read_bytes(), _CONTENT_TYPES[suffix])

    def do_GET(self) -> None:  # noqa: N802
        self._handle()

    def do_HEAD(self) -> None:  # noqa: N802
        self._handle()

    def _not_allowed(self) -> None:
        if not self._host_ok():
            self.send_error(HTTPStatus.MISDIRECTED_REQUEST)
        else:
            self.send_error(HTTPStatus.METHOD_NOT_ALLOWED)

    do_POST = do_PUT = do_PATCH = do_DELETE = do_OPTIONS = _not_allowed  # noqa: N815


# -- dead-poller exit rule ---------------------------------------------------------------
class Watchdog:
    """Exit non-zero when the oldest result is older than `limit_s` (systemd then restarts).

    Age is measured from each result's `observed_at`, or from process start for a source with
    no result yet, so a slow first cycle never loops restarts. A timed-out check is re-stamped
    fresh each cycle by the scheduler, so a hung dependency does not trigger it; only a dead
    poller does.
    """

    def __init__(
        self,
        store: ResultStore,
        *,
        start: float,
        limit_s: float = EXIT_AFTER_S,
        clock: Callable[[], float] = time.monotonic,
        on_expire: Callable[[float], None] | None = None,
    ) -> None:
        self.store = store
        self.start = start
        self.limit_s = limit_s
        self.clock = clock
        self.on_expire = on_expire or _exit_process
        self._stop = threading.Event()

    def oldest_age(self, now: float) -> float:
        results: Mapping[str, CheckResult] = self.store.latest()
        sources = self.store.sources()
        stamps = [results[s].observed_at if s in results else self.start for s in sources]
        stamps += [r.observed_at for s, r in results.items() if s not in sources]
        return now - min(stamps, default=self.start)

    def expired(self, now: float | None = None) -> bool:
        return self.oldest_age(self.clock() if now is None else now) > self.limit_s

    def check(self) -> bool:
        now = self.clock()
        age = self.oldest_age(now)
        if age > self.limit_s:
            self.on_expire(age)
            return True
        return False

    def start_thread(self, interval_s: float = 5.0) -> threading.Thread:
        def loop() -> None:
            while not self._stop.wait(interval_s):
                try:
                    if self.check():
                        return
                except Exception:  # the rule must outlive a failing read or callback
                    log.exception("watchdog check failed; continuing")

        thread = threading.Thread(target=loop, name="dashboard-watchdog", daemon=True)
        thread.start()
        return thread

    def stop(self) -> None:
        self._stop.set()


def _exit_process(age: float) -> None:
    log.critical("no fresh result for %.0f s: exiting so the service manager restarts it", age)
    logging.shutdown()
    os._exit(1)
