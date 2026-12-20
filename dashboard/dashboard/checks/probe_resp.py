"""Raw-RESP liveness probe (plan 3.3) and the finding helpers every probe shares.

Sends the single inline command `PING\r\n` to a TCP port and reads one reply line. No
credential is ever sent or read: an authenticated server answering `-NOAUTH` is alive.
"""

from __future__ import annotations

import logging
import socket
import time
from collections.abc import Callable

from dashboard.config import Config
from dashboard.model import CheckResult, Finding, ReasonClass

LOG = logging.getLogger("dashboard.probe")

# Fixed wording per class: the only text about a failure that may leave the process.
HINTS: dict[str, str] = {
    "timeout": "no answer in time",
    "refused": "connection refused or unreachable",
    "bad-reply": "unexpected reply",
    "loading": "service is still loading",
    "http-5xx": "service answered a server error",
    "image-not-built": "cypher-mcp image not built: run cypher-mcp/build.sh",
    "docker-unreachable": "docker CLI or daemon not reachable (see the README)",
    "command-changed": ".mcp.json cypher command no longer has the known shape",
    "invalid-config": "invalid host or port in the MCP configuration",
    "unexpected": "probe failed unexpectedly (see the service log)",
}


def healthy_result(source: str, clock: Callable[[], float] = time.monotonic) -> CheckResult:
    return CheckResult(source=source, observed_at=clock(), findings=(), unreadable=None)


def unhealthy_result(
    source: str, reason: ReasonClass, clock: Callable[[], float] = time.monotonic
) -> CheckResult:
    """A probe that ran and got a bad answer: one health finding carrying a reason class."""
    finding = Finding.create(
        area="health",
        kind="service-unhealthy",
        key=source,
        title=f"{source} is unhealthy: {reason}",
        source=source,
        detail={"reason": reason, "hint": HINTS.get(reason, "")},
    )
    return CheckResult(source=source, observed_at=clock(), findings=(finding,), unreadable=None)


def classify_reply(line: bytes, accept_noauth: bool) -> ReasonClass | None:
    """None means healthy."""
    text = line.rstrip(b"\r\n")
    if text == b"+PONG":
        return None
    if text.startswith(b"-LOADING"):
        return "loading"
    if text.startswith(b"-NOAUTH") and accept_noauth:
        return None
    return "bad-reply"


class RespProbe:
    areas = ("health",)

    def __init__(
        self,
        source: str,
        host: str,
        port: int,
        *,
        accept_noauth: bool = False,
        depends_on: tuple[str, ...] = (),
        timeout_s: float = 12.0,
        io_timeout_s: float = 3.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.source = source
        self.host = host
        self.port = port
        self.accept_noauth = accept_noauth
        self.depends_on = depends_on
        self.timeout_s = timeout_s
        self.io_timeout_s = io_timeout_s
        self._clock = clock

    def _read_line(self) -> bytes:
        deadline = time.monotonic() + self.io_timeout_s
        with socket.create_connection((self.host, self.port), timeout=self.io_timeout_s) as sock:
            sock.sendall(b"PING\r\n")
            buf = b""
            while b"\n" not in buf and len(buf) < 512:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("no reply line before the deadline")
                sock.settimeout(remaining)
                chunk = sock.recv(512)
                if not chunk:
                    break
                buf += chunk
            return buf

    def run(self) -> CheckResult:
        try:
            line = self._read_line()
        except TimeoutError as exc:
            return self._fail("timeout", repr(exc))
        except (ConnectionResetError, BrokenPipeError, ConnectionAbortedError) as exc:
            return self._fail("bad-reply", repr(exc))  # connected, then dropped without a reply
        except OSError as exc:  # refused, unreachable, unresolvable
            return self._fail("refused", repr(exc))
        except Exception as exc:  # noqa: BLE001 - a probe never raises
            LOG.exception("%s probe crashed", self.source)
            return self._fail("unexpected", repr(exc))
        reason = classify_reply(line, self.accept_noauth)
        if reason is None:
            return healthy_result(self.source, self._clock)
        return self._fail(reason, repr(line[:200]))

    def _fail(self, reason: ReasonClass, raw: str) -> CheckResult:
        LOG.warning(
            "%s probe %s:%s unhealthy (%s): %s", self.source, self.host, self.port, reason, raw
        )
        return unhealthy_result(self.source, reason, self._clock)


def falkordb_dev_probe(cfg: Config) -> RespProbe:
    return RespProbe(
        "falkordb-dev", cfg.falkordb_dev_host, cfg.falkordb_dev_port, timeout_s=cfg.check_timeout_s
    )


def ccg_probe(cfg: Config) -> RespProbe:
    """`ccg-falkordb` requires a password: `-NOAUTH` is alive and serving."""
    return RespProbe(
        "ccg-falkordb",
        cfg.ccg_host,
        cfg.ccg_port,
        accept_noauth=True,
        timeout_s=cfg.check_timeout_s,
    )
