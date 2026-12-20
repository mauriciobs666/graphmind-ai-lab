"""HTTP health probe for falkor-chat (plan 3.3): `GET <url>/health`, healthy on 200."""

from __future__ import annotations

import http.client
import logging
import socket
import threading
import time
from collections.abc import Callable
from urllib.parse import urlsplit

from dashboard.checks.probe_resp import healthy_result, unhealthy_result
from dashboard.config import Config
from dashboard.model import CheckResult, ReasonClass

LOG = logging.getLogger("dashboard.probe")


class HttpHealthProbe:
    areas = ("health",)

    def __init__(
        self,
        source: str,
        url: str,
        *,
        depends_on: tuple[str, ...] = (),
        timeout_s: float = 12.0,
        io_timeout_s: float = 4.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.source = source
        self.url = url
        self.depends_on = depends_on
        self.timeout_s = timeout_s
        self.io_timeout_s = io_timeout_s
        self._clock = clock

    def _status(self) -> int:
        parts = urlsplit(self.url)
        if parts.scheme != "http" or not parts.hostname:
            raise ValueError("not an http URL")
        # http.client, not urllib: no proxy-from-environment, no redirect following.
        conn = http.client.HTTPConnection(
            parts.hostname, parts.port or 80, timeout=self.io_timeout_s
        )
        box: dict[str, object] = {}

        def work() -> None:
            try:
                conn.request(
                    "GET",
                    parts.path.rstrip("/") + "/health",
                    headers={"Connection": "close", "User-Agent": "dashboard-probe"},
                )
                box["status"] = conn.getresponse().status
            except BaseException as exc:  # noqa: BLE001 - re-raised in the caller's thread
                box["exc"] = exc

        # The socket timeout is per operation, so a reply dribbled byte by byte never trips
        # it: the overall deadline is enforced here, and the stuck worker is unblocked.
        worker = threading.Thread(target=work, daemon=True)
        worker.start()
        worker.join(self.io_timeout_s)
        if worker.is_alive():
            sock = conn.sock
            if sock is not None:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
            worker.join(1.0)  # shutdown unblocks its recv; then the fd can be released
            conn.close()
            raise TimeoutError("no complete reply before the deadline")
        conn.close()
        if "exc" in box:
            raise box["exc"]  # type: ignore[misc]
        return int(box["status"])  # type: ignore[call-overload]

    def run(self) -> CheckResult:
        try:
            status = self._status()
        except ValueError as exc:
            return self._fail("invalid-config", repr(exc))
        except TimeoutError as exc:
            return self._fail("timeout", repr(exc))
        except http.client.HTTPException as exc:
            return self._fail("bad-reply", repr(exc))
        except OSError as exc:
            return self._fail("refused", repr(exc))
        except Exception as exc:  # noqa: BLE001 - a probe never raises
            LOG.exception("%s probe crashed", self.source)
            return self._fail("unexpected", repr(exc))
        if status == 200:
            return healthy_result(self.source, self._clock)
        return self._fail("http-5xx" if 500 <= status < 600 else "bad-reply", f"HTTP {status}")

    def _fail(self, reason: ReasonClass, raw: str) -> CheckResult:
        LOG.warning("%s probe %s unhealthy (%s): %s", self.source, self.url, reason, raw)
        return unhealthy_result(self.source, reason, self._clock)


def falkor_chat_probe(cfg: Config) -> HttpHealthProbe:
    return HttpHealthProbe(
        "falkor-chat",
        cfg.falkor_chat_url,
        depends_on=("falkordb-dev",),
        timeout_s=cfg.check_timeout_s,
    )
