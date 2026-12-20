"""The `coordination` check: one source, two areas (waiting, execution), plan 3.4 / D4b.

One cycle opens the coordination graph through `readonly.connect_readonly` (the only door,
read-only), reads the work-item registry without lock or write (`identity_ro`), and composes
`collect_waiting`, `collect_blocked` and `collect_drift`. Any failure (graph refusing or hung,
registry unreadable, anything unexpected) returns an **unreadable** result carrying one closed
`ReasonClass`, which `compose` turns into a counted notice in both areas, so neither ever
looks empty or clear while its source is down. The raw exception text goes to the log only.

Exceptions are classified by `redis`'s types (the transport `falkordb` rides on); a connection
is only ever opened by `readonly.connect_readonly`.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

import redis.exceptions as redis_exc
from coordgraph.identity import Identity

from dashboard.checks.blocked import SourceUnreadable, collect_blocked
from dashboard.checks.drift import collect_drift
from dashboard.checks.waiting import collect_waiting
from dashboard.identity_ro import ReadOnlyIdentity
from dashboard.model import AreaId, CheckResult, Finding, ReasonClass
from dashboard.readonly import connect_readonly

log = logging.getLogger("dashboard.coordination")

SOURCE = "coordination"
AREAS: tuple[AreaId, ...] = ("waiting", "execution")
DEFAULT_KEY = "coordination"


class IdentityReader(Protocol):
    def load(self) -> Identity: ...


def reason_for(exc: BaseException) -> ReasonClass:
    """Map an exception to a fixed reason class; the text never leaves the process."""
    if isinstance(exc, SourceUnreadable):
        return exc.reason
    if isinstance(exc, (TimeoutError, redis_exc.TimeoutError)):
        return "timeout"
    if isinstance(exc, (ConnectionError, redis_exc.RedisError)):
        return "graph-unreadable"
    return "unexpected"


class CoordinationCheck:
    source = SOURCE
    areas = AREAS
    depends_on: tuple[str, ...] = ()  # correlation never crosses areas (plan 3.3)

    def __init__(
        self,
        repo_root: Path | str,
        host: str,
        port: int,
        key: str = DEFAULT_KEY,
        timeout_s: float = 12.0,
        *,
        connect: Callable[[str, int, str], Any] = connect_readonly,
        identity: IdentityReader | None = None,
        wilib_root: Path | str | None = None,
    ) -> None:
        self.repo_root = Path(repo_root)
        self.host, self.port, self.key = host, port, key
        self.timeout_s = timeout_s
        self._connect = connect
        # raises at construction when `wilib` does not come from the pinned directory
        self._identity: IdentityReader = identity or ReadOnlyIdentity(self.repo_root, wilib_root)

    def _collect(self) -> tuple[list[Finding], tuple[str, ...]]:
        graph = self._connect(self.host, self.port, self.key)
        identity = self._identity.load()
        waiting = collect_waiting(graph, self.repo_root)
        blocked = collect_blocked(graph, identity)  # raises when the registry is degraded
        drifted = collect_drift(graph, self.repo_root, require_populated=True)
        return [*waiting, *blocked.findings, *drifted], blocked.coverage

    def run(self) -> CheckResult:
        try:
            findings, coverage = self._collect()
        except Exception as exc:  # noqa: BLE001 - every failure degrades visibly, none escapes
            log.warning("coordination unreadable: %s: %s", type(exc).__name__, exc)
            return CheckResult(SOURCE, time.monotonic(), (), reason_for(exc))
        return CheckResult(SOURCE, time.monotonic(), tuple(findings), None, coverage)
