"""What this server has unfinished, and the drain that stops it accepting more (GAL-F0080).

`work` counts three kinds of work, each from before it starts until it has ended, however it
ends:

  * `requests` — every request that is not a read, its background work included;
  * `mcpJobs`  — every background thread an MCP tool scheduled (`mcp._default_schedule`);
  * `sweep`    — a workflow sweep while it runs (`app._sweep_loop`).

With `FALKORCHAT_DRAIN_FILE` set (`config.DRAIN_FILE`) `/health` shows the counts, and while
that file exists the server refuses every request that is not a read and skips the sweep.
`dev-env stop` creates the file, waits for the counts to reach zero and only then stops the
server. A count that stays up makes every later stop ask; one that drops early loses work
silently. The order of the steps below matters for the second: work is counted **before** it
looks for the file, and `/health` looks for the file **before** it reads the counts, so
`draining` with zero counts means that nothing is running and nothing more will start.
"""

from __future__ import annotations

import asyncio
import os
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from starlette.responses import JSONResponse


class InFlight:
    """Counts of running work. The event loop, worker threads and MCP threads all use it."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counts = {"requests": 0, "mcpJobs": 0, "sweep": 0}

    def enter(self, kind: str) -> None:
        with self._lock:
            self._counts[kind] += 1

    def leave(self, kind: str) -> None:
        with self._lock:
            self._counts[kind] -= 1

    @contextmanager
    def track(self, kind: str) -> Iterator[None]:
        self.enter(kind)
        try:
            yield
        finally:
            self.leave(kind)

    def snapshot(self) -> dict[str, int]:
        """All counts at one moment: a request that hands its work to an MCP thread and ends
        is always in one of them."""
        with self._lock:
            return dict(self._counts)


# One per process, like the MCP tool set that `mcp.py` holds.
work = InFlight()


class Drain:
    """The file that asks this server to stop accepting work, for as long as it exists."""

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self._path = path

    def active(self) -> bool:
        return os.path.exists(self._path)

    def health_fields(self) -> dict[str, Any]:
        draining = self.active()  # before the counts: see the module docstring
        return {"inFlight": work.snapshot(), "draining": draining}


# An MCP call is a POST, whatever its tool does, so a drain refuses them all. The event stream
# that every connected MCP client keeps open is a GET: counted, no server would ever be idle.
_READ_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
_SETTLE_TURNS = 10


class InFlightMiddleware:
    """Counts every request that is not a read, and refuses it while draining.

    Plain ASGI: the wrapped call returns only when the response's background tasks have ended,
    also when the client has gone away.
    """

    def __init__(self, app: Any, drain: Drain) -> None:
        self._app = app
        self._drain = drain

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] != "http" or scope["method"] in _READ_METHODS:
            await self._app(scope, receive, send)
            return
        with work.track("requests"):
            if not self._drain.active():
                await self._app(scope, receive, send)
                # A client that gives up on an MCP call ends the request, not the tool: that
                # starts on the event loop just after (one turn later, measured) and blocks it
                # until it returns. So a few turns more keep the tool, and the moment in which
                # it schedules its jobs, inside this count.
                for _ in range(_SETTLE_TURNS):
                    await asyncio.sleep(0)
                return
        refusal = JSONResponse(status_code=503, content={
            "error": "ServerDraining",
            "detail": "This server is about to stop and accepts no new work. "
                      "Nothing was done for this request.",
        })
        await refusal(scope, receive, send)
