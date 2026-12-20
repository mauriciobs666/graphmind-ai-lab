"""The only door to the coordination graph: reads, nothing else (plan 3.4, AC-6).

`ReadOnlyGraph` exposes `ro_query` and no other method: no `query`, no `delete`, no attribute
passthrough. It forwards to `GRAPH.RO_QUERY`, which the server itself refuses for any write
statement, so the guarantee has two independent layers (no write method here, no write accepted
there). coordgraph's read code (views, needs view, drift check) takes a graph and calls
`ro_query` only; this wrapper is what it is handed.

The sole other thing this module does is open the connection with bounded socket timeouts, so
a refusing or silent server surfaces as an exception within seconds instead of hanging a cycle.
This is one of the two modules allowed to import `falkordb` (the import guard of D4a).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

SOCKET_TIMEOUT_S = 5.0
CONNECT_TIMEOUT_S = 2.0
QUERY_TIMEOUT_MS = 8000  # server-side bound per statement; the check budget is 12 s


class ReadOnlyGraph:
    """A graph handle that can only run read-only queries."""

    __slots__ = ("_ro_query", "_timeout_ms")

    def __init__(self, graph: Any, query_timeout_ms: int | None = QUERY_TIMEOUT_MS) -> None:
        # Keep only the bound read method; no attribute of the wrapper names a write method.
        # (The bound method's `__self__` still reaches the graph: structural, in-process only.)
        object.__setattr__(self, "_ro_query", graph.ro_query)
        object.__setattr__(self, "_timeout_ms", query_timeout_ms)

    def ro_query(self, query: str, params: Mapping[str, Any] | None = None) -> Any:
        run: Callable[..., Any] = self._ro_query
        if self._timeout_ms is None:
            return run(query, dict(params) if params else None)
        return run(query, dict(params) if params else None, self._timeout_ms)

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("ReadOnlyGraph is immutable")


def connect_readonly(host: str, port: int, key: str) -> ReadOnlyGraph:
    """Open `key` on `host:port` with bounded timeouts and return the read-only handle."""
    from falkordb import FalkorDB  # noqa: PLC0415 - kept out of module import for offline use

    db = FalkorDB(
        host=host,
        port=port,
        socket_timeout=SOCKET_TIMEOUT_S,
        socket_connect_timeout=CONNECT_TIMEOUT_S,
    )
    return ReadOnlyGraph(db.select_graph(key))
