"""`ReadOnlyGraph`: reads only, no write method, no passthrough (plan 3.4 layers 1-2)."""

from __future__ import annotations

import socket
import threading
import time

import pytest
from graphfakes import FakeGraph

from dashboard.readonly import (
    QUERY_TIMEOUT_MS,
    SOCKET_TIMEOUT_S,
    ReadOnlyGraph,
    connect_readonly,
)

WRITES = [
    "CREATE (n:X)",
    "MATCH (n) DELETE n",
    "MERGE (n:X {a: 1})",
    "MATCH (n) SET n.a = 1",
]


def test_reads_are_forwarded_with_params_and_a_server_side_timeout():
    fake = FakeGraph()
    g = ReadOnlyGraph(fake)
    g.ro_query("MATCH (n) RETURN n", {"a": 1})
    assert fake.ro_calls == [("MATCH (n) RETURN n", {"a": 1}, QUERY_TIMEOUT_MS)]


def test_the_wrapper_has_no_write_entry_point_and_no_passthrough():
    g = ReadOnlyGraph(FakeGraph())
    assert not hasattr(g, "query")
    assert not hasattr(g, "delete")
    assert not hasattr(g, "__getattr__")
    public = {n for n in dir(g) if not n.startswith("_")}
    assert public == {"ro_query"}


def test_the_wrapper_cannot_be_given_new_attributes():
    g = ReadOnlyGraph(FakeGraph())
    with pytest.raises(AttributeError):
        g.query = lambda *a: None  # type: ignore[attr-defined]


@pytest.mark.parametrize("text", WRITES)
def test_write_text_through_ro_query_is_rejected_and_nothing_else_is_called(text):
    fake = FakeGraph()
    g = ReadOnlyGraph(fake)
    with pytest.raises(RuntimeError, match="rejected"):
        g.ro_query(text)
    assert fake.write_calls == []


# --- the timeouts that make a silent server an exception, not a hung cycle ----------------------


def test_the_query_timeout_is_8000_ms_literally():
    assert SOCKET_TIMEOUT_S == 5.0
    assert QUERY_TIMEOUT_MS == 8000
    fake = FakeGraph()
    ReadOnlyGraph(fake).ro_query("RETURN 1")
    assert fake.ro_calls[0][2] == 8000


def test_connect_passes_the_socket_and_connect_timeouts(monkeypatch):
    seen = {}

    class Stub:
        def __init__(self, **kw):
            seen.update(kw)

        def select_graph(self, key):
            return FakeGraph()

    import falkordb

    monkeypatch.setattr(falkordb, "FalkorDB", Stub)
    connect_readonly("h", 1, "k")
    assert seen["socket_timeout"] == 5.0 and seen["socket_connect_timeout"] == 2.0


def test_a_server_that_accepts_and_never_replies_raises_within_a_bounded_time():
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(5)
    outcome: dict[str, object] = {}

    def attempt():
        t = time.monotonic()
        try:
            connect_readonly("127.0.0.1", srv.getsockname()[1], "g").ro_query("RETURN 1")
        except Exception as exc:  # noqa: BLE001 - any exception is the point
            outcome["exc"] = exc
        outcome["elapsed"] = time.monotonic() - t

    worker = threading.Thread(target=attempt, daemon=True)
    worker.start()
    worker.join(8)
    srv.close()
    assert not worker.is_alive(), "a silent server hung the read: no socket timeout"
    assert "exc" in outcome and outcome["elapsed"] < 6.5
