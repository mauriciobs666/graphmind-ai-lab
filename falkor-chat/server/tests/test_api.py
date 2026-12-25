"""REST contract tests via FastAPI TestClient against the live `ws:test` graph.

The app is built with `mount_mcp=False` (REST is what's under test; keeping the
FastMCP session manager out avoids its run-once-per-instance constraint) and a
context override pinning the tenant to `ws:test`.
"""

from __future__ import annotations

import itertools
import json

import pytest
from conftest import TEST_EMBEDDING_DIM
from fastapi.testclient import TestClient

from falkorchat import api as api_mod
from falkorchat import config, db
from falkorchat.app import create_app
from falkorchat.config import CallContext
from falkorchat.embedding import EmbeddingWorker
from falkorchat.ingestion import IngestionPipeline
from falkorchat.repository import Repository
from falkorchat.schemas import MAX_KEY_LEN
from falkorchat.services import DEMO_EXPECTED_DEFS, Services


@pytest.fixture()
def client(conn):
    services = Services(Repository(conn))
    Repository(conn).ensure_user("test", user_id="u1", display_name="Alice")
    app = create_app(
        services,
        context_provider=lambda: CallContext(ws="test", actor="u1"),
        mount_mcp=False,
    )
    return TestClient(app)


def _new_channel(client, name="general") -> str:
    return client.post("/channels", json={"name": name}).json()["channelId"]


def _new_thread(client, channel_id, title="hi") -> str:
    return client.post(
        f"/channels/{channel_id}/threads", json={"title": title}
    ).json()["threadId"]


def test_create_and_list_channels(client):
    r = client.post("/channels", json={"name": "general"})
    assert r.status_code == 201
    assert r.json()["name"] == "general"

    listed = client.get("/channels").json()
    assert [c["name"] for c in listed] == ["general"]


def test_create_and_list_threads(client):
    cid = _new_channel(client)
    r = client.post(f"/channels/{cid}/threads", json={"title": "topic"})
    assert r.status_code == 201

    listed = client.get(f"/channels/{cid}/threads").json()
    assert [t["title"] for t in listed] == ["topic"]


def test_post_and_read_messages(client):
    cid = _new_channel(client)
    tid = _new_thread(client, cid)

    r = client.post(f"/threads/{tid}/messages", json={"text": "hello"})
    assert r.status_code == 201
    mid = r.json()["msgId"]

    msgs = client.get(f"/threads/{tid}/messages").json()
    assert [m["text"] for m in msgs] == ["hello"]

    # msgId is workspace-global; the flat lookup resolves it without a thread scope.
    one = client.get(f"/messages/{mid}")
    assert one.status_code == 200
    assert one.json()["text"] == "hello"


def test_post_message_mention_parity(client, conn):
    # seed a mention target in the same live ws:test graph
    Repository(conn).ensure_user("test", user_id="u2", display_name="Bob")

    cid = _new_channel(client)
    tid = _new_thread(client, cid)

    ok = client.post(f"/threads/{tid}/messages", json={"text": "hi", "mentions": ["u2"]})
    assert ok.status_code == 201

    bad = client.post(f"/threads/{tid}/messages", json={"text": "x", "mentions": ["ghost"]})
    assert bad.status_code == 400
    assert bad.json()["error"] == "UnknownMemberError"



# ── K-094 message quoting (REST) ────────────────────────────────────────────────

_QUOTE_DETAIL = (
    "quoted message {q!r} is not a message in thread {t!r}; "
    "nothing was posted. Retry without the quote, or quote the msgId of a message "
    "read from this thread."
)


def test_post_message_with_quote_writes_and_reads_back_quoted_id(client):
    cid = _new_channel(client)
    tid = _new_thread(client, cid)
    m1 = client.post(f"/threads/{tid}/messages", json={"text": "one"}).json()["msgId"]

    r = client.post(f"/threads/{tid}/messages", json={"text": "re: one", "quotedId": m1})

    assert r.status_code == 201, r.text
    assert r.json()["quotedId"] == m1
    got = client.get(f"/messages/{r.json()['msgId']}")
    assert got.status_code == 200
    assert got.json()["quotedId"] == m1


@pytest.mark.parametrize("where", ["unknown", "other-thread"])
def test_post_message_unresolvable_quote_is_400_and_nothing_written(client, where):
    cid = _new_channel(client)
    tid = _new_thread(client, cid)
    client.post(f"/threads/{tid}/messages", json={"text": "one"})
    other = _new_thread(client, cid, title="other")
    elsewhere = client.post(f"/threads/{other}/messages", json={"text": "x"}).json()["msgId"]
    quoted = "nope" if where == "unknown" else elsewhere

    r = client.post(f"/threads/{tid}/messages", json={"text": "re", "quotedId": quoted})

    assert r.status_code == 400, r.text
    assert r.json()["error"] == "UnknownQuotedMessageError"
    assert r.json()["detail"] == _QUOTE_DETAIL.format(q=quoted, t=tid)
    assert [m["text"] for m in client.get(f"/threads/{tid}/messages").json()] == ["one"]


def test_post_message_without_quote_answers_null_quoted_id(client):
    cid = _new_channel(client)
    tid = _new_thread(client, cid)

    r = client.post(f"/threads/{tid}/messages", json={"text": "plain"})

    assert r.status_code == 201
    assert "quotedId" in r.json()
    assert r.json()["quotedId"] is None

def test_create_thread_unknown_channel_404(client):
    r = client.post("/channels/nope/threads", json={"title": "x"})
    assert r.status_code == 404


def test_post_to_missing_thread_404(client):
    r = client.post("/threads/ghost/messages", json={"text": "x"})
    assert r.status_code == 404


def test_get_missing_message_404(client):
    r = client.get("/messages/nope")
    assert r.status_code == 404


# ── §14 Documents & Chunks (K-050 M5 Stage 1) ────────────────────────────────────


def test_ingest_and_get_document_round_trips_full_text(client):
    r = client.post("/documents", json={"text": "hello world", "title": "My Doc"})
    assert r.status_code == 201
    body = r.json()
    assert body["chunkCount"] == 1
    assert body["status"] == "processing"
    doc_id = body["documentId"]

    got = client.get(f"/documents/{doc_id}")
    assert got.status_code == 200
    doc = got.json()
    assert doc["text"] == "hello world"  # AC-9: byte-identical round trip
    assert doc["title"] == "My Doc"
    assert doc["sourceKind"] == "document"  # actor "u1" is a known User
    assert doc["ingestedById"] == "u1"


def test_ingest_document_defaults_source_format_to_text(client):
    r = client.post("/documents", json={"text": "hello"})
    assert r.status_code == 201
    doc = client.get(f"/documents/{r.json()['documentId']}").json()
    assert doc["sourceFormat"] == "text"


def test_get_missing_document_404(client):
    r = client.get("/documents/nope")
    assert r.status_code == 404


def test_ingest_document_oversized_text_is_422(client):
    r = client.post("/documents", json={"text": "x" * 500_001})
    assert r.status_code == 422


def test_ingest_document_empty_text_is_422(client):
    r = client.post("/documents", json={"text": ""})
    assert r.status_code == 422


# ── `produced_by` attribution (agent-team-ingestion-graph.md §5, K-030) ───────


def test_ingest_document_with_produced_by_resolves_agent(client, conn):
    Repository(conn).ensure_agent("test", agent_id="bot1", name="Bot One")

    r = client.post("/documents", json={"text": "hello", "producedBy": "bot1"})
    assert r.status_code == 201
    doc_id = r.json()["documentId"]

    got = client.get(f"/documents/{doc_id}")
    assert got.status_code == 200
    doc = got.json()
    assert doc["sourceKind"] == "agent"
    assert doc["ingestedByKind"] == "Agent"
    assert doc["ingestedById"] == "bot1"


def test_ingest_document_unresolvable_produced_by_is_404(client):
    r = client.post("/documents", json={"text": "hello", "producedBy": "ghost-agent"})
    assert r.status_code == 404
    assert r.json()["error"] == "AgentNotFoundError"


# ── K-050 M5 Stage 6a: bulk ingestion (FR-11) ────────────────────────────────────


def test_ingest_documents_batch_returns_one_receipt_per_item(client):
    r = client.post(
        "/documents/batch",
        json={"documents": [
            {"text": "first document", "title": "First"},
            {"text": "second document", "title": "Second"},
        ]},
    )
    assert r.status_code == 201
    receipts = r.json()
    assert len(receipts) == 2
    assert all(rec["status"] == "processing" for rec in receipts)
    ids = [rec["documentId"] for rec in receipts]
    assert len(set(ids)) == 2

    got0 = client.get(f"/documents/{ids[0]}").json()
    got1 = client.get(f"/documents/{ids[1]}").json()
    assert got0["text"] == "first document"
    assert got1["text"] == "second document"


def test_ingest_documents_batch_empty_list_is_422(client):
    r = client.post("/documents/batch", json={"documents": []})
    assert r.status_code == 422


def test_ingest_documents_batch_over_max_size_is_422(client):
    r = client.post(
        "/documents/batch",
        json={"documents": [{"text": "x"} for _ in range(21)]},
    )
    assert r.status_code == 422


def test_ingest_documents_batch_route_not_shadowed_by_document_id_route(client):
    # Registration-order regression guard, same reasoning as `/documents/search`
    # below: `/documents/batch` must resolve to the batch route, not
    # `/documents/{document_id}` treating "batch" as an id.
    r = client.post("/documents/batch", json={"documents": [{"text": "hi"}]})
    assert r.status_code == 201


def test_ingest_documents_batch_produced_by_per_item(client, conn):
    Repository(conn).ensure_agent("test", agent_id="bot1", name="Bot One")

    r = client.post(
        "/documents/batch",
        json={"documents": [
            {"text": "from the agent", "producedBy": "bot1"},
            {"text": "from the actor"},
        ]},
    )
    assert r.status_code == 201
    receipts = r.json()
    assert all(rec["status"] == "processing" for rec in receipts)

    got0 = client.get(f"/documents/{receipts[0]['documentId']}").json()
    got1 = client.get(f"/documents/{receipts[1]['documentId']}").json()
    assert got0["ingestedByKind"] == "Agent"
    assert got0["ingestedById"] == "bot1"
    assert got1["ingestedByKind"] == "User"
    assert got1["ingestedById"] == "u1"


def test_ingest_documents_batch_unresolvable_produced_by_item_isolates_to_a_receipt(client):
    r = client.post(
        "/documents/batch",
        json={"documents": [
            {"text": "good"}, {"text": "bad producer", "producedBy": "ghost-agent"},
        ]},
    )
    assert r.status_code == 201
    receipts = r.json()
    assert receipts[0]["status"] == "processing"
    assert receipts[1]["status"] == "error"
    assert receipts[1]["errorType"] == "AgentNotFoundError"


# ── §14.7 Delete + list (document-ingestion2 Stage A, FR-4/FR-8) ────────────


def test_list_documents_route(client):
    doc_id = client.post("/documents", json={"text": "hello"}).json()["documentId"]

    r = client.get("/documents")

    assert r.status_code == 200
    assert doc_id in [d["documentId"] for d in r.json()]


def test_delete_document_route_removes_content(client):
    doc_id = client.post("/documents", json={"text": "hello"}).json()["documentId"]

    r = client.delete(f"/documents/{doc_id}")
    assert r.status_code == 200

    got = client.get(f"/documents/{doc_id}")
    assert got.status_code == 404


def test_delete_document_route_excludes_it_from_list(client):
    doc_id = client.post("/documents", json={"text": "hello"}).json()["documentId"]
    client.delete(f"/documents/{doc_id}")

    r = client.get("/documents")

    assert doc_id not in [d["documentId"] for d in r.json()]


def test_delete_document_route_404_for_unknown_document_id(client):
    r = client.delete("/documents/nope")
    assert r.status_code == 404


def test_get_document_deletion_route_after_delete(client):
    doc_id = client.post("/documents", json={"text": "hello"}).json()["documentId"]
    client.delete(f"/documents/{doc_id}")

    r = client.get(f"/documents/{doc_id}/deletion")

    assert r.status_code == 200
    body = r.json()
    assert body["documentId"] == doc_id
    assert body["deletedBy"] == "u1"


def test_get_document_deletion_route_404_when_never_deleted(client):
    doc_id = client.post("/documents", json={"text": "hello"}).json()["documentId"]

    r = client.get(f"/documents/{doc_id}/deletion")

    assert r.status_code == 404


# ── §14.8 SUPERSEDES review surface (document-ingestion2 Stage B) ───────────


def _seed_document_update(conn, *, status="pending"):
    """Writes two documents + one SUPERSEDES edge directly via the
    repository — a document-update suggestion is a side effect of the
    (not-yet-built, Stage D) detection pipeline, not a REST-reachable write,
    so this seeds state below the API layer, mirroring `_seed_match` below.
    """
    repo = Repository(conn)
    repo.ensure_user("test", user_id="u2", display_name="Bob")
    repo.create_document(
        "test", document_id="d1", title="new", text="hello v2",
        source_format="text", ingested_by="u2", created_at=100,
        chunks=[{"chunkId": "dc1", "text": "hello v2", "seq": 0}],
    )
    repo.create_document(
        "test", document_id="d2", title="old", text="hello v1",
        source_format="text", ingested_by="u2", created_at=50,
        chunks=[{"chunkId": "dc2", "text": "hello v1", "seq": 0}],
    )
    repo.create_or_reopen_supersede_suggestion(
        "test", new_document_id="d1", candidate_document_id="d2", match_id="dm1",
        status=status, confidence=0.8, technique="shingled_jaccard", created_at=100,
    )


def test_list_pending_document_updates_route(client, conn):
    _seed_document_update(conn, status="pending")

    r = client.get("/document-updates/pending")

    assert r.status_code == 200
    assert [m["matchId"] for m in r.json()] == ["dm1"]


def test_list_document_updates_route_filters_by_status(client, conn):
    _seed_document_update(conn, status="pending")

    pending = client.get("/document-updates", params={"status": "pending"})
    confirmed = client.get("/document-updates", params={"status": "confirmed"})

    assert [m["matchId"] for m in pending.json()] == ["dm1"]
    assert confirmed.json() == []


def test_confirm_document_update_route(client, conn):
    _seed_document_update(conn, status="pending")

    r = client.post("/document-updates/dm1/confirm")

    assert r.status_code == 200
    assert r.json()["status"] == "confirmed"

    old = client.get("/documents/d2")
    assert old.status_code == 200  # direct lookup still succeeds (§3.3)


def test_confirm_document_update_route_404_for_unknown_match_id(client):
    r = client.post("/document-updates/nope/confirm")
    assert r.status_code == 404


def test_reject_document_update_route(client, conn):
    _seed_document_update(conn, status="pending")

    r = client.post("/document-updates/dm1/reject")

    assert r.status_code == 200
    assert r.json()["status"] == "rejected"


def test_reject_document_update_route_404_for_unknown_match_id(client):
    r = client.post("/document-updates/nope/reject")
    assert r.status_code == 404


def test_recheck_document_update_route_reopens_a_rejected_update(client, conn):
    _seed_document_update(conn, status="pending")
    client.post("/document-updates/dm1/reject")

    r = client.post("/document-updates/dm1/recheck")

    assert r.status_code == 200
    assert r.json()["status"] == "pending"


def test_recheck_document_update_route_is_a_noop_for_an_unknown_match_id(client):
    r = client.post("/document-updates/nope/recheck")
    assert r.status_code == 200
    assert r.json() is None


def test_get_document_history_route_after_confirm(client, conn):
    _seed_document_update(conn, status="pending")
    client.post("/document-updates/dm1/confirm")

    r = client.get("/documents/d1/history")

    assert r.status_code == 200
    assert [row["documentId"] for row in r.json()] == ["d2", "d1"]


def test_get_document_history_route_excludes_pending_suggestions(client, conn):
    _seed_document_update(conn, status="pending")

    r = client.get("/documents/d1/history")

    assert r.status_code == 200
    assert [row["documentId"] for row in r.json()] == ["d1"]


# ── §14.6 Entity fusion — SAME_AS review surface (K-050 M5 Stage 4) ──────────


def _seed_match(conn, *, status="pending"):
    """Writes two entities + one SAME_AS edge directly via the repository —
    match creation is a side effect of ingestion (`IngestionPipeline`), not a
    REST-reachable write, so these tests seed state below the API layer,
    mirroring how `test_ingest_and_get_document_round_trips_full_text` seeds
    the actor via `Repository` before exercising the route.
    """
    repo = Repository(conn)
    repo.create_entity(
        "test", entity_id="e1", name="Acme", name_normalized="acme",
        type="Organization", created_at=100,
    )
    repo.create_entity(
        "test", entity_id="e2", name="Acme Co", name_normalized="acme co",
        type="Organization", created_at=100,
    )
    repo.create_or_reopen_match(
        "test", new_entity_id="e1", candidate_entity_id="e2", match_id="m1",
        status=status, confidence=2.0, technique="fuzzy_fulltext", created_at=100,
    )


def test_list_pending_matches_route(client, conn):
    _seed_match(conn, status="pending")

    r = client.get("/matches/pending")

    assert r.status_code == 200
    assert [m["matchId"] for m in r.json()] == ["m1"]


def test_list_matches_route_filters_by_status(client, conn):
    _seed_match(conn, status="pending")

    pending = client.get("/matches", params={"status": "pending"})
    confirmed = client.get("/matches", params={"status": "confirmed"})

    assert [m["matchId"] for m in pending.json()] == ["m1"]
    assert confirmed.json() == []


def test_confirm_match_route(client, conn):
    _seed_match(conn, status="pending")

    r = client.post("/matches/m1/confirm")

    assert r.status_code == 200
    assert r.json()["status"] == "confirmed"


def test_confirm_match_route_404_for_unknown_match_id(client):
    r = client.post("/matches/nope/confirm")
    assert r.status_code == 404


def test_reject_match_route(client, conn):
    _seed_match(conn, status="pending")

    r = client.post("/matches/m1/reject")

    assert r.status_code == 200
    assert r.json()["status"] == "rejected"


def test_reject_match_route_404_for_unknown_match_id(client):
    r = client.post("/matches/nope/reject")
    assert r.status_code == 404


def test_recheck_match_route_reopens_a_rejected_match(client, conn):
    _seed_match(conn, status="pending")
    client.post("/matches/m1/reject")

    r = client.post("/matches/m1/recheck")

    assert r.status_code == 200
    assert r.json()["status"] == "pending"


def test_recheck_match_route_is_a_noop_for_an_unknown_match_id(client):
    r = client.post("/matches/nope/recheck")
    assert r.status_code == 200
    assert r.json() is None


def test_search_returns_matching_messages(client):
    cid = _new_channel(client)
    tid = _new_thread(client, cid)
    client.post(f"/threads/{tid}/messages", json={"text": "hello world"})
    client.post(f"/threads/{tid}/messages", json={"text": "goodbye moon"})

    r = client.get("/search", params={"q": "hello"})

    assert r.status_code == 200
    hits = r.json()
    assert [h["text"] for h in hits] == ["hello world"]


def test_thread_id_present_in_since_search_and_get_message(client):
    cid = _new_channel(client)
    tid = _new_thread(client, cid)
    mid = client.post(
        f"/threads/{tid}/messages", json={"text": "hello navigation"}
    ).json()["msgId"]

    since_rows = client.get(f"/threads/{tid}/messages", params={"since": 0}).json()
    assert [m["threadId"] for m in since_rows] == [tid]

    hits = client.get("/search", params={"q": "navigation"}).json()
    assert [h["threadId"] for h in hits] == [tid]

    one = client.get(f"/messages/{mid}").json()
    assert one["threadId"] == tid  # route stays flat; the body carries the thread


def test_search_requires_q(client):
    r = client.get("/search")
    assert r.status_code == 422


def test_search_syntax_error_is_400_not_500(client):
    r = client.get("/search", params={"q": 'hello"unbalanced'})
    assert r.status_code == 400
    assert r.json()["error"] == "InvalidSearchQueryError"


def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_input_size_bounds_are_422(client):
    cid = _new_channel(client)
    tid = _new_thread(client, cid)

    assert client.post("/channels", json={"name": ""}).status_code == 422
    assert client.post("/channels", json={"name": "x" * 201}).status_code == 422
    assert client.post(
        f"/channels/{cid}/threads", json={"title": "x" * 201}
    ).status_code == 422
    assert client.post(
        f"/threads/{tid}/messages", json={"text": "x" * 8001}
    ).status_code == 422
    assert client.post(f"/threads/{tid}/messages", json={"text": ""}).status_code == 422


def test_list_limit_bounds_are_422(client):
    cid = _new_channel(client)
    assert client.get("/channels", params={"limit": 0}).status_code == 422
    assert client.get("/channels", params={"limit": 201}).status_code == 422
    assert client.get(
        f"/channels/{cid}/threads", params={"limit": 0}
    ).status_code == 422


def test_read_thread_since_limit_paginates(conn):
    # deterministic clock: same-ms createdAt ties would make `since >` pagination
    # ambiguous (the known ms-tie caveat) — not what this test is about
    clock = itertools.count(1000)
    services = Services(Repository(conn), clock=lambda: next(clock))
    Repository(conn).ensure_user("test", user_id="u1", display_name="Alice")
    client = TestClient(create_app(
        services,
        context_provider=lambda: CallContext(ws="test", actor="u1"),
        mount_mcp=False,
    ))

    cid = _new_channel(client)
    tid = _new_thread(client, cid)
    for text in ("one", "two", "three"):
        client.post(f"/threads/{tid}/messages", json={"text": text})

    # first page: earliest rows (chronological — the cursor-safe order)
    page = client.get(f"/threads/{tid}/messages", params={"limit": 2}).json()
    assert [m["text"] for m in page] == ["one", "two"]

    # next page: strictly after the last delivered createdAt
    rest = client.get(
        f"/threads/{tid}/messages",
        params={"since": page[-1]["createdAt"], "limit": 2},
    ).json()
    assert [m["text"] for m in rest] == ["three"]

    # no params keeps the full-read contract the web client relies on
    full = client.get(f"/threads/{tid}/messages").json()
    assert [m["text"] for m in full] == ["one", "two", "three"]


# ── K-013 out-of-band wiring: every-message embedding + responder trigger ──────


class RecordingWorker:
    """Records embed_message/embed_chunk calls scheduled on BackgroundTasks."""

    def __init__(self):
        self.calls: list[tuple] = []
        self.chunk_calls: list[tuple] = []

    def embed_message(self, ws, *, msg_id, text):
        self.calls.append((ws, msg_id, text))
        return [0.0]

    def embed_chunk(self, ws, *, chunk_id, text):
        self.chunk_calls.append((ws, chunk_id, text))
        return [0.0]


class RecordingResponder:
    """Records maybe_respond calls scheduled on BackgroundTasks."""

    def __init__(self):
        self.calls: list[dict] = []

    def maybe_respond(self, ctx, *, thread_id, msg_id, text, role, channel_id, mentions):
        self.calls.append(
            {
                "thread_id": thread_id, "msg_id": msg_id, "text": text,
                "role": role, "channel_id": channel_id, "mentions": mentions,
            }
        )
        return None


@pytest.fixture()
def wired(conn):
    """App wired with a recording embed-worker + responder (BackgroundTasks paths)."""
    services = Services(Repository(conn))
    Repository(conn).ensure_user("test", user_id="u1", display_name="Alice")
    Repository(conn).ensure_agent("test", agent_id="bot1", name="Bot")
    worker = RecordingWorker()
    responder = RecordingResponder()
    app = create_app(
        services,
        context_provider=lambda: CallContext(ws="test", actor="u1"),
        mount_mcp=False,
        embed_worker=worker,
        responder=responder,
    )
    return TestClient(app), worker, responder


def test_every_posted_message_is_scheduled_for_embedding(wired):
    client, worker, _ = wired
    cid = _new_channel(client)
    tid = _new_thread(client, cid)

    r = client.post(f"/threads/{tid}/messages", json={"text": "plain user message"})
    assert r.status_code == 201
    mid = r.json()["msgId"]

    # BackgroundTasks run before the TestClient response returns
    assert (("test", mid, "plain user message")) in worker.calls


def test_posting_schedules_responder_with_posted_message(wired):
    client, _, responder = wired
    cid = _new_channel(client)
    tid = _new_thread(client, cid)

    r = client.post(
        f"/threads/{tid}/messages", json={"text": "hey @bot", "mentions": ["bot1"]}
    )
    assert r.status_code == 201
    mid = r.json()["msgId"]

    assert len(responder.calls) == 1
    call = responder.calls[0]
    assert call["msg_id"] == mid
    assert call["thread_id"] == tid
    assert call["text"] == "hey @bot"
    assert call["role"] == "user"
    assert call["mentions"] == ["bot1"]


def test_plain_message_still_scheduled_but_responder_decides(wired):
    # The API delegates the trigger decision to the responder (it owns agent_id):
    # a non-mention post still schedules maybe_respond, which self-no-ops.
    client, _, responder = wired
    cid = _new_channel(client)
    tid = _new_thread(client, cid)

    client.post(f"/threads/{tid}/messages", json={"text": "just chatting"})

    assert len(responder.calls) == 1
    assert responder.calls[0]["mentions"] == []


def test_embedding_a_message_never_posts_a_response(wired):
    # Embedding path and trigger path are separate: the worker is not the responder.
    client, worker, responder = wired
    cid = _new_channel(client)
    tid = _new_thread(client, cid)
    client.post(f"/threads/{tid}/messages", json={"text": "hi"})
    # one embed schedule, one responder schedule — neither crosses into the other
    assert len(worker.calls) == 1
    assert len(responder.calls) == 1


def test_default_app_has_no_wiring_and_posts_normally(client):
    # No embed_worker/responder configured → posting works, nothing scheduled.
    cid = _new_channel(client)
    tid = _new_thread(client, cid)
    r = client.post(f"/threads/{tid}/messages", json={"text": "hi"})
    assert r.status_code == 201


# ── K-023 trigger wiring: exactly one handler per request (trigger XOR responder) ─


class RecordingTrigger:
    """Records maybe_trigger calls scheduled on BackgroundTasks."""

    def __init__(self):
        self.calls: list[dict] = []

    def maybe_trigger(self, ctx, *, thread_id, msg_id, text, role, mentions):
        self.calls.append(
            {"thread_id": thread_id, "msg_id": msg_id, "text": text,
             "role": role, "mentions": mentions}
        )
        return None


@pytest.fixture()
def wired_wf(conn):
    """App wired with an embed-worker, a trigger AND a responder — the M3 shape.

    The trigger holds the responder for its fall-through, so the API must schedule the
    trigger and NOT the responder (exactly one handler per request).
    """
    services = Services(Repository(conn))
    Repository(conn).ensure_user("test", user_id="u1", display_name="Alice")
    worker = RecordingWorker()
    trigger = RecordingTrigger()
    responder = RecordingResponder()
    app = create_app(
        services,
        context_provider=lambda: CallContext(ws="test", actor="u1"),
        mount_mcp=False,
        embed_worker=worker,
        trigger=trigger,
        responder=responder,
    )
    return TestClient(app), worker, trigger, responder


def test_trigger_wired_schedules_trigger_not_responder(wired_wf):
    client, _, trigger, responder = wired_wf
    cid = _new_channel(client)
    tid = _new_thread(client, cid)

    r = client.post(
        f"/threads/{tid}/messages", json={"text": "@bot help", "mentions": []}
    )
    assert r.status_code == 201
    mid = r.json()["msgId"]

    # exactly one handler fired — the trigger, never the responder (no double-response)
    assert len(trigger.calls) == 1
    assert trigger.calls[0]["msg_id"] == mid
    assert trigger.calls[0]["text"] == "@bot help"
    assert responder.calls == []


def test_trigger_wired_still_embeds_every_message(wired_wf):
    client, worker, trigger, _ = wired_wf
    cid = _new_channel(client)
    tid = _new_thread(client, cid)

    r = client.post(f"/threads/{tid}/messages", json={"text": "hello"})
    mid = r.json()["msgId"]

    # embedding path is independent of the trigger path
    assert ("test", mid, "hello") in worker.calls
    assert len(trigger.calls) == 1


# ── K-050 M5 Stage 2: chunk embedding + search_documents ────────────────────────


def test_ingesting_a_document_schedules_every_chunk_for_embedding(wired):
    client, worker, _ = wired
    text = "First paragraph.\n\nSecond paragraph, a little longer than the first."
    r = client.post("/documents", json={"text": text, "title": "Doc"})
    assert r.status_code == 201
    body = r.json()

    assert len(worker.chunk_calls) == body["chunkCount"]
    assert {ws for ws, _cid, _text in worker.chunk_calls} == {"test"}
    # every scheduled chunk's text is a non-empty slice of the ingested document
    for _ws, _chunk_id, chunk_text in worker.chunk_calls:
        assert chunk_text
        assert chunk_text in text


def test_default_app_ingest_document_has_no_chunk_embed_wiring(client):
    # No embed_worker configured (the plain `client` fixture, mirrors
    # `test_default_app_has_no_wiring_and_posts_normally`) → ingest still
    # succeeds with nothing scheduled, no crash from a None embed_worker.
    r = client.post("/documents", json={"text": "hello"})
    assert r.status_code == 201


# ── K-050 M5 Stage 3: extraction scheduling ──────────────────────────────────


class RecordingIngestionPipeline:
    """Records extract_chunk calls scheduled on BackgroundTasks."""

    def __init__(self):
        self.calls: list[tuple] = []

    def extract_chunk(self, ws, *, chunk_id, document_id, text):
        self.calls.append((ws, chunk_id, document_id, text))


@pytest.fixture()
def wired_ingestion(conn):
    """App wired with a recording embed-worker AND ingestion pipeline."""
    services = Services(Repository(conn))
    Repository(conn).ensure_user("test", user_id="u1", display_name="Alice")
    worker = RecordingWorker()
    ingestion_pipeline = RecordingIngestionPipeline()
    app = create_app(
        services,
        context_provider=lambda: CallContext(ws="test", actor="u1"),
        mount_mcp=False,
        embed_worker=worker,
        ingestion_pipeline=ingestion_pipeline,
    )
    return TestClient(app), worker, ingestion_pipeline


def test_ingesting_a_document_schedules_every_chunk_for_extraction(wired_ingestion):
    client, _worker, pipeline = wired_ingestion
    text = "First paragraph.\n\nSecond paragraph, a little longer than the first."
    r = client.post("/documents", json={"text": text, "title": "Doc"})
    assert r.status_code == 201
    body = r.json()

    assert len(pipeline.calls) == body["chunkCount"]
    for ws, _chunk_id, document_id, chunk_text in pipeline.calls:
        assert ws == "test"
        assert document_id == body["documentId"]
        assert chunk_text
        assert chunk_text in text


def test_ingesting_a_document_schedules_extraction_alongside_embedding_independently(
    wired_ingestion,
):
    # Both background jobs fire for every chunk — neither replaces the other.
    client, worker, pipeline = wired_ingestion
    r = client.post("/documents", json={"text": "One paragraph of text."})
    body = r.json()

    assert len(worker.chunk_calls) == body["chunkCount"]
    assert len(pipeline.calls) == body["chunkCount"]
    assert {cid for _ws, cid, _text in worker.chunk_calls} == {
        cid for _ws, cid, _doc, _text in pipeline.calls
    }


def test_default_app_ingest_document_has_no_extraction_wiring(client):
    # No ingestion_pipeline configured → ingest still succeeds, no crash.
    r = client.post("/documents", json={"text": "hello"})
    assert r.status_code == 201


# ── K-050 M5 Stage 6a: batch scheduling shares the same helper ──────────────────


def test_batch_ingest_schedules_every_chunk_of_every_document_for_embedding(wired):
    client, worker, _ = wired
    r = client.post(
        "/documents/batch",
        json={"documents": [
            {"text": "First doc, one paragraph."},
            {"text": "Second doc.\n\nWith two paragraphs."},
        ]},
    )
    assert r.status_code == 201
    receipts = r.json()
    total_chunks = sum(rec["chunkCount"] for rec in receipts)

    assert len(worker.chunk_calls) == total_chunks
    assert {ws for ws, _cid, _text in worker.chunk_calls} == {"test"}


def test_batch_ingest_schedules_extraction_and_embedding_independently_per_item(
    wired_ingestion,
):
    client, worker, pipeline = wired_ingestion
    r = client.post(
        "/documents/batch",
        json={"documents": [
            {"text": "First doc."}, {"text": "Second doc."},
        ]},
    )
    receipts = r.json()
    total_chunks = sum(rec["chunkCount"] for rec in receipts)

    assert len(worker.chunk_calls) == total_chunks
    assert len(pipeline.calls) == total_chunks
    # every scheduled extraction is attributed to its own document, not the batch
    doc_ids = {rec["documentId"] for rec in receipts}
    assert {document_id for _ws, _cid, document_id, _text in pipeline.calls} == doc_ids


def test_batch_ingest_does_not_schedule_anything_for_a_failed_item(wired_ingestion):
    client, worker, pipeline = wired_ingestion
    r = client.post(
        "/documents/batch",
        json={"documents": [{"text": "good document"}, {"text": "   "}]},
    )
    assert r.status_code == 201
    receipts = r.json()
    assert receipts[0]["status"] == "processing"
    assert receipts[1]["status"] == "error"

    # only the good document's chunk(s) were scheduled
    assert len(worker.chunk_calls) == receipts[0]["chunkCount"]
    assert len(pipeline.calls) == receipts[0]["chunkCount"]


def test_default_app_batch_ingest_has_no_wiring(client):
    # No embed_worker/ingestion_pipeline configured → batch still succeeds.
    r = client.post(
        "/documents/batch", json={"documents": [{"text": "hello"}, {"text": "world"}]}
    )
    assert r.status_code == 201
    assert len(r.json()) == 2


# ── K-051: Document.status reaches a terminal state ──────────────────────────
#
# Every fixture above (`wired`, `wired_ingestion`) wires `RecordingWorker`/
# `RecordingIngestionPipeline` — fakes that pin *scheduling* (which chunks got
# scheduled for which job), not document-status bookkeeping: they carry no
# `.repo`, so `background._report_document_job` silently skips reporting on
# them (by design — see its docstring). These two tests wire the REAL
# `EmbeddingWorker`/`IngestionPipeline` (a stub embedder/LLM — no network)
# against the real `ws:test` repo, so `_schedule_chunk_processing`'s progress
# counter and `_safe_embed_chunk`/`_safe_extract`'s completion reports
# actually fire end to end — exactly the gap `document-ingestion-report.md`
# Defect 1 found: a document whose background processing is fully complete
# still reported `status: "processing"` forever.


class _StubChunkEmbedder:
    """A fixed-length embedder — `dim` controls whether the returned vector
    matches the worker's `expected_dim` (success) or not (a deliberate
    `EmbeddingDimensionError`, the forced-failure test below)."""

    def __init__(self, dim: int):
        self._dim = dim

    def embed(self, text):
        return [0.0] * self._dim


class _StubExtractionLLM:
    """Always reports "nothing extracted" — a successful, deterministic
    extraction with no entities/relationships, no network."""

    def complete(self, messages):
        return json.dumps({"entities": [], "relationships": []})


@pytest.fixture()
def wired_real_ingestion(conn):
    """App wired with a REAL `EmbeddingWorker` + `IngestionPipeline` (stub
    embedder/LLM, no network) against the real `ws:test` repo — the only
    fixture in this file where `background._report_document_job` actually
    has a `.repo` to report through. Returns `(client, repo)`."""
    repo = Repository(conn)
    repo.ensure_user("test", user_id="u1", display_name="Alice")
    services = Services(repo)
    worker = EmbeddingWorker(
        repo, _StubChunkEmbedder(TEST_EMBEDDING_DIM), expected_dim=TEST_EMBEDDING_DIM,
    )
    pipeline = IngestionPipeline(repo, _StubExtractionLLM())
    app = create_app(
        services,
        context_provider=lambda: CallContext(ws="test", actor="u1"),
        mount_mcp=False,
        embed_worker=worker,
        ingestion_pipeline=pipeline,
    )
    return TestClient(app), repo


def _poll_document_until_terminal(client, document_id, *, attempts=20):
    """Poll `GET /documents/{id}` until `status` leaves `'processing'` (or
    `attempts` is exhausted). Starlette's `TestClient` already runs
    `BackgroundTasks` synchronously before a response returns (this file's
    `wired` fixture docstring: "BackgroundTasks run before the TestClient
    response returns"), so in practice this returns on the very first read —
    the poll loop is what the K-051 test-strategy brief asks for regardless,
    and keeps this test honest if that scheduling model ever changes."""
    doc = None
    for _ in range(attempts):
        doc = client.get(f"/documents/{document_id}").json()
        if doc["status"] != "processing":
            return doc
    return doc


def test_ingest_document_background_completion_reaches_ready(wired_real_ingestion):
    client, _repo = wired_real_ingestion

    r = client.post("/documents", json={"text": "Acme is a company.", "title": "Doc"})
    assert r.status_code == 201
    document_id = r.json()["documentId"]

    doc = _poll_document_until_terminal(client, document_id)

    assert doc["status"] == "ready"


# ── document-ingestion2 Stage D (FR-2/AC-1/AC-2) — update detection ─────────


def test_ingest_document_byte_identical_modulo_whitespace_auto_supersedes(
    wired_real_ingestion,
):
    """AC-1, provable synchronously: two ingests of byte-identical-modulo-
    whitespace content auto-supersede, no confirmation needed, in the SAME
    response that returns the second ingest's receipt — no background job
    involved at all for the auto tier."""
    client, _repo = wired_real_ingestion

    first = client.post(
        "/documents", json={"text": "Hello   World\nThis is the content.", "title": "Doc"}
    )
    assert first.status_code == 201
    old_id = first.json()["documentId"]

    second = client.post(
        "/documents",
        json={"text": "hello world\nthis is the content.", "title": "Doc v2"},
    )
    assert second.status_code == 201
    body = second.json()
    assert body["autoSuperseded"] is True
    assert body["supersededDocumentId"] == old_id

    # the old document still exists (retained, not destroyed — FR-1) but is
    # no longer 'current' — excluded from the default (current_only=True) list.
    current_ids = [d["documentId"] for d in client.get("/documents").json()]
    assert old_id not in current_ids
    assert body["documentId"] in current_ids
    # direct-by-id lookup is unaffected (AC-5's own posture — only default
    # search excludes non-current content, never direct lookup)
    assert client.get(f"/documents/{old_id}").status_code == 200

    # the SUPERSEDES edge itself is discoverable/audited
    updates = client.get("/document-updates").json()
    match = next(u for u in updates if u["documentB"] == old_id)
    assert match["status"] == "confirmed"
    assert match["confidence"] == 1.0
    assert match["technique"] == "exact_normalized_text_hash"


def test_ingest_document_auto_supersede_skips_scheduling_update_detection(
    wired_real_ingestion, monkeypatch,
):
    """Pass 6 review Finding 2 (`document-ingestion2-impl.md`): the
    `if not receipt.get("autoSuperseded")` guard in `api.ingest_document`
    must actually SKIP scheduling `_schedule_update_detection` for a
    document that the synchronous auto tier already resolved — it's already
    decided, no suggestion needed. The existing AC-1 test above can't catch
    an accidental removal of this guard: in that test's fixture the only
    content-sharing document is the old version itself, which
    `find_update_shortlist` already excludes via its own `currentVersion`
    scope, so an errantly-scheduled job would just find no candidates and
    every existing assertion would stay green regardless. Spy directly on
    `api._schedule_update_detection` (module-level, bound by `from .background
    import _schedule_update_detection` in api.py) instead of relying on an
    end-to-end side effect."""
    client, _repo = wired_real_ingestion

    scheduled_for = []
    monkeypatch.setattr(
        api_mod, "_schedule_update_detection",
        lambda *args, **kwargs: scheduled_for.append(args[3]),
    )

    first = client.post(
        "/documents", json={"text": "Hello   World\nThis is the content.", "title": "Doc"}
    )
    assert first.status_code == 201
    old_id = first.json()["documentId"]
    # the FIRST ingest is never auto-superseded (nothing to collide with yet)
    # — the guard schedules detection for it, confirming the spy itself works.
    assert scheduled_for == [old_id]

    second = client.post(
        "/documents",
        json={"text": "hello world\nthis is the content.", "title": "Doc v2"},
    )
    assert second.status_code == 201
    body = second.json()
    assert body["autoSuperseded"] is True
    new_id = body["documentId"]

    # the guard must have skipped scheduling for the auto-superseded ingest —
    # no new entry appended for `new_id`.
    assert scheduled_for == [old_id]
    assert new_id not in scheduled_for


def test_ingest_document_plausible_edit_produces_pending_suggestion_via_background_job(
    wired_real_ingestion,
):
    """AC-2, provable once the background job runs (synchronous here — REST
    `BackgroundTasks` already run before `TestClient` returns, per this
    file's own `wired`/`_poll_document_until_terminal` docstrings): a
    plausible-but-not-identical edit produces a pending `SUPERSEDES`
    suggestion; the old document stays `currentVersion` and searchable."""
    client, _repo = wired_real_ingestion
    base_text = " ".join(f"paragraph{i} about the quarterly report" for i in range(60))

    first = client.post("/documents", json={"text": base_text, "title": "Report"})
    assert first.status_code == 201
    old_id = first.json()["documentId"]

    edited_text = base_text + " with one new closing sentence added at the very end"
    second = client.post("/documents", json={"text": edited_text, "title": "Report"})
    assert second.status_code == 201
    body = second.json()
    assert body["autoSuperseded"] is False  # not byte-identical — never auto tier
    new_id = body["documentId"]

    pending = client.get("/document-updates/pending").json()
    match = next(
        (u for u in pending if u["documentA"] == new_id and u["documentB"] == old_id),
        None,
    )
    assert match is not None, f"expected a pending suggestion, got {pending}"
    assert match["technique"] == "shingled_jaccard_overlap"
    assert 0.0 < match["confidence"] < 1.0

    # old document is untouched — still current and directly readable
    current_ids = [d["documentId"] for d in client.get("/documents").json()]
    assert old_id in current_ids
    assert client.get(f"/documents/{old_id}").status_code == 200


def _stored_lsh_bands(repo, document_id):
    """`Document.lshBand0..7` as stored, read raw (test-only)."""
    [row] = repo._graph("test").ro_query(
        "MATCH (d:Document {documentId: $documentId}) RETURN "
        + ", ".join(f"d.lshBand{i}" for i in range(8)),
        {"documentId": document_id},
    ).result_set
    return row


def test_ingest_document_near_duplicate_with_unrelated_title_is_suggested_through_the_band_signal(
    wired_real_ingestion,
):
    """K-091: a near-duplicate whose title shares no word with its
    predecessor's is still suggested — the title lookup cannot find it, so
    only the stored LSH bands can put the predecessor on the shortlist."""
    client, repo = wired_real_ingestion
    base_text = " ".join(f"clause{i} of the supplier agreement terms" for i in range(60))

    first = client.post("/documents", json={"text": base_text, "title": "Alpha Memo"})
    assert first.status_code == 201
    old_id = first.json()["documentId"]
    # the title signal alone cannot reach the predecessor
    assert all(
        c["documentId"] != old_id
        for c in repo.find_update_shortlist(
            "test", bands=["zzzzzzzzzzzzzzzz"] * 8, title="Zebra Notes",
        )
    )

    edited_text = base_text + " plus one closing clause appended at the very end"
    second = client.post("/documents", json={"text": edited_text, "title": "Zebra Notes"})
    assert second.status_code == 201
    assert second.json()["autoSuperseded"] is False
    new_id = second.json()["documentId"]

    pending = client.get("/document-updates/pending").json()
    assert any(
        u["documentA"] == new_id and u["documentB"] == old_id for u in pending
    ), f"expected a band-signal suggestion, got {pending}"


def test_ingest_document_case_and_whitespace_varied_near_duplicate_is_suggested_through_the_band_signal(
    wired_real_ingestion,
):
    """K-091: the bands stored at ingest and the bands detection computes for
    the next document must come from the same normalized text. Here the
    near-duplicate re-cases and re-spaces every word of its predecessor (plus
    one appended clause, so it is not an exact-hash auto-supersede) under an
    unrelated title: raw-text bands share nothing, normalized bands collide,
    so only a normalized pipeline on both sides suggests it."""
    client, _repo = wired_real_ingestion
    base_text = " ".join(f"Clause {i} of the Supplier Agreement terms." for i in range(60))
    variant = "  ".join(base_text.upper().split()) + " PLUS ONE CLOSING CLAUSE."

    first = client.post("/documents", json={"text": base_text, "title": "Alpha Memo"})
    assert first.status_code == 201
    old_id = first.json()["documentId"]
    second = client.post("/documents", json={"text": variant, "title": "Zebra Notes"})
    assert second.status_code == 201
    assert second.json()["autoSuperseded"] is False
    new_id = second.json()["documentId"]

    pending = client.get("/document-updates/pending").json()
    assert any(
        u["documentA"] == new_id and u["documentB"] == old_id for u in pending
    ), f"expected a band-signal suggestion, got {pending}"


def test_ingest_document_auto_superseding_ingest_still_stores_its_lsh_bands(
    wired_real_ingestion,
):
    """K-091: suggested-tier detection is never scheduled for an
    auto-superseded ingest, yet that document becomes the current version a
    later edit must be shortlisted against — so its bands must come from the
    ingest write itself, not from the detection job."""
    from falkorchat import update_detection as ud

    client, repo = wired_real_ingestion
    first = client.post(
        "/documents", json={"text": "Hello   World\nThis is the content.", "title": "Doc"}
    )
    assert first.status_code == 201
    second = client.post(
        "/documents", json={"text": "hello world\nthis is the content.", "title": "Doc v2"}
    )
    assert second.status_code == 201
    assert second.json()["autoSuperseded"] is True

    expected = ud.lsh_bands(ud.minhash_signature(ud.shingles(
        ud.normalize_text("hello world\nthis is the content.")
    )))
    assert _stored_lsh_bands(repo, second.json()["documentId"]) == expected


def test_ingest_document_background_embed_failure_reaches_failed(conn):
    # Only embed_worker wired, deliberately mismatched dim: the embedder
    # returns a vector one dimension too long, so every embed job for this
    # document raises EmbeddingDimensionError inside embed_chunk before any
    # repo write — _safe_embed_chunk's own failure-isolation catches it, and
    # K-051's report call must still flip Document.status to 'failed'.
    repo = Repository(conn)
    repo.ensure_user("test", user_id="u1", display_name="Alice")
    services = Services(repo)
    worker = EmbeddingWorker(
        repo, _StubChunkEmbedder(TEST_EMBEDDING_DIM + 1),
        expected_dim=TEST_EMBEDDING_DIM,
    )
    app = create_app(
        services,
        context_provider=lambda: CallContext(ws="test", actor="u1"),
        mount_mcp=False,
        embed_worker=worker,
    )
    client = TestClient(app)

    r = client.post("/documents", json={"text": "Acme is a company.", "title": "Doc"})
    assert r.status_code == 201
    document_id = r.json()["documentId"]

    doc = _poll_document_until_terminal(client, document_id)

    assert doc["status"] == "failed"


class _StubQueryEmbedder:
    """Returns a fixed TEST_EMBEDDING_DIM vector for any query text."""

    def embed(self, text):
        return [1.0] + [0.0] * (TEST_EMBEDDING_DIM - 1)


class _StubEmbeddingGateway:
    def embedder(self, kind, *, ws=None):
        return _StubQueryEmbedder()


@pytest.fixture()
def search_client(conn, fresh_vector_index):
    """App wired with a stub `ModelGateway` so `search_documents` can embed a
    query — the other fixtures above never wire `models=` (K-050 M5 Stage 2 is
    the first REST surface that needs it). Returns `(client, repo)` — the repo
    is used to write a chunk embedding directly, since this fixture has no
    `embed_worker` (the search path itself is what's under test).

    `fresh_vector_index`: every test using this fixture writes a chunk
    embedding and then asserts ANN recall against it via `/documents/search`
    — see `conftest.rebuild_vector_indexes`.
    """
    repo = Repository(conn)
    repo.ensure_user("test", user_id="u1", display_name="Alice")
    services = Services(repo, models=_StubEmbeddingGateway())
    app = create_app(
        services,
        context_provider=lambda: CallContext(ws="test", actor="u1"),
        mount_mcp=False,
    )
    return TestClient(app), repo


def test_search_documents_returns_ranked_chunks(search_client):
    client, repo = search_client
    r = client.post("/documents", json={"text": "about cats", "title": "Doc"})
    assert r.status_code == 201
    doc_id = r.json()["documentId"]
    chunk_id = repo.list_document_chunks("test", document_id=doc_id)[0]["chunkId"]
    repo.set_chunk_embedding(
        "test", chunk_id=chunk_id,
        embedding=[1.0] + [0.0] * (TEST_EMBEDDING_DIM - 1),
        expected_dim=TEST_EMBEDDING_DIM,
    )

    hits = client.get("/documents/search", params={"q": "cats"})

    assert hits.status_code == 200
    body = hits.json()
    assert chunk_id in [h["chunkId"] for h in body]
    hit = next(h for h in body if h["chunkId"] == chunk_id)
    assert hit["documentId"] == doc_id
    assert hit["text"] == "about cats"


def test_search_documents_503_when_no_models_wired(client):
    # The plain `client` fixture builds `Services(repo)` with `models=None` —
    # `search_documents` refuses cleanly (SearchNotAvailableError -> 503)
    # rather than an AttributeError on a None gateway.
    r = client.get("/documents/search", params={"q": "cats"})
    assert r.status_code == 503
    assert r.json()["error"] == "SearchNotAvailableError"


def test_search_documents_route_not_shadowed_by_document_id_route(search_client):
    # Registration-order regression guard: `/documents/search` must resolve to
    # the search route, not `/documents/{document_id}` treating "search" as an id.
    client, _repo = search_client
    r = client.get("/documents/search", params={"q": "anything"})
    assert r.status_code == 200
    assert isinstance(r.json(), list)


# ── document-ingestion2 Stage C: default-search filtering (AC-4, plan §3.3) ────
#
# Stage D (auto-supersede detection) doesn't exist yet, so these mark a
# document superseded with a raw fixture write — exactly the plan's own §4
# Stage C done-condition ("AC-4 provable with a raw test fixture that flips
# one document's currentVersion to false directly ... before any detection
# code exists to produce one organically").


def _mark_document_superseded_raw(conn, *, document_id):
    """Test-only raw write: flips `Document.currentVersion` false and
    bulk-flips every one of its `Chunk`s' `documentCurrent` false — mirrors
    what `confirm_document_update`/`create_document_with_auto_supersede`
    (Stage B/D) do atomically in production, with no `SUPERSEDES` edge
    needed."""
    db.workspace_graph(conn, "test").query(
        "MATCH (d:Document {documentId: $documentId}) SET d.currentVersion = false "
        "WITH d MATCH (d)-[:HAS_CHUNK]->(c:Chunk) SET c.documentCurrent = false",
        {"documentId": document_id},
    )


def test_search_documents_excludes_a_superseded_documents_chunks(search_client, conn):
    client, repo = search_client
    r = client.post("/documents", json={"text": "about cats", "title": "Old"})
    old_id = r.json()["documentId"]
    old_chunk_id = repo.list_document_chunks("test", document_id=old_id)[0]["chunkId"]
    repo.set_chunk_embedding(
        "test", chunk_id=old_chunk_id,
        embedding=[1.0] + [0.0] * (TEST_EMBEDDING_DIM - 1),
        expected_dim=TEST_EMBEDDING_DIM,
    )
    r2 = client.post("/documents", json={"text": "about cats too", "title": "New"})
    new_id = r2.json()["documentId"]
    new_chunk_id = repo.list_document_chunks("test", document_id=new_id)[0]["chunkId"]
    repo.set_chunk_embedding(
        "test", chunk_id=new_chunk_id,
        embedding=[1.0] + [0.0] * (TEST_EMBEDDING_DIM - 1),
        expected_dim=TEST_EMBEDDING_DIM,
    )
    _mark_document_superseded_raw(conn, document_id=old_id)

    hits = client.get("/documents/search", params={"q": "cats"})

    assert hits.status_code == 200
    ids = [h["chunkId"] for h in hits.json()]
    assert old_chunk_id not in ids
    assert new_chunk_id in ids

    # §3.3's own note: "Only default search excludes non-current content,
    # never direct lookup" — direct-by-id GET on the superseded doc still 200s.
    direct = client.get(f"/documents/{old_id}")
    assert direct.status_code == 200
    assert direct.json()["text"] == "about cats"


# The over-fetch multiplier's own hard-negative (a ranked pool where
# superseded chunks outrank current ones, proving `k=limit` alone would
# under-fill) is a `Services`-layer unit test against a fake, deterministic
# ranked repo — `test_services.py::
# test_search_documents_overfetch_prevents_under_fill_when_superseded_chunks_rank_first`.
# A real end-to-end version against live `db.idx.vector.queryNodes` was tried
# here first and dropped: on a tiny (single-digit-chunk) corpus this build's
# HNSW ANN recall is **not** a simple function of `k` — probed live
# (`GRAPH.RO_QUERY`, `ws:probe_stage_c`/`ws:probe_stage_c2`), `k` values many
# times the true node count still returned zero or partial rows for some
# ranked-second clusters, so no small fixed `k`-vs-`limit*multiplier` pairing
# reliably reproduces the under-fill/over-fetch contrast — see
# `claude/graph-dba/falkordb-quirks.md` before relying on ANN result *counts*
# at small scale again. `test_search_documents_excludes_a_superseded_documents_
# chunks` above already proves the real filter end-to-end with real embeddings
# (membership, not exact counts) — reliable because it never depends on ANN
# recall hitting a precise row count.


# ── §11 Workflow definitions & snapshots REST surface (M3 Slice 1) ──────────────


@pytest.fixture()
def wf_client(wf_repo):
    """TestClient whose repo has BOTH ws:test and `reference` wiped (plan F8)."""
    return _wf_client(Services(wf_repo), wf_repo)


@pytest.fixture()
def engine_client(wf_repo):
    """`wf_client` on a server that has the workflow engine."""
    return _wf_client(Services(wf_repo, executor=object()), wf_repo)


def _wf_client(services, wf_repo):
    wf_repo.ensure_user("test", user_id="u1", display_name="Alice")
    app = create_app(
        services,
        context_provider=lambda: CallContext(ws="test", actor="u1"),
        mount_mcp=False,
    )
    return TestClient(app)


DEF_BODY = {
    "key": "onboarding",
    "version": "1",
    "name": "Onboarding",
    "kind": "process",
    "steps": [
        # config is a **string** here — the REST shape (`schemas.py` types it `str`).
        # A `human` step must declare `waitsForHuman` (K-024 U2), and the publish
        # validator normalizes the string before checking it (M-7).
        {"key": "start", "type": "human", "config": '{"waitsForHuman": true}',
         "start": True},
        {"key": "done", "type": "message"},
    ],
    "transitions": [
        {"from": "start", "to": "done", "on": "submitted", "order": 0},
    ],
}


def test_publish_workflow_def_returns_201_and_counts(wf_client):
    r = wf_client.post("/workflow-defs", json=DEF_BODY)

    assert r.status_code == 201
    body = r.json()
    assert body["key"] == "onboarding"
    assert body["stepCount"] == 2
    assert body["transitionCount"] == 1


def test_publish_workflow_def_invalid_kind_is_400(wf_client):
    bad = {**DEF_BODY, "kind": "chatbot"}

    r = wf_client.post("/workflow-defs", json=bad)

    assert r.status_code == 400
    assert r.json()["error"] == "WorkflowDefSpecError"


def test_list_and_get_workflow_def(wf_client):
    wf_client.post("/workflow-defs", json=DEF_BODY)

    listed = wf_client.get("/workflow-defs").json()
    assert any(d["key"] == "onboarding" for d in listed)

    got = wf_client.get("/workflow-defs/onboarding").json()
    assert got["version"] == "1"
    assert got["name"] == "Onboarding"


def test_get_workflow_def_specific_version(wf_client):
    wf_client.post("/workflow-defs", json=DEF_BODY)

    got = wf_client.get("/workflow-defs/onboarding", params={"version": "1"}).json()

    assert got["version"] == "1"


def test_get_workflow_def_missing_is_404(wf_client):
    r = wf_client.get("/workflow-defs/ghost")

    assert r.status_code == 404


def test_materialize_def_creates_snapshot_and_lists_it(wf_client):
    wf_client.post("/workflow-defs", json=DEF_BODY)

    r = wf_client.post("/workflow-defs/onboarding/versions/1/materialize")
    assert r.status_code == 201
    assert r.json()["stepCount"] == 2

    snaps = wf_client.get("/workspaces/test/snapshots").json()
    assert any(s["key"] == "onboarding" and s["version"] == "1" for s in snaps)


def test_materialize_missing_def_is_404(wf_client):
    r = wf_client.post("/workflow-defs/ghost/versions/1/materialize")

    assert r.status_code == 404
    assert r.json()["error"] == "WorkflowDefNotFoundError"


def test_materialize_def_oversized_key_path_param_is_422(wf_client):
    # K-049 §5.4: the materialize route's sibling (`get_workflow_def_structure`)
    # already bounds its `Path()` params; this route didn't. `Path()` rejection
    # happens before the request body/service layer ever runs, so no def needs
    # to exist first — this must be a 422, never a 500 or a hang.
    oversized = "x" * (MAX_KEY_LEN + 1)

    r = wf_client.post(f"/workflow-defs/{oversized}/versions/1/materialize")

    assert r.status_code == 422


def test_materialize_def_oversized_version_path_param_is_422(wf_client):
    oversized = "x" * (MAX_KEY_LEN + 1)

    r = wf_client.post(f"/workflow-defs/onboarding/versions/{oversized}/materialize")

    assert r.status_code == 422


# ── §11 def/snapshot STRUCTURE reads + diff (K-031 observability) ───────────────
#
# Black-box answers to "is what I think is published actually published", "is the
# workspace running the same thing", and "have `reference` and `ws:{id}` gone
# stale independently". Read-only: this surface makes the current publish
# semantics observable, it never changes them.

_STRUCTURE_KEYS = {
    "source", "key", "version", "name", "kind", "startKey",
    "stepCount", "transitionCount", "steps", "transitions",
}
# The same anti-drift guard for the third route: `response_model=` FILTERS
# undeclared fields, so a field added to the service dict but not to
# `WorkflowDiffOut` — or dropped from it — is invisible to field-by-field
# assertions.
_DIFF_KEYS = {
    "key", "version", "defPresent", "snapshotPresent", "inSync",
    "differences", "differenceCount",
}
_DIFF_ENTRY_KEYS = {"path", "def", "snapshot"}


def _wipe_reference(conn):
    """Wipe the global `reference` graph mid-test — the documented live trap.

    A plain helper, deliberately **not** a fixture: it must only ever run inside
    a test that already owns `reference` (i.e. under `wf_repo`/`wf_client`, whose
    fixture wipes it at setup anyway), never autouse or session-scoped.
    """
    db.reference_graph(conn).query("MATCH (n) DETACH DELETE n")


def test_def_structure_read_returns_the_published_spec_exactly(wf_client):
    wf_client.post("/workflow-defs", json=DEF_BODY)

    r = wf_client.get("/workflow-defs/onboarding/versions/1")

    assert r.status_code == 200
    body = r.json()
    # The anti-drift assertion: exact key set, no `startKeys` for one START edge.
    assert set(body) == _STRUCTURE_KEYS
    assert body["source"] == "reference"
    assert (body["key"], body["version"]) == ("onboarding", "1")
    assert (body["name"], body["kind"]) == ("Onboarding", "process")
    assert body["startKey"] == "start"
    assert body["stepCount"] == 2
    assert body["transitionCount"] == 1
    # `config` comes back byte-identical to what was published (rule 8).
    assert body["steps"] == [
        {"key": "done", "type": "message", "config": ""},
        {"key": "start", "type": "human", "config": '{"waitsForHuman": true}'},
    ]
    assert body["transitions"] == [
        {"from": "start", "to": "done", "on": "submitted", "order": 0, "guard": ""},
    ]


def test_republish_is_create_only_on_properties_structure_read_unchanged(wf_client):
    # Pins a **decision**, not a bug: publish is `MERGE … ON CREATE SET`, so an
    # edited re-publish of the same (key, version) leaves stored properties
    # alone. K-031 deliberately does not change that — it makes it observable.
    # The *structural* (additive) half of re-publish is **K-034's**, not tested
    # here.
    wf_client.post("/workflow-defs", json=DEF_BODY)
    before = wf_client.get("/workflow-defs/onboarding/versions/1").json()

    edited = {
        **DEF_BODY,
        "name": "Onboarding EDITED",
        # must stay inside WORKFLOW_KINDS or the re-publish 400s and the test
        # would pin the wrong thing
        "kind": "conversation",
        "steps": [
            # the edited config must keep `waitsForHuman` on the `human` step —
            # dropping it makes the re-publish a 400 (`_validate_def_spec`)
            {"key": "start", "type": "human",
             "config": '{"waitsForHuman": true, "note": "edited"}', "start": True},
            {"key": "done", "type": "message"},
        ],
        "transitions": DEF_BODY["transitions"],
    }
    r = wf_client.post("/workflow-defs", json=edited)
    assert r.status_code == 201

    after = wf_client.get("/workflow-defs/onboarding/versions/1").json()
    assert after == before


# ── K-034 — topology-conflict gate (409) ─────────────────────────────────────
#
# `WorkflowDefConflictError` → 409, same envelope shape as the other workflow
# error handlers. This first test isolates the app-level wiring (handler
# registration) from the gate logic itself — it doesn't matter yet *how* the
# service raises the error, only that the app maps it correctly when it does.


def test_workflow_def_conflict_error_maps_to_409(wf_client, monkeypatch):
    from falkorchat.services import Services, WorkflowDefConflictError

    def _boom(self, ctx, **kwargs):
        raise WorkflowDefConflictError("onboarding v1 topology differs")

    monkeypatch.setattr(Services, "publish_workflow_def", _boom)

    r = wf_client.post("/workflow-defs", json=DEF_BODY)

    assert r.status_code == 409
    assert r.json()["error"] == "WorkflowDefConflictError"
    assert "topology differs" in r.json()["detail"]


def test_republish_with_changed_transition_to_is_409_and_leaves_structure_unchanged(
    wf_client,
):
    # end-to-end proof against the real `_PUBLISH_CYPHER`: a retargeted
    # transition would otherwise MERGE a *parallel* edge beside the old one
    # (§2.1) — the gate must reject before that write happens.
    wf_client.post("/workflow-defs", json=DEF_BODY)
    before = wf_client.get("/workflow-defs/onboarding/versions/1").json()

    conflicting = {
        **DEF_BODY,
        "steps": [*DEF_BODY["steps"], {"key": "escalate", "type": "message"}],
        "transitions": [
            {"from": "start", "to": "escalate", "on": "submitted", "order": 0},
        ],
    }
    r = wf_client.post("/workflow-defs", json=conflicting)

    assert r.status_code == 409
    assert r.json()["error"] == "WorkflowDefConflictError"

    after = wf_client.get("/workflow-defs/onboarding/versions/1").json()
    assert after == before  # exactly the original — no parallel structure minted


def test_republish_with_changed_start_key_is_409_and_leaves_one_start(wf_client):
    # end-to-end proof: a moved start step would otherwise MERGE a *second*
    # `START` edge beside the old one (§2.1) — the gate must reject first.
    wf_client.post("/workflow-defs", json=DEF_BODY)
    before = wf_client.get("/workflow-defs/onboarding/versions/1").json()

    conflicting = {
        **DEF_BODY,
        "steps": [
            {"key": "start", "type": "human", "config": '{"waitsForHuman": true}'},
            {"key": "done", "type": "message", "start": True},  # start moved here
        ],
    }
    r = wf_client.post("/workflow-defs", json=conflicting)

    assert r.status_code == 409
    assert r.json()["error"] == "WorkflowDefConflictError"

    after = wf_client.get("/workflow-defs/onboarding/versions/1").json()
    assert after == before
    assert after["startKey"] == "start"
    assert "startKeys" not in after  # exactly one START edge, not two


def test_materialize_conflict_after_seeded_drift_is_409_and_leaves_snapshot_unchanged(
    wf_client, wf_repo,
):
    # Reproduce the live trap the way it actually arises (§2.2): the reference
    # def stays clean, but the workspace snapshot independently drifts (e.g. via
    # a caller that bypasses `services.py` — `Repository` is a thin, non-
    # validating primitive by design, §3.3). The subsequent service-layer
    # materialize call must reject, not silently mint parallel structure.
    wf_client.post("/workflow-defs", json=DEF_BODY)
    wf_client.post("/workflow-defs/onboarding/versions/1/materialize")

    wf_repo.materialize_snapshot(
        "test", key="onboarding", version="1", name="Onboarding", kind="process",
        start_key="start",
        steps=[
            {"key": "start", "type": "human", "config": '{"waitsForHuman": true}'},
            {"key": "done", "type": "message", "config": ""},
            {"key": "escalate", "type": "message", "config": ""},
        ],
        transitions=[
            {"from": "start", "to": "escalate", "on": "submitted", "order": 0,
             "guard": ""},
        ],
    )
    before = wf_client.get("/workspaces/test/snapshots/onboarding/versions/1").json()

    r = wf_client.post("/workflow-defs/onboarding/versions/1/materialize")

    assert r.status_code == 409
    assert r.json()["error"] == "WorkflowDefConflictError"

    after = wf_client.get("/workspaces/test/snapshots/onboarding/versions/1").json()
    assert after == before  # nothing written — still the seeded, differing content


def test_snapshot_structure_route_404_before_and_200_after_materialize(wf_client):
    wf_client.post("/workflow-defs", json=DEF_BODY)

    missing = wf_client.get("/workspaces/test/snapshots/onboarding/versions/1")
    assert missing.status_code == 404

    wf_client.post("/workflow-defs/onboarding/versions/1/materialize")
    r = wf_client.get("/workspaces/test/snapshots/onboarding/versions/1")

    assert r.status_code == 200
    body = r.json()
    assert set(body) == _STRUCTURE_KEYS
    assert body["source"] == "workspace"
    # identical to the def body apart from `source` — hand-diffable with `jq`
    def_body = wf_client.get("/workflow-defs/onboarding/versions/1").json()
    assert {**body, "source": "reference"} == def_body


def test_def_structure_404_for_unknown_key_and_unknown_version(wf_client):
    wf_client.post("/workflow-defs", json=DEF_BODY)

    assert wf_client.get("/workflow-defs/ghost/versions/1").status_code == 404
    r = wf_client.get("/workflow-defs/onboarding/versions/99")
    assert r.status_code == 404
    assert r.json()["error"] == "WorkflowDefNotFoundError"


def test_structure_response_model_serializes_from_not_from_underscore(wf_client):
    wf_client.post("/workflow-defs", json=DEF_BODY)

    tr = wf_client.get("/workflow-defs/onboarding/versions/1").json()["transitions"][0]

    assert set(tr) == {"from", "to", "on", "order", "guard"}
    assert tr["from"] == "start"


def test_structure_response_model_start_keys_omission_all_three_directions():
    # Pins the `response_model_exclude_unset=True` decision (K-031). `exclude_none`
    # would be the obvious mechanism and is WRONG here: `startKey` is itself
    # nullable, so `exclude_none` would silently drop it for a root with no `START`
    # edge — an observability endpoint hiding exactly the anomaly it exists to show.
    # `exclude_unset` keys off which fields the service actually put in the dict,
    # so "absent" and "explicitly null" stay distinguishable. No graph needed, and
    # deliberately no dependency on how a two-`START` root arises (that is K-034's).
    from fastapi import FastAPI

    from falkorchat.schemas import WorkflowDefStructureOut

    base = {
        "source": "reference", "key": "a", "version": "1", "name": "A",
        "kind": "process", "stepCount": 1, "transitionCount": 1,
        "steps": [{"key": "s", "type": "human", "config": "{}"}],
        "transitions": [
            {"from": "s", "to": "s", "on": "go", "order": 0, "guard": ""}
        ],
    }
    app = FastAPI()

    def route(payload):
        return lambda: payload

    for path, payload in (
        ("/one", {**base, "startKey": "s"}),
        ("/two", {**base, "startKey": "a", "startKeys": ["a", "b"]}),
        ("/none", {**base, "startKey": None}),
    ):
        app.get(
            path,
            response_model=WorkflowDefStructureOut,
            response_model_exclude_unset=True,
        )(route(payload))
    c = TestClient(app)

    one = c.get("/one").json()
    assert "startKeys" not in one and one["startKey"] == "s"

    two = c.get("/two").json()
    assert two["startKeys"] == ["a", "b"] and two["startKey"] == "a"

    # the anomaly case: a root with no START edge keeps an explicit null `startKey`
    no_start = c.get("/none").json()
    assert "startKey" in no_start and no_start["startKey"] is None
    assert "startKeys" not in no_start


def test_diff_identical_def_and_snapshot_is_in_sync(wf_client):
    wf_client.post("/workflow-defs", json=DEF_BODY)
    wf_client.post("/workflow-defs/onboarding/versions/1/materialize")

    body = wf_client.get(
        "/workspaces/test/snapshots/onboarding/versions/1/diff"
    ).json()

    assert set(body) == _DIFF_KEYS
    assert body["inSync"] is True
    assert body["differenceCount"] == 0
    assert body["differences"] == []
    assert (body["defPresent"], body["snapshotPresent"]) == (True, True)


def test_diff_reports_divergence_after_the_documented_reseed_trap(wf_client, conn):
    # Reproduce the live trap exactly: publish + materialize, then a `pytest` /
    # `test_queries.sh` run wipes `reference` while `ws:{id}` survives, and a
    # naive re-seed republishes an *edited* def into the now-empty `reference`.
    # Every edit lands because that re-publish is a fresh CREATE — this fixture
    # depends on create semantics only, never on K-034's additive semantics.
    wf_client.post("/workflow-defs", json=DEF_BODY)
    wf_client.post("/workflow-defs/onboarding/versions/1/materialize")
    _wipe_reference(conn)

    edited = {
        **DEF_BODY,
        "name": "Onboarding v2",
        "steps": [
            {"key": "start", "type": "human",
             "config": '{"waitsForHuman": true, "note": "edited"}', "start": True},
            {"key": "done", "type": "message"},
            {"key": "escalate", "type": "message"},
        ],
        "transitions": [
            {"from": "start", "to": "done", "on": "submitted", "order": 0,
             "guard": '{"kind":"cmp","op":"eq","path":"ctx.status","value":"ok"}'},
        ],
    }
    assert wf_client.post("/workflow-defs", json=edited).status_code == 201

    body = wf_client.get(
        "/workspaces/test/snapshots/onboarding/versions/1/diff"
    ).json()

    assert body["inSync"] is False
    # entry-level anti-drift: `def_` must serialize under its `def` alias, and no
    # entry field may appear or vanish unnoticed.
    assert set(body["differences"][0]) == _DIFF_ENTRY_KEYS
    seen = {d["path"]: (d["def"], d["snapshot"]) for d in body["differences"]}
    assert seen["meta.name"] == ("Onboarding v2", "Onboarding")
    assert seen["steps[escalate]"] == ("present", "absent")
    assert seen["steps[start].config"] == (
        '{"waitsForHuman": true, "note": "edited"}', '{"waitsForHuman": true}'
    )
    assert seen["transitions[start->done@submitted#0].guard"] == (
        '{"kind":"cmp","op":"eq","path":"ctx.status","value":"ok"}', ""
    )
    assert body["differenceCount"] == len(body["differences"]) == 4


def test_diff_def_missing_snapshot_present_is_200_with_presence_flags(
    wf_client, conn
):
    wf_client.post("/workflow-defs", json=DEF_BODY)
    wf_client.post("/workflow-defs/onboarding/versions/1/materialize")
    _wipe_reference(conn)

    r = wf_client.get("/workspaces/test/snapshots/onboarding/versions/1/diff")

    assert r.status_code == 200
    body = r.json()
    assert (body["defPresent"], body["snapshotPresent"]) == (False, True)
    assert body["inSync"] is False
    assert body["differences"] == []


def test_diff_both_absent_is_404(wf_client):
    r = wf_client.get("/workspaces/test/snapshots/ghost/versions/1/diff")

    assert r.status_code == 404
    assert r.json()["error"] == "WorkflowDefNotFoundError"


# ── FR-10 workspace readiness (web-api-coverage plan §3.1c / U2) ────────────────
#
# The HTTP form of `scripts/verify_workflows.sh`. Always 200 — readiness is a
# report, never a 404/error condition. The service layer (`test_services.py`)
# exhaustively covers the presence/sync/tripwire logic against a fake repo;
# this is the contract test that the route is wired and shaped correctly.

_READINESS_KEYS = {"state", "ready", "defs", "postSuccess"}
_READINESS_ENTRY_KEYS = {
    "key", "version", "optional", "defPresent", "snapshotPresent", "inSync", "problems",
}
_POST_SUCCESS_KEYS = {
    "defKey", "defVersion", "sampleSize", "postedCount", "rate", "status",
}


def test_readiness_route_not_ready_when_nothing_seeded(engine_client):
    r = engine_client.get("/workspaces/test/readiness")

    assert r.status_code == 200
    body = r.json()
    assert set(body) == _READINESS_KEYS
    assert body["ready"] is False
    assert body["state"] == "not-ready"
    assert [(d["key"], d["version"]) for d in body["defs"]] == list(DEMO_EXPECTED_DEFS)
    for entry in body["defs"]:
        assert set(entry) == _READINESS_ENTRY_KEYS
        assert (entry["defPresent"], entry["snapshotPresent"]) == (False, False)
    # the workflow that answers a mention is missing; the example is just not loaded
    triage, access_request = body["defs"]
    assert triage["optional"] is False
    assert triage["problems"] == [
        "triage@v1: not published in `reference` at this version",
        "triage@v1: not materialized into ws:test at this version",
    ]
    assert access_request["optional"] is True
    assert access_request["problems"] == []
    # no WorkflowRuns exist in this fresh ws:test graph — "no data", not 0%
    post_success = body["postSuccess"]
    assert set(post_success) == _POST_SUCCESS_KEYS
    assert post_success["defKey"] == config.TRIGGER_DEF_KEY
    assert post_success["defVersion"] == config.TRIGGER_DEF_VERSION
    assert post_success["sampleSize"] == 0
    assert post_success["postedCount"] == 0
    assert post_success["rate"] is None
    assert post_success["status"] == "no-data"


def test_readiness_route_ready_when_both_demo_defs_published_and_synced(engine_client):
    for key, version in DEMO_EXPECTED_DEFS:
        body = {**DEF_BODY, "key": key, "version": version}
        assert engine_client.post("/workflow-defs", json=body).status_code == 201
        r = engine_client.post(f"/workflow-defs/{key}/versions/{version}/materialize")
        assert r.status_code == 201

    r = engine_client.get("/workspaces/test/readiness")

    assert r.status_code == 200
    body = r.json()
    assert body["ready"] is True
    assert body["state"] == "ready"
    for entry in body["defs"]:
        assert (entry["defPresent"], entry["snapshotPresent"], entry["inSync"]) == (
            True, True, True,
        )
        assert entry["problems"] == []
    # publishing/materializing the demo defs starts no WorkflowRuns — still "no data"
    assert body["postSuccess"]["status"] == "no-data"
    assert body["postSuccess"]["sampleSize"] == 0


def test_readiness_route_says_the_engine_is_off(wf_client):
    body = wf_client.get("/workspaces/test/readiness").json()

    assert set(body) == _READINESS_KEYS
    assert (body["state"], body["ready"]) == ("workflow-engine-off", False)


# ── U12 run-inspection REST reads (AC-5 observability seam) ─────────────────────


def _seed_run(conn):
    """Seed a debug run with one StepRun + one TraceEvent directly in ws:test."""
    g = db.workspace_graph(conn, "test")
    g.query(
        "CREATE (r:WorkflowRun {runId:'r1', status:'done', stepCount:1, maxSteps:12, "
        "trace:true, ctx:'{}', startedAt:1, endedAt:9, waitingThreadId:''})"
    )
    g.query(
        "MATCH (r:WorkflowRun {runId:'r1'}) "
        "CREATE (r)-[:HAS_STEP_RUN]->(sr:StepRun {stepRunId:'sr1', stepKey:'intake', "
        "status:'done', startedAt:1, endedAt:2, input:'', output:'asked a question'})"
    )
    g.query(
        "MATCH (sr:StepRun {stepRunId:'sr1'}) "
        "CREATE (sr)-[:TRACED]->(te:TraceEvent {traceId:'te1', seq:0, "
        "kind:'node_rationale', at:1, payload:'asked a question'})"
    )


def test_get_workflow_run(client, conn):
    _seed_run(conn)
    r = client.get("/workflow-runs/r1")
    assert r.status_code == 200
    body = r.json()
    assert body["runId"] == "r1"
    assert body["status"] == "done"


def test_get_workflow_run_missing_is_404(client):
    r = client.get("/workflow-runs/ghost")
    assert r.status_code == 404


def test_get_workflow_step_runs(client, conn):
    _seed_run(conn)
    r = client.get("/workflow-runs/r1/step-runs")
    assert r.status_code == 200
    rows = r.json()
    assert [s["stepKey"] for s in rows] == ["intake"]


def test_get_workflow_trace(client, conn):
    _seed_run(conn)
    r = client.get("/workflow-runs/r1/trace")
    assert r.status_code == 200
    events = r.json()
    assert events and events[0]["kind"] == "node_rationale"


# ── K-036 web-api-coverage: thread-scoped reads (FR-2/FR-8, Wave 2) ──────────


def _seed_run_for_thread(
    conn, *, thread_id, run_id, started_at, status="running",
    ended_at=None, def_key="triage", def_version="1",
):
    """Seed a minimal WorkflowRun -[:TRIGGERED_BY]-> Message directly in ws:test.

    The trigger message need not sit on the thread's actual HEAD/TAIL chain —
    `find_runs_for_thread` only needs `Message.threadId`, not thread structure.
    """
    g = db.workspace_graph(conn, "test")
    g.query(
        "CREATE (m:Message {msgId: $msgId, text: 'trigger', role: 'user', "
        "                    createdAt: $startedAt, threadId: $threadId}) "
        "CREATE (r:WorkflowRun {runId: $runId, status: $status, defKey: $defKey, "
        "                       defVersion: $defVersion, startedAt: $startedAt, "
        "                       endedAt: $endedAt, stepCount: 0, maxSteps: 12, "
        "                       trace: false, ctx: '{}', waitingThreadId: ''}) "
        "CREATE (r)-[:TRIGGERED_BY]->(m)",
        {
            "msgId": f"trig-{run_id}", "runId": run_id, "status": status,
            "defKey": def_key, "defVersion": def_version, "startedAt": started_at,
            "endedAt": ended_at, "threadId": thread_id,
        },
    )


def _add_to_channel(conn, *, member_id, channel_id):
    """Raw MEMBER_OF write — no repository method exists yet (test_repository.py's
    `_add_to_channel` docstring explains the gap); anchors label-agnostically on
    `userId OR agentId`, same pattern `advance_cursor` uses in production."""
    db.workspace_graph(conn, "test").query(
        "MATCH (mem) WHERE mem.userId = $memberId OR mem.agentId = $memberId "
        "MATCH (c:Channel {channelId: $channelId}) "
        "MERGE (mem)-[:MEMBER_OF]->(c)",
        {"memberId": member_id, "channelId": channel_id},
    )


def test_thread_workflow_runs_empty_when_none(client):
    cid = _new_channel(client)
    tid = _new_thread(client, cid)

    r = client.get(f"/threads/{tid}/workflow-runs")

    assert r.status_code == 200
    assert r.json() == []


def test_thread_workflow_runs_populated_newest_first(client, conn):
    cid = _new_channel(client)
    tid = _new_thread(client, cid)
    _seed_run_for_thread(conn, thread_id=tid, run_id="r1", started_at=1000)
    _seed_run_for_thread(conn, thread_id=tid, run_id="r2", started_at=2000)

    r = client.get(f"/threads/{tid}/workflow-runs")

    assert r.status_code == 200
    assert [x["runId"] for x in r.json()] == ["r2", "r1"]


def test_thread_workflow_runs_respects_limit_query_param(client, conn):
    cid = _new_channel(client)
    tid = _new_thread(client, cid)
    _seed_run_for_thread(conn, thread_id=tid, run_id="r1", started_at=1000)
    _seed_run_for_thread(conn, thread_id=tid, run_id="r2", started_at=2000)

    r = client.get(f"/threads/{tid}/workflow-runs", params={"limit": 1})

    assert r.status_code == 200
    assert [x["runId"] for x in r.json()] == ["r2"]


def test_thread_workflow_runs_limit_bounds_are_422(client):
    cid = _new_channel(client)
    tid = _new_thread(client, cid)

    assert (
        client.get(f"/threads/{tid}/workflow-runs", params={"limit": 0}).status_code
        == 422
    )
    assert (
        client.get(f"/threads/{tid}/workflow-runs", params={"limit": 51}).status_code
        == 422
    )


def test_thread_workflow_runs_unknown_thread_404(client):
    r = client.get("/threads/ghost/workflow-runs")
    assert r.status_code == 404


def test_thread_participants_both_kinds(client, conn):
    cid = _new_channel(client)
    tid = _new_thread(client, cid)
    Repository(conn).ensure_agent("test", agent_id="a1", name="Bot")
    _add_to_channel(conn, member_id="u1", channel_id=cid)  # u1: seeded by `client`
    _add_to_channel(conn, member_id="a1", channel_id=cid)

    r = client.get(f"/threads/{tid}/participants")

    assert r.status_code == 200
    rows = r.json()
    assert {(row["memberId"], row["kind"]) for row in rows} == {
        ("u1", "User"), ("a1", "Agent"),
    }


def test_thread_participants_only_human(client, conn):
    cid = _new_channel(client)
    tid = _new_thread(client, cid)
    _add_to_channel(conn, member_id="u1", channel_id=cid)

    r = client.get(f"/threads/{tid}/participants")

    assert r.status_code == 200
    assert [row["kind"] for row in r.json()] == ["User"]


def test_thread_participants_only_agent(client, conn):
    cid = _new_channel(client)
    tid = _new_thread(client, cid)
    Repository(conn).ensure_agent("test", agent_id="a1", name="Bot")
    _add_to_channel(conn, member_id="a1", channel_id=cid)

    r = client.get(f"/threads/{tid}/participants")

    assert r.status_code == 200
    assert [row["kind"] for row in r.json()] == ["Agent"]


def test_thread_participants_empty_when_channel_has_no_members(client):
    cid = _new_channel(client)
    tid = _new_thread(client, cid)

    r = client.get(f"/threads/{tid}/participants")

    assert r.status_code == 200
    assert r.json() == []


def test_thread_participants_unknown_thread_404(client):
    r = client.get("/threads/ghost/participants")
    assert r.status_code == 404


# ── K-101: whitespace-only message text is a 400 through REST (no database) ─────


@pytest.fixture()
def fake_client():
    """A throwaway app over `Services(FakeRepo())`: touches no graph at all."""
    from test_services import FakeRepo

    repo = FakeRepo()
    repo.threads.add("t1")
    repo.members.add("u1")
    app = create_app(
        Services(repo),
        context_provider=lambda: CallContext(ws="test", actor="u1"),
        mount_mcp=False,
    )
    return TestClient(app), repo


def test_post_whitespace_only_message_is_400_input_bound_error(fake_client):
    """Stakeholder decision (K-101): `"   "` passes `PostMessageIn`'s
    `min_length=1` and is refused by the service — the generic
    `ServiceError` handler's 400 envelope, not the 201 it used to get."""
    client, repo = fake_client

    r = client.post("/threads/t1/messages", json={"text": "   "})

    assert r.status_code == 400
    assert r.json() == {
        "error": "InputBoundError",
        "detail": "message text must not be empty or whitespace-only",
    }
    assert not [c for c in repo.calls if c[0].startswith("post_")]


def test_post_empty_message_is_still_422_from_pydantic(fake_client):
    client, _ = fake_client

    r = client.post("/threads/t1/messages", json={"text": ""})

    assert r.status_code == 422


def test_post_nonblank_message_is_still_201(fake_client):
    client, _ = fake_client

    r = client.post("/threads/t1/messages", json={"text": " hi "})

    assert r.status_code == 201
    assert r.json()["text"] == " hi "
