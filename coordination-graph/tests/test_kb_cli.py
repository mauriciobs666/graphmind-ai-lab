"""`KbHttp` against a real local stdlib server, and the `kb-*` subcommands through `cli.main` over the fakes."""
from __future__ import annotations

import fcntl
import json
import socket
import threading
import time
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from coordgraph import cli, commands_kb, kbsync
from coordgraph.config import Config
from coordgraph.kbsync import KbHttp, KbHttpError
from tests.kbfakes import make_engine


class Server:
    """Records requests; answers per `plan` (a status, body, optional delay) keyed by (method, path-prefix)."""

    def __init__(self):
        self.seen: list[tuple[str, str, dict]] = []
        self.plan: dict[tuple[str, str], tuple[int, dict, float]] = {}
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _handle(self):
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n) or b"{}")
                outer.seen.append((self.command, self.path, body))
                status, payload, delay = next((v for (m, p), v in outer.plan.items()
                                               if m == self.command and self.path.startswith(p)), (200, {}, 0))
                time.sleep(delay)
                raw = json.dumps(payload).encode()
                try:
                    self.send_response(status)
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                except OSError:
                    pass

            do_GET = do_POST = do_DELETE = _handle

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.srv.daemon_threads = True
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    @property
    def url(self):
        return f"http://127.0.0.1:{self.srv.server_address[1]}"


@pytest.fixture
def server():
    s = Server()
    yield s
    s.srv.shutdown()
    s.srv.server_close()


def test_post_sends_the_kb_mirror_identity_and_returns_the_receipt(server):
    server.plan[("POST", "/documents")] = (201, {"documentId": "d1", "autoSuperseded": False}, 0)
    receipt = KbHttp(server.url, 2).post_document("Title", "Body")
    assert receipt["documentId"] == "d1"
    assert server.seen == [("POST", "/documents", {"text": "Body", "title": "Title", "sourceFormat": "markdown",
                                                    "producedBy": "kb-mirror"})]


def test_delete_treats_404_as_done_and_other_errors_as_failures(server):
    server.plan[("DELETE", "/documents/gone")] = (404, {"detail": "nope"}, 0)
    server.plan[("DELETE", "/documents/bad")] = (500, {"detail": "boom"}, 0)
    http = KbHttp(server.url, 2)
    http.delete_document("gone")
    with pytest.raises(KbHttpError, match="HTTP 500") as err:
        http.delete_document("bad")
    assert err.value.status == 500 and not err.value.timed_out


def test_a_client_timeout_is_flagged_outcome_unknown_and_a_refused_connection_is_not(server):
    server.plan[("POST", "/documents")] = (201, {"documentId": "d1"}, 1.0)
    with pytest.raises(KbHttpError) as slow:
        KbHttp(server.url, 0.2).post_document("T", "B")
    assert slow.value.timed_out and not slow.value.not_accepted
    server.srv.shutdown()
    server.srv.server_close()
    with pytest.raises(KbHttpError) as down:
        KbHttp(server.url, 0.5).post_document("T", "B")
    assert not down.value.timed_out and down.value.not_accepted


def test_a_receipt_without_a_document_id_is_an_error(server):
    server.plan[("POST", "/documents")] = (201, {"chunkCount": 1}, 0)
    with pytest.raises(KbHttpError, match="without documentId"):
        KbHttp(server.url, 2).post_document("T", "B")


@pytest.fixture
def raw_server():
    """`raw_server(bytes)` answers one request, read in full, with exactly those bytes and closes."""
    def start(answer: bytes) -> str:
        listener = socket.create_server(("127.0.0.1", 0))

        def serve():
            conn, _ = listener.accept()
            with listener, conn:
                got = conn.recv(65536)
                while b"\r\n\r\n" not in got:
                    got += conn.recv(65536)
                head, body = got.split(b"\r\n\r\n", 1)
                length = next(h for h in head.split(b"\r\n") if h.lower().startswith(b"content-length"))
                size = int(length.split(b":")[1])
                while len(body) < size:
                    body += conn.recv(65536)
                conn.sendall(answer)

        threading.Thread(target=serve, daemon=True).start()
        return f"http://127.0.0.1:{listener.getsockname()[1]}"

    return start


@pytest.mark.parametrize(("answer", "not_accepted"), [
    (b"", False),  # dropped before any answer
    (b"garbage\r\n\r\n", False),
    (b"HTTP/1.1 201 Created\r\nContent-Length: 99\r\n\r\n{\"docum", False),  # dropped inside the receipt
    (b"HTTP/1.1 201 Created\r\nContent-Length: 3\r\n\r\nabc", False),
    (b"HTTP/1.1 201 Created\r\nContent-Length: 2\r\n\r\n{}", False),  # a receipt without a document id
    (b"HTTP/1.1 500 Oops\r\nContent-Length: 0\r\n\r\n", False),
    (b"HTTP/1.1 500 Oops\r\nContent-Length: 99\r\n\r\nInter", False),  # dropped inside the error body
    (b"HTTP/1.1 503 Busy\r\nContent-Length: 0\r\n\r\n", False),
    (b"HTTP/1.1 400 Bad\r\nContent-Length: 0\r\n\r\n", True),
    (b"HTTP/1.1 404 No agent\r\nContent-Length: 0\r\n\r\n", True),
])
def test_only_an_answer_that_rules_out_a_stored_document_is_flagged_not_accepted(raw_server, answer, not_accepted):
    with pytest.raises(KbHttpError) as err:
        KbHttp(raw_server(answer), 2).post_document("T", "B")
    assert err.value.not_accepted is not_accepted


def test_a_connection_lost_while_sending_the_request_is_not_flagged_not_accepted(monkeypatch):
    # `urlopen` wraps an error of the sending side in `URLError`, like a refused connection; only the refusal
    # proves that falkor-chat stored nothing
    def reset(*_, **__):
        raise urllib.error.URLError(ConnectionResetError(104, "Connection reset by peer"))

    monkeypatch.setattr(kbsync.urllib.request, "urlopen", reset)
    with pytest.raises(KbHttpError, match="reset by peer") as err:
        KbHttp("http://127.0.0.1:1", 2).post_document("T", "B")
    assert not err.value.not_accepted and not err.value.timed_out


def test_health(server):
    server.plan[("GET", "/health")] = (503, {}, 0)
    with pytest.raises(KbHttpError, match="503"):
        KbHttp(server.url, 2).health()


# --- the subcommands -------------------------------------------------------------------------------

ONE = "# T\n\n## Alpha\n\nAlpha body.\n"


@pytest.fixture
def repo(tmp_path, monkeypatch):
    (tmp_path / "coordination-graph").mkdir()
    (tmp_path / "coordination-graph" / "kb-files.txt").write_text("# registry\nkb/a.md\nkb/missing.md\n")
    (tmp_path / "kb").mkdir()
    (tmp_path / "kb" / "a.md").write_text(ONE)
    monkeypatch.setenv("COORDGRAPH_REPO_ROOT", str(tmp_path))
    monkeypatch.setenv("COORDGRAPH_STATE_DIR", str(tmp_path / "state"))
    engine, mirror, chat, _ = make_engine()
    monkeypatch.setattr(commands_kb, "_build", lambda args: (Config.from_env(), tmp_path, None, mirror))
    monkeypatch.setattr(commands_kb, "_engine", lambda cfg, db, graph: engine)
    return tmp_path, mirror, chat


def test_kb_sync_reports_each_section_and_an_unreadable_file_without_aborting(repo, capsys):
    root, mirror, chat = repo
    assert cli.main(["kb-sync"]) == 2  # kb/missing.md is registered but not on disk
    cap = capsys.readouterr()
    assert "synced\tkb/a.md § Alpha" in cap.out and "failed\tkb/missing.md" in cap.out
    assert chat.posts() == ["Alpha"]
    assert cli.main(["kb-sync", "kb/a.md"]) == 0  # named path: settled


def test_kb_sync_rejects_a_path_that_is_not_registered(repo, capsys):
    assert cli.main(["kb-sync", "kb/other.md"]) == 2
    assert "not a registered KB file" in capsys.readouterr().out


def test_kb_sync_launches_a_detached_finish_only_when_a_section_is_pending(repo, monkeypatch):
    root, mirror, chat = repo
    (root / "coordination-graph" / "kb-files.txt").write_text("kb/a.md\n")
    launched = []
    monkeypatch.setattr(commands_kb, "detach_finish", lambda cfg, confirm, graph: launched.append(1))
    assert cli.main(["kb-sync", "--detach-finish"]) == 0 and launched == []
    chat.hold_new = True
    (root / "kb" / "a.md").write_text(ONE.replace("body.", "body v2."))
    assert cli.main(["kb-sync", "--detach-finish"]) == 2 and launched == [1]


def test_detach_finish_starts_a_session_leader_with_no_inherited_pipes(tmp_path):
    cfg = Config.from_env({"COORDGRAPH_STATE_DIR": str(tmp_path / "s")})
    calls = []
    commands_kb.detach_finish(cfg, popen=lambda argv, **kw: calls.append((argv, kw)))
    argv, kw = calls[0]
    assert argv[-1] == "kb-finish" and kw["start_new_session"] is True
    assert kw["stdin"] == commands_kb.subprocess.DEVNULL and kw["stdout"].name.endswith("hook.log")


def test_kb_status_exit_codes_and_output(repo, capsys):
    root, mirror, chat = repo
    (root / "coordination-graph" / "kb-files.txt").write_text("kb/a.md\n")
    assert cli.main(["kb-status"]) == 2  # unmirrored: "not complete", as for every kb-* command
    assert "unmirrored\tkb/a.md § Alpha" in capsys.readouterr().out
    cli.main(["kb-sync"])
    capsys.readouterr()
    assert cli.main(["kb-status"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("KB mirror: last sync 19") or out.startswith("KB mirror: last sync 1970")
    (root / "kb" / "a.md").write_text(ONE.replace("body.", "edited."))
    assert cli.main(["kb-status", "--ids", chat.current()[0]["id"]]) == 2
    assert "stale\tkb/a.md § Alpha\tstale — read `kb/a.md` § `Alpha`" in capsys.readouterr().out


def test_kb_status_lists_failed_documents_degraded_when_searchable_failed_doc_when_not(repo, capsys):
    root, mirror, chat = repo
    (root / "coordination-graph" / "kb-files.txt").write_text("kb/a.md\n")
    cli.main(["kb-sync"])
    capsys.readouterr()
    [d] = chat.current()
    chat.failed.add(d["id"])
    assert cli.main(["kb-status"]) == 0  # still searchable: informational
    assert f"degraded\tkb/a.md § Alpha\t{d['id']}: extraction failed, still searchable" in capsys.readouterr().out
    chat.held.add(d["id"])
    assert cli.main(["kb-status"]) == 2
    assert "failed-doc\tkb/a.md § Alpha" in capsys.readouterr().out


def test_kb_status_exits_1_only_when_it_could_not_run(repo, monkeypatch, capsys):
    monkeypatch.setattr(commands_kb.kbsync.KbSync,
                        "read_all", lambda self: (_ for _ in ()).throw(RuntimeError("graph gone")))
    assert cli.main(["kb-status"]) == 1
    assert "graph gone" in capsys.readouterr().err


def test_an_unforeseen_error_in_one_file_loses_only_that_files_outcomes(repo, monkeypatch, capsys):
    """F6: the isolation lesson of S3: one file's crash is a `failed` outcome, the other file still syncs."""
    root, mirror, chat = repo
    (root / "kb" / "b.md").write_text("# T\n\n## Beta\n\nBeta body.\n")
    (root / "coordination-graph" / "kb-files.txt").write_text("kb/a.md\nkb/b.md\n")
    real = commands_kb.kbsync.KbSync.sync_file

    def flaky(self, doc, ctx, rows):
        if doc.path == "kb/a.md":
            raise RuntimeError("boom")
        return real(self, doc, ctx, rows)

    monkeypatch.setattr(commands_kb.kbsync.KbSync, "sync_file", flaky)
    assert cli.main(["kb-sync"]) == 2
    out = capsys.readouterr().out
    assert "failed\tkb/a.md" in out and "boom" in out and "synced\tkb/b.md § Beta" in out
    assert chat.posts() == ["Beta"]


def test_kb_reconcile_exit_codes(repo, capsys):
    root, mirror, chat = repo
    (root / "coordination-graph" / "kb-files.txt").write_text("kb/a.md\n")
    cli.main(["kb-sync"])
    assert cli.main(["kb-reconcile"]) == 0
    chat.plant("stray", producer="kb-mirror", title="stray")
    assert cli.main(["kb-reconcile"]) == 2 and "orphan" in capsys.readouterr().out


def test_kb_finish_is_single_instance_and_a_second_one_exits_quietly(repo, capsys):
    root, mirror, chat = repo
    (root / "state").mkdir()
    with open(root / "state" / "kb-finish.lock", "w") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert cli.main(["kb-finish", "--once"]) == 0
    assert "another kb-finish is running" in capsys.readouterr().err
    assert cli.main(["kb-finish", "--once"]) == 0


def test_the_kb_commands_refuse_a_shared_falkordb_port_without_connecting(monkeypatch, capsys):
    monkeypatch.setenv("COORDGRAPH_FALKORDB_PORT", "6379")
    monkeypatch.delenv("COORDGRAPH_EPHEMERAL_PORT", raising=False)
    for cmd in ("kb-sync", "kb-status", "kb-reconcile", "kb-finish"):
        assert cli.main([cmd]) == 1
        assert "refusing" in capsys.readouterr().err


def test_a_sync_never_needs_wilib_and_the_engine_imports_no_sync_incompatible_module():
    assert "wilib" not in vars(kbsync) and "identity" not in vars(kbsync)
    assert "wilib" not in vars(commands_kb) and "identity" not in vars(commands_kb)


# --- F1: the falkor-chat endpoint is named together with the ephemeral FalkorDB ---------------------

@pytest.fixture
def real_engine(monkeypatch, tmp_path):
    """The real `_engine` over a mirror that connected (as it always does) through the ephemeral override."""
    monkeypatch.setenv("COORDGRAPH_REPO_ROOT", str(tmp_path))
    monkeypatch.setenv("COORDGRAPH_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("COORDGRAPH_FALKORDB_PORT", "16399")
    monkeypatch.setenv("COORDGRAPH_EPHEMERAL_PORT", "16399")
    monkeypatch.delenv("COORDGRAPH_KB_URL", raising=False)
    made = []

    def no_request(*a, **kw):
        made.append(a)
        raise AssertionError("a KbHttp was built for a refused endpoint")

    monkeypatch.setattr(commands_kb.kbsync, "KbHttp", no_request)
    monkeypatch.setattr(commands_kb, "_build", lambda args: (Config.from_env(), tmp_path, None, None))
    return made


@pytest.mark.parametrize("url", [None, "http://localhost:8200", "http://127.0.0.1:8200/",
                                 "http://falkor-chat.example:9000", "http://10.0.0.5:9000"])
def test_an_ephemeral_mirror_refuses_an_unset_or_shared_falkor_chat_url_before_any_request(
        real_engine, monkeypatch, capsys, url):
    if url:
        monkeypatch.setenv("COORDGRAPH_KB_URL", url)
    for cmd in ("kb-sync", "kb-status", "kb-reconcile", "kb-finish"):
        assert cli.main([cmd]) == 1
        assert "refusing" in capsys.readouterr().err
    assert real_engine == []


def test_an_ephemeral_mirror_accepts_a_loopback_scratch_falkor_chat(monkeypatch):
    monkeypatch.setenv("COORDGRAPH_KB_URL", "http://127.0.0.1:18200")
    cfg = Config.from_env()
    commands_kb._engine(cfg, type("Db", (), {"select_graph": lambda s, k: None})(), None)


def test_the_engine_carries_the_configured_retry_bounds(monkeypatch):
    monkeypatch.setenv("COORDGRAPH_KB_URL", "http://127.0.0.1:18200")
    monkeypatch.setenv("COORDGRAPH_KB_RETRY_MAX", "7")
    monkeypatch.setenv("COORDGRAPH_KB_RETRY_BACKOFF_S", "12")
    monkeypatch.setenv("COORDGRAPH_KB_RETRY_RUN_CAP", "5")
    eng = commands_kb._engine(Config.from_env(), type("Db", (), {"select_graph": lambda s, k: None})(), None)
    assert (eng.retry_max, eng.retry_backoff_ms, eng.retry_run_cap) == (7, 12_000, 5)


def test_kb_status_failed_doc_line_uses_the_configured_retry_maximum(repo, monkeypatch, capsys):
    root, mirror, chat = repo
    (root / "coordination-graph" / "kb-files.txt").write_text("kb/a.md\n")
    cli.main(["kb-sync"])
    [d] = chat.current()
    chat.failed.add(d["id"])
    chat.held.add(d["id"])
    for s in mirror.sections.values():
        s["retryCount"], s["lastRetryAt"] = 1, 1_700_000_000_000
    monkeypatch.setenv("COORDGRAPH_KB_RETRY_MAX", "9")
    capsys.readouterr()
    assert cli.main(["kb-status"]) == 2
    assert "(retry 1 of 9, last 2023-11-14T22:13:20Z)" in capsys.readouterr().out


# --- the closing line of an incomplete run ---------------------------------------------------------------

def test_the_incomplete_line_promises_a_retry_only_for_what_will_be_retried(capsys):
    held = kbsync.KbOutcome("a.md", "H", "failed", "the last submission failed; retry limit reached (3); x")
    waiting = kbsync.KbOutcome("a.md", "P", "pending", "submitted")

    def closing(*outcomes):
        assert commands_kb._report(list(outcomes), "kb-sync") == 2
        err = capsys.readouterr().err
        assert "this update is not complete — say so" in err
        return "retried by the next `kb-sync`" in err, "at its retry limit is not retried" in err

    assert closing(waiting) == (True, False)
    assert closing(held) == (False, True)
    assert closing(held, waiting) == (True, True)
    refused = kbsync.KbOutcome("a.md", "R", "refused", "claim text duplicates 'X' (b.md)")
    assert closing(refused) == (False, False) and closing(refused, waiting) == (True, False)


@pytest.mark.parametrize("limit", ["", "; retry limit reached (3); y"])
def test_the_closing_follows_a_line_that_names_kb_reconcile(capsys, limit):
    def closing(detail):
        commands_kb._report([kbsync.KbOutcome("a.md", "H", "failed", detail)], "kb-finish")
        return "where a line names `kb-reconcile`, run that instead of `kb-sync`" in capsys.readouterr().err

    assert closing(f"x{limit}; `kb-reconcile`, not `kb-sync`, submits it again")
    assert not closing(f"x{limit}; `kb-sync` submits it again")


def test_kb_finish_reads_the_files_as_they_are_now_so_a_moved_claim_is_not_deleted(repo):
    root, mirror, chat = repo
    (root / "coordination-graph" / "kb-files.txt").write_text("kb/a.md\n")
    facts = "# T\n\n## A\n<!-- kb-split: bullets -->\n\n{}\n\n## B\n<!-- kb-split: bullets -->\n\n{}\n"
    (root / "kb" / "a.md").write_text(facts.format("- x\n- y", "- b"))
    assert cli.main(["kb-sync"]) == 0
    chat.hold_new = True
    (root / "kb" / "a.md").write_text(facts.format("- y\n- z", "- b"))  # `x` leaves A, `z` embeds slowly
    assert cli.main(["kb-sync"]) == 2
    chat.release_embeds()
    (root / "kb" / "a.md").write_text(facts.format("- y\n- z", "- b\n- x"))  # `x` is now B's; no `kb-sync` yet
    assert cli.main(["kb-finish", "--once"]) == 0
    assert sorted(d["text"] for d in chat.current()) == ["- b", "- x", "- y", "- z"]


def test_a_waiting_line_is_not_promised_to_kb_finish(capsys):
    wait = kbsync.KbOutcome("a.md", "H", "pending", kbsync.WAITS + "§ B")
    assert commands_kb._report([wait], "kb-sync") == 2
    err = capsys.readouterr().err
    assert "kb-finish" not in err and commands_kb.ADVICE["waits"] in err
