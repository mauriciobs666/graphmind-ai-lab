"""What the tests of the broker's simple key mode share (docs/plans/simple-hosted-key.md §3.5): the gateway's case table, a private home,
an HTTPS stand-in that answers as ``api.anthropic.com``, and the two requests as §3.5 writes them.

Importing this module blocks the account's real ``~/.config/llmgateway`` for the whole pytest process, with the gateway's own block
(``llm-gateway/tests/private_dir_block.py``, used by path). A test module that imports ``real_private_folder_untouched`` also fails when one of its
tests ran into the block. A missing table or block fails the import: nothing is skipped."""
from __future__ import annotations

import contextlib
import json
import os
import pwd
import secrets
import socket
import sqlite3
import ssl
import string
import subprocess
import sys
from pathlib import Path

import pytest

from broker_helpers import Upstream, http_reply

CPG = Path(__file__).resolve().parents[1]
GATEWAY_TESTS = CPG.parent / "llm-gateway" / "tests"
if str(GATEWAY_TESTS) not in sys.path:
    sys.path.append(str(GATEWAY_TESTS))
import private_dir_block  # noqa: E402

private_dir_block.install_in_tests()

CASES = json.loads((GATEWAY_TESTS / "simple_key_cases.json").read_text("utf-8"))
OWNER: dict[str, str] = {}  # an environment that is not an agent's
AGENT = {"CLAUDE_CODE_CHILD_SESSION": "1"}
HOST = "api.anthropic.com"
PUBLIC = "93.184.216.34"
REFUSAL = "application/vnd.llmgateway.refusal+json"


@pytest.fixture(autouse=True)
def real_private_folder_untouched():
    private_dir_block.violations.clear()  # another module's are not this test's
    yield
    found = list(private_dir_block.violations)
    private_dir_block.violations.clear()
    assert not found, found


def cases(section):
    return [pytest.param(c, id=str(c.get("name", i))) for i, c in enumerate(CASES[section])]


def random_key(length: int = 40) -> str:
    return "".join(secrets.choice(string.ascii_letters + string.digits) for _ in range(length))


@pytest.fixture
def home(tmp_path, monkeypatch):
    """The account's home, by the password database, is a private folder."""
    folder = tmp_path / "home"
    folder.mkdir(mode=0o755)                                                 # not writable by the group, whatever the umask: the owner check refuses such a home
    real = pwd.getpwuid(os.getuid())
    entry = pwd.struct_passwd((*real[:5], str(folder), real[6]))
    monkeypatch.setattr(pwd, "getpwuid", lambda uid: entry)
    return folder


def save_key(home: Path, key: str, mode: int = 0o600) -> Path:
    path = home / CASES["paths"]["key"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(key + "\n")
    path.chmod(mode)
    return path


ROOMY = 10**15  # a limit no test of something else comes near


def save_limits(home: Path, *, run: int = ROOMY, month: int = ROOMY) -> Path:
    """The limits file of a home, without which no hosted call is sent."""
    path = home / CASES["paths"]["limits"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"run_nanousd": run, "month_nanousd": month}))
    path.chmod(0o600)
    return path


def rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with contextlib.closing(sqlite3.connect(path)) as db:
        db.row_factory = sqlite3.Row
        return [dict(r) for r in db.execute(f"SELECT * FROM {CASES['table']['name']} ORDER BY rowid")]


# ------------------------------------------------------------------ the two requests, as §3.5 writes them


def question_body(question: str = "What calls the tent service?", **change) -> dict:
    """The question request. The fixed parts come from the front's files; the broker's own values are not used."""
    from fixed_reply_format import OUTPUT_CONFIG
    prompt = (CPG / "ccg" / "front" / "prompts" / "interpret.txt").read_text("utf-8")
    return {"model": "claude-haiku-5-5", "max_tokens": 384, "system": prompt, "messages": [{"role": "user", "content": question}],
            "thinking": {"type": "disabled"}, "output_config": json.loads(json.dumps(OUTPUT_CONFIG)), **change}


RESOLVED = {"status": "resolved", "direction": "impact", "items": 3, "confirmed": 2, "possible": 1, "groups": 1, "groupedMembers": 4}


def summary_body(digest: "dict | str" = RESOLVED, **change) -> dict:
    prompt = (CPG / "ccg" / "front" / "prompts" / "summary.txt").read_text("utf-8")
    text = digest if isinstance(digest, str) else json.dumps(digest, sort_keys=True)
    return {"model": "claude-haiku-5-5", "max_tokens": 200, "system": prompt, "messages": [{"role": "user", "content": text}],
            "thinking": {"type": "disabled"}, **change}


# ------------------------------------------------------------------ the stand-in


def messages_reply(text: str = "hi", *, model="claude-haiku-5-5", stop="end_turn", **change) -> bytes:
    """A Messages reply: 100 input and 10 output tokens."""
    return json.dumps({"model": model, "stop_reason": stop, "content": [{"type": "text", "text": text}],
                       "usage": {"input_tokens": 100, "output_tokens": 10}, **change}).encode()


def make_cert(folder: Path) -> tuple[str, str]:
    """A certificate for the provider's name, trusted only where a test says so."""
    cert, key = folder / "cert.pem", folder / "key.pem"
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", str(key), "-out", str(cert), "-days", "2",
                    "-subj", "/CN=stand-in", "-addext", f"subjectAltName=DNS:{HOST}"], check=True, capture_output=True)
    return str(cert), str(key)


@pytest.fixture(scope="session")
def cert(tmp_path_factory):
    return make_cert(tmp_path_factory.mktemp("tls"))


class StandIn(Upstream):
    """`Upstream` over TLS on 127.0.0.1. ``requests`` holds the raw requests, ``connections`` counts what was accepted."""

    def __init__(self, cert, reply=None):
        self.connections = 0
        self.tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        self.tls.load_cert_chain(*cert)
        super().__init__(reply or http_reply(200, messages_reply()))

    def _one(self, conn):
        self.connections += 1
        try:
            conn = self.tls.wrap_socket(conn, server_side=True)
        except OSError:
            conn.close()
            return
        super()._one(conn)

    def dial(self, address, timeout=None):
        """For ``structured.exchange(connect=...)``: the validated public address leads here."""
        assert address == (PUBLIC, 443), address
        return socket.create_connection(("127.0.0.1", self.port), timeout=timeout)

    def bodies(self) -> list[dict]:
        return [json.loads(r.partition(b"\r\n\r\n")[2]) for r in self.requests]
