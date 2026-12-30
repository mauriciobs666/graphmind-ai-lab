"""An HTTPS stand-in for Anthropic and what a test of a simple-key call needs around it."""

import contextlib
import json
import socket
import sqlite3
import ssl

import pytest
from gwstandin import StandIn, anthropic
from holder_harness import make_cert
from simple_key_env import CASES, random_key, save_key, save_limits

from llmgateway.simplekey import MODEL


@pytest.fixture(scope="session")
def cert(tmp_path_factory):
    return make_cert(tmp_path_factory.mktemp("simple-key-tls"))


@pytest.fixture
def provider(home, cert):
    """`provider(*replies)` starts a stand-in, with a key saved and the paths of `home`."""
    started = []

    def start(*replies):
        env = Provider(home, cert, *(replies or (anthropic(),)))
        started.append(env)
        return env

    yield start
    for env in started:
        env.standin.close()


class Provider:
    def __init__(self, home, cert, *replies):
        self.home = home
        self.key = random_key()
        self.key_file = save_key(home, self.key)
        save_limits(home)
        self.standin = StandIn(*replies, tls=cert)
        self.options = {
            "key_path": str(self.key_file),  # never by default beside another address
            "endpoint": self.standin.url,
            "tls": ssl.create_default_context(cafile=cert[0]),
            "environ": {},
        }

    @property
    def sent(self):
        return self.standin.received

    @property
    def connections(self):
        return self.standin.connections

    @property
    def record(self):
        return self.home / CASES["paths"]["record"]

    def rows(self):
        if not self.record.exists():
            return []
        with contextlib.closing(sqlite3.connect(self.record)) as db:
            db.row_factory = sqlite3.Row
            table = CASES["table"]["name"]
            return [dict(r) for r in db.execute(f"SELECT * FROM {table} ORDER BY rowid")]


@pytest.fixture
def network(monkeypatch):
    """Any lookup or connection fails; returns the list of what was tried."""
    tried = []

    def refuse(*args, **kw):
        tried.append(args)
        raise OSError("no network in this test")

    for name in ("getaddrinfo", "create_connection"):
        monkeypatch.setattr(socket, name, refuse)
    monkeypatch.setattr(socket.socket, "connect", refuse)
    return tried


def answer_with(reply, before=lambda: None):
    """A stand-in's answer: `reply`, after `before()` has run."""

    def answer(handler):
        before()
        status, kind, body = reply
        handler.send_response(status)
        handler.send_header("Content-Type", kind)
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)

    return answer


def wire_body(**change):
    body = {
        "model": MODEL,
        "max_tokens": 64,
        "messages": [{"role": "user", "content": "What does the tent weigh?"}],
        "thinking": {"type": "disabled"},
        **change,
    }
    return json.dumps(body).encode()
