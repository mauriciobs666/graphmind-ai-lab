"""Default-tier tests never touch a real model server (LM Studio listens on 127.0.0.1:1234 on a developer machine; from WSL it may be a gateway address).

Two covers, because a subprocess cannot see an in-process patch:
  * in this process, ``install()`` makes ``socket.socket.connect``/``connect_ex`` fail on ANY host at ``MODEL_PORT`` (a port-only rule: loopback spellings, 0.0.0.0,
    v4-mapped, ``localhost.``, a gateway IP; a name is never resolved here), RAISES ``RealModelServerTouched``, and RECORDS the hit in ``HITS``. The raise alone is not enough:
    the gateway engine and the broker's handlers catch ``Exception`` and turn it into an ordinary failure, so the autouse fixture in ``conftest.py`` fails the test at
    teardown when ``HITS`` is not empty (``take_hits()`` is how a test that provokes a hit on purpose claims it);
  * for a REAL process (the broker started by a test), the cover is the port choice: ``assert_manifest_off_model_port`` refuses to start one whose manifest names a local
    endpoint on ``MODEL_PORT``, and ``assert_argv_off_model_port`` checks every ``--system`` form of an argv; a test that forwards names a stand-in's port.
"""
from __future__ import annotations

import socket
from pathlib import Path
from urllib.parse import urlsplit

import yaml

MODEL_PORT = 1234
HITS: list[str] = []


class RealModelServerTouched(AssertionError):
    pass


def _is_model_server(address) -> bool:
    if not (isinstance(address, tuple) and len(address) >= 2):
        return False
    try:
        return int(address[1]) == MODEL_PORT
    except (TypeError, ValueError):
        return False


def take_hits() -> list[str]:
    """The recorded touches, cleared: a test that provokes one on purpose claims it here."""
    taken = list(HITS)
    HITS.clear()
    return taken


def _touch(kind: str, address) -> RealModelServerTouched:
    HITS.append(f"{kind} {address!r}")
    return RealModelServerTouched(f"a test connected to the real model server port {MODEL_PORT}")


def install(monkeypatch) -> None:
    real_connect, real_connect_ex = socket.socket.connect, socket.socket.connect_ex

    def connect(self, address):
        if _is_model_server(address):
            raise _touch("connect", address)
        return real_connect(self, address)

    def connect_ex(self, address):
        if _is_model_server(address):
            raise _touch("connect_ex", address)
        return real_connect_ex(self, address)
    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket.socket, "connect_ex", connect_ex)


def assert_manifest_off_model_port(manifest: Path) -> None:
    if not Path(manifest).is_file():  # a fifo would block the read; a missing or special file is a refusal case the broker itself reports
        return
    doc = yaml.safe_load(Path(manifest).read_text()) or {}
    for section, entries in (doc.get("egress") or {}).items():
        for entry in entries if isinstance(entries, list) else []:
            if isinstance(entry, dict) and urlsplit(str(entry.get("endpoint", ""))).port == MODEL_PORT:
                raise RealModelServerTouched(f"{manifest}: egress.{section} endpoint {entry['endpoint']} is the real model server port")


def assert_argv_off_model_port(argv) -> None:
    """Every spelling of the system-manifest option in a subprocess argv: ``--system PATH`` and ``--system=PATH``."""
    argv = [str(a) for a in argv]
    for i, a in enumerate(argv):
        if a == "--system" and i + 1 < len(argv):
            assert_manifest_off_model_port(Path(argv[i + 1]))
        elif a.startswith("--system="):
            assert_manifest_off_model_port(Path(a.split("=", 1)[1]))
