"""Default-tier tests never touch a real model server (LM Studio listens on 127.0.0.1:1234 on a developer machine).

Two covers, because a subprocess cannot see an in-process patch:
  * in this process, ``install()`` makes ``socket.socket.connect``/``connect_ex`` fail on a loopback address at ``MODEL_PORT``;
  * for a REAL process (the broker started by a test), the cover is the port choice: ``assert_manifest_off_model_port``
    refuses to start one whose manifest names a local endpoint on ``MODEL_PORT``; a test that forwards names a stand-in's port.
"""
from __future__ import annotations

import socket
from pathlib import Path
from urllib.parse import urlsplit

import yaml

MODEL_PORT = 1234
_LOOPBACK = {"127.0.0.1", "localhost", "::1"}


class RealModelServerTouched(AssertionError):
    pass


def _is_model_server(address) -> bool:
    return (isinstance(address, tuple) and len(address) >= 2 and address[0] in _LOOPBACK and address[1] == MODEL_PORT)


def install(monkeypatch) -> None:
    real_connect, real_connect_ex = socket.socket.connect, socket.socket.connect_ex

    def connect(self, address):
        if _is_model_server(address):
            raise RealModelServerTouched(f"a test connected to the real model server port {MODEL_PORT}")
        return real_connect(self, address)

    def connect_ex(self, address):
        if _is_model_server(address):
            raise RealModelServerTouched(f"a test connected to the real model server port {MODEL_PORT}")
        return real_connect_ex(self, address)
    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket.socket, "connect_ex", connect_ex)


def assert_manifest_off_model_port(manifest: Path) -> None:
    if not Path(manifest).is_file():  # a fifo would block the read; a missing or special file is a refusal case the broker itself reports
        return
    doc = yaml.safe_load(Path(manifest).read_text()) or {}
    for entry in (doc.get("egress") or {}).get("local", []):
        if urlsplit(entry["endpoint"]).port == MODEL_PORT:
            raise RealModelServerTouched(f"{manifest}: local endpoint {entry['endpoint']} is the real model server port")
