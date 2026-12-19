"""``ccg ... --patch FILE|-``: the patch bytes the operator produced reach the preview unchanged (no newline translation)."""
from __future__ import annotations

import hashlib
import io
import sys
import types

import pytest

from clients.cli import main as cli
from clients.common import BadRequest

CRLF = b"diff --git a/f.txt b/f.txt\n--- a/f.txt\n+++ b/f.txt\n@@ -1 +1,2 @@\n one\r\n+two\r\n"
LF = CRLF.replace(b"\r\n", b"\n")
LONE_CR = b"diff --git a/f.txt b/f.txt\n--- a/f.txt\n+++ b/f.txt\n@@ -1 +1 @@\n-a\r+b\r"


def _stdin(monkeypatch, data: bytes):
    monkeypatch.setattr(sys, "stdin", types.SimpleNamespace(buffer=io.BytesIO(data)))


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@pytest.mark.parametrize("data", [LF, CRLF, LONE_CR], ids=["lf-control", "crlf", "lone-cr"])
def test_file_patch_text_is_byte_identical_and_hashes_like_the_file(tmp_path, data):
    f = tmp_path / "p.diff"
    f.write_bytes(data)
    text = cli._read_patch(str(f))
    assert text.encode("utf-8") == data
    assert _sha(text) == hashlib.sha256(data).hexdigest()


@pytest.mark.parametrize("data", [LF, CRLF, LONE_CR], ids=["lf-control", "crlf", "lone-cr"])
def test_stdin_patch_text_is_byte_identical(monkeypatch, data):
    _stdin(monkeypatch, data)
    assert cli._read_patch("-").encode("utf-8") == data


def test_stdin_non_utf8_is_the_same_typed_refusal(monkeypatch):
    _stdin(monkeypatch, b"\xff\xfe bad")
    with pytest.raises(BadRequest, match="cannot be read as UTF-8 text"):
        cli._read_patch("-")


def test_file_non_utf8_is_the_same_typed_refusal(tmp_path):
    f = tmp_path / "p.diff"
    f.write_bytes(b"\xff\xfe bad")
    with pytest.raises(BadRequest, match="cannot be read as UTF-8 text"):
        cli._read_patch(str(f))
