"""Spending records for the `shop-spend` tests, written by falkor-chat's real `spend.py`.

That file is loaded by path, in tests only: the dashboard itself never imports falkor-chat. Run
as a program (`python spendrecord.py <what> <path>`) it is the second process of a test.
"""

from __future__ import annotations

import importlib.util
import itertools
import os
import signal
import sqlite3
import sys
import time
from dataclasses import replace
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SPEND_PY = REPO / "falkor-chat" / "server" / "falkorchat" / "spend.py"
USD = 1_000_000_000  # the contract's unit: billionths of a dollar
AT = 1_798_120_980_000  # 2026-12-24 14:03:00 UTC, in milliseconds


def _load_spend():
    spec = importlib.util.spec_from_file_location("falkorchat_spend_under_test", SPEND_PY)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # its dataclasses look themselves up here
    keep, sys.dont_write_bytecode = sys.dont_write_bytecode, True  # leave no file over there
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = keep
    return module


spend = _load_spend()


class Shop:
    """One shop process as the record sees it, at a fixed time: a new object is a restart."""

    _ids = itertools.count(1)

    def __init__(self, path: Path, *, at: int = AT, warn_step: int = 5 * USD) -> None:
        self.at = at
        self.record = spend.SpendRecord(path, clock=lambda: self.at, warn_step=warn_step)

    def started(self):
        """A call written before it is sent, still running."""
        name = f"call-{os.getpid()}-{next(self._ids)}"
        entry = spend.Entry(name, "anthropic/claude-haiku-5-5", self.at)
        self.record.write([entry])
        return entry

    def _call(self, outcome) -> None:
        # In one write: with a fixed time in the past, a row left open would be overdue at once.
        name = f"call-{os.getpid()}-{next(self._ids)}"
        model = "anthropic/claude-haiku-5-5"
        self.record.write([spend.Entry(name, model, self.at, outcome, self.at)])

    def paid(self, nanos: int) -> None:
        self._call(spend.Outcome("known", nanos, 1000, 100))

    def timed_out(self) -> None:
        self._call(spend.Outcome("unknown"))

    def dismiss(self, notice_id: str) -> None:
        assert self.record.dismiss(notice_id) == "dismissed"


# --- the second process -------------------------------------------------------------------------


def _ready() -> None:
    print("ready", flush=True)


def _hold(path: str) -> None:
    """Hold the lock of a writer that is saving, until stdin closes."""
    conn = sqlite3.connect(path, isolation_level=None)
    conn.execute("BEGIN EXCLUSIVE")
    _ready()
    sys.stdin.read()


def _die(path: str, *, saving: bool) -> None:
    """Be killed inside a write: before its data reaches the file, or (`saving`) while it does."""
    conn = sqlite3.connect(path, isolation_level=None)
    if saving:
        conn.execute("PRAGMA cache_size = 1")  # pages go to the file before the commit
    conn.execute("BEGIN IMMEDIATE")
    conn.execute("UPDATE calls SET cost = cost + 1 WHERE status = 'known'")
    if saving:
        conn.executemany(
            "INSERT INTO calls (id, component, model, status, started_at, overdue_at)"
            " VALUES (?, 'shop', 'm', 'open', 0, 0)",
            ((f"lost-{i}" + "x" * 200,) for i in range(500)),
        )
    os.kill(os.getpid(), signal.SIGKILL)


def _pay(path: str) -> None:
    """Pay US$0.01 again and again, as the server does (one write before, one after), with a
    pause: without one, a reader on a loaded machine can find the file locked for its whole wait."""
    shop = Shop(Path(path), at=spend.now_ms())
    _ready()
    while True:
        entry = shop.started()
        outcome = spend.Outcome("known", 10_000_000, 1000, 100)
        shop.record.write([replace(entry, outcome=outcome, finished_at=shop.at)])
        time.sleep(0.05)


if __name__ == "__main__":
    what, target = sys.argv[1:]
    {
        "hold": _hold,
        "die-before-saving": lambda p: _die(p, saving=False),
        "die-saving": lambda p: _die(p, saving=True),
        "pay": _pay,
    }[what](target)
