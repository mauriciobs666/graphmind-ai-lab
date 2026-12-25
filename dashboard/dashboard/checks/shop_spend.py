"""The `shop-spend` check: the shop's undismissed spending warnings, in "Waiting on you" (FR-19).

Reads the shop's spending record, a small SQLite file another component writes. Its contract
is `falkor-chat/server/falkorchat/spend_schema.sql`: `PRAGMA user_version` first, then the
views `spend` and `notices`, never the tables; money in billionths of a US dollar, times in
UTC milliseconds. That file holds the only definition of a total, an unknown call and an open
notice, so nothing is recomputed here.

Read-only: the connection is `mode=ro`, which also means a record whose writer was killed
while saving stays unreadable until the shop or `shop_spend.sh` reads it (they may repair it).

A record that cannot be read is a counted notice, never an empty area. Only a file the system
reports as "not found" at the default path, with no broken link on the way, means that nothing
was ever counted.
"""

from __future__ import annotations

import logging
import os
import re
import shlex
import sqlite3
import stat
import time
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from urllib.parse import quote

from dashboard.model import DETAIL_CLIP, AreaId, CheckResult, Finding

log = logging.getLogger("dashboard.shop_spend")

SOURCE = "shop-spend"
RECORD_VERSION = 1
LOCK_WAIT_S = 2.0  # one wait at most: the first read takes the lock both views then share
DISMISS = "falkor-chat/scripts/shop_spend.sh --dismiss "  # run from the repo root
SHOP_PATH_VAR = "FALKORCHAT_SPEND_DB"  # where that script finds the record
_STEP = re.compile(r"[0-9]{1,9}(\.[0-9]{1,9})?", re.ASCII)  # a step in US dollars: 10, 2.5


class RecordError(Exception):
    """The record exists, or should, and cannot be used."""


def _whole(value: object) -> int:
    if not isinstance(value, int) or value < 0:
        raise RecordError(f"not a whole number: {value!r}")
    return value


def _usd(nanos: int) -> str:
    """In whole cents, rounded down: a total below a step never looks as if it reached it."""
    cents = nanos // 10_000_000
    if cents == 0 and nanos > 0:
        return "less than US$0.01"
    return f"US${cents // 100:,}.{cents % 100:02d}"


def _when(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, UTC).strftime("%Y-%m-%d %H:%M UTC")


def _has_broken_link(path: Path) -> bool:
    """The file, or a folder on its way, is a link whose target is gone (a disk not mounted)."""
    return any(p.is_symlink() and not p.exists() for p in (path, *path.parents))


class ShopSpendCheck:
    source = SOURCE
    areas: tuple[AreaId, ...] = ("waiting",)
    depends_on: tuple[str, ...] = ()

    def __init__(self, path: Path, *, path_is_set: bool, timeout_s: float = 12.0) -> None:
        self.path = path
        self.path_is_set = path_is_set  # by the owner: then a missing file is a wrong path
        self.timeout_s = timeout_s

    def _exists(self) -> bool:
        try:
            mode = os.stat(self.path).st_mode
        except FileNotFoundError:
            if self.path_is_set or _has_broken_link(self.path):
                raise
            return False
        if not stat.S_ISREG(mode):  # opening a pipe would block for good
            raise RecordError("not a regular file")
        return True

    def _read(self) -> tuple[int, int, list[tuple]]:
        """(total, calls of unknown cost, open notices), all at one moment."""
        uri = "file://" + quote(os.fsencode(self.path)) + "?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=LOCK_WAIT_S, isolation_level=None)
        try:
            conn.execute("PRAGMA query_only = 1")
            conn.execute("BEGIN")
            (version,) = conn.execute("PRAGMA user_version").fetchone()
            if version != RECORD_VERSION:
                raise RecordError(f"record version {version}, expected {RECORD_VERSION}")
            total, unknown = conn.execute("SELECT total, unknown_calls FROM spend").fetchone()
            notices = conn.execute("SELECT id, total, at, calls FROM notices").fetchall()
        finally:
            conn.close()
        return _whole(total), _whole(unknown), notices

    def _dismiss(self, notice_id: str) -> str:
        """The command that clears this row: at a path set by the owner it names the record,
        else it would clear the same step of the default one. A path that cannot be shown
        whole gives words, never a cut command."""
        command = DISMISS + notice_id
        if not self.path_is_set:
            return command
        named = f"{SHOP_PATH_VAR}={shlex.quote(str(self.path))} {command}"
        if named.isprintable() and len(named) <= DETAIL_CLIP:
            return named
        return (
            f"(the record's path cannot be shown here) give {SHOP_PATH_VAR} the value of "
            f"DASHBOARD_SHOP_SPEND_DB, then run {command}"
        )

    def _collect(self) -> list[Finding]:
        if not self._exists():
            return []
        total, unknown, notices = self._read()
        steps = [n for n in notices if n[3] is None]
        for step, *_ in steps:
            if not isinstance(step, str) or not _STEP.fullmatch(step):
                raise RecordError(f"not a spending step: {step!r}")  # it goes into a command
        steps.sort(key=lambda n: Decimal(n[0]))
        return [
            *(_step_finding(step, _whole(then), _whole(at), total, unknown, self._dismiss(step))
              for step, then, at, _ in steps),
            *(_unknown_finding(_whole(calls), _whole(at), total, self._dismiss(f"unknown:{at}"))
              for _, _, at, calls in notices if calls is not None),
        ]  # fmt: skip

    def run(self) -> CheckResult:
        try:
            findings = self._collect()
        except Exception as exc:  # noqa: BLE001 - every failure degrades visibly, none escapes
            log.warning("shop-spend record unreadable: %s: %s", type(exc).__name__, exc)
            return CheckResult(SOURCE, time.monotonic(), (), unreadable="record-unreadable")
        return CheckResult(SOURCE, time.monotonic(), tuple(findings), None)


def _step_finding(step: str, then: int, at: int, total: int, unknown: int, dismiss: str) -> Finding:
    return Finding.create(
        area="waiting",
        kind="spend-warning",
        key=step,
        title=f"Shop spending passed US${step}, now {_usd(total)}",
        source=SOURCE,
        detail={
            "total at that step": _usd(then),
            "passed at": _when(at),
            "calls of unknown cost": str(unknown),
            "to dismiss": dismiss,
        },
    )


def _unknown_finding(calls: int, at: int, total: int, dismiss: str) -> Finding:
    noun = "call" if calls == 1 else "calls"
    return Finding.create(
        area="waiting",
        kind="spend-unknown",
        key="unknown",
        title=f"{calls} shop {noun} of unknown cost, known total {_usd(total)}",
        source=SOURCE,
        detail={"latest at": _when(at), "to dismiss": dismiss},
    )
