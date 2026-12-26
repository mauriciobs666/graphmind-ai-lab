"""The spending record (`spend.py`, `spend_schema.sql`; cyber-storefront plan §3.9, AC-20).

Every record here is a real SQLite file under `tmp_path`. Money in the assertions is written
out in billionths of a dollar and worked out by hand, never taken from the module under test.
`USD` is one dollar in the record's unit. Rows that must be old are written with an old clock,
because the views use SQLite's own.
"""

from __future__ import annotations

import contextlib
import logging
import os
import re
import signal
import socket
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.error
from decimal import Decimal
from pathlib import Path

import pytest

from falkorchat import config, spend
from falkorchat.spend import Outcome, SpendCounter, SpendRecord, SpendRecordError
from falkorchat.transport import ProviderCallError

USD = 1_000_000_000
MINUTE = 60_000
SPEND_PY = Path(spend.__file__)
SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "shop_spend.sh"
HAIKU = "anthropic/claude-haiku-5-5"


def _now() -> int:
    return int(time.time() * 1000)


def _known(cost: int) -> Outcome:
    return Outcome("known", cost, 1, 1)


UNKNOWN = Outcome("unknown")
FREE = Outcome("free")


class Clock:
    """Real time plus an offset."""

    def __init__(self, offset_ms: int = 0) -> None:
        self.offset = offset_ms

    def __call__(self) -> int:
        return _now() + self.offset


@pytest.fixture()
def db(tmp_path) -> Path:
    return tmp_path / "state" / "spend.sqlite3"


@pytest.fixture()
def counter(db) -> SpendCounter:
    return SpendCounter(SpendRecord(db))


def _shifted(db: Path, offset_ms: int) -> SpendCounter:
    clock = Clock(offset_ms)
    return SpendCounter(SpendRecord(db, clock=clock), clock=clock)


def _call(counter: SpendCounter, outcome: Outcome, model: str = HAIKU) -> None:
    counter.finish(counter.start(model), outcome)


def _rows(db: Path, sql: str) -> list[tuple]:
    conn = sqlite3.connect(db)
    try:
        return conn.execute(sql).fetchall()
    finally:
        conn.close()


def _readonly(db: Path, sql: str) -> list[tuple]:
    """Read the way the dashboard does."""
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        conn.execute("PRAGMA query_only = 1")
        return conn.execute(sql).fetchall()
    finally:
        conn.close()


def _warnings(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]


# ── isolation: no test reaches the owner's record ────────────────────────────


def test_the_suite_never_points_at_the_owners_record():
    owner = Path.home() / ".local/state/graphmind-ai-lab/spend.sqlite3"
    assert Path(config.SPEND_DB) != owner
    assert os.environ["FALKORCHAT_SPEND_DB"] == config.SPEND_DB
    assert Path.home() not in Path(config.SPEND_DB).parents


def test_the_default_path_and_step_are_the_plans(monkeypatch):
    monkeypatch.delenv("FALKORCHAT_SPEND_DB")
    monkeypatch.delenv("FALKORCHAT_SPEND_WARN_USD", raising=False)
    assert spend.db_path_from_env() == str(
        Path.home() / ".local/state/graphmind-ai-lab/spend.sqlite3"
    )
    assert spend.warn_step_from_env() == 5 * USD
    monkeypatch.setenv("FALKORCHAT_SPEND_DB", "~/x.sqlite3")
    monkeypatch.setenv("FALKORCHAT_SPEND_WARN_USD", "2.5")
    assert spend.db_path_from_env() == str(Path.home() / "x.sqlite3")
    assert spend.warn_step_from_env() == 2_500_000_000


@pytest.mark.parametrize("raw", ["0", "-5", "five", "nan", "inf", "0.001"])
def test_an_unusable_warning_step_is_refused_by_name(monkeypatch, raw):
    monkeypatch.setenv("FALKORCHAT_SPEND_WARN_USD", raw)
    with pytest.raises(ValueError, match="FALKORCHAT_SPEND_WARN_USD"):
        spend.warn_step_from_env()


# ── the file and its contract ────────────────────────────────────────────────


def test_a_new_record_is_version_1_with_a_rollback_journal(db, counter):
    counter.check()
    assert _rows(db, "PRAGMA user_version") == [(1,)]
    assert _rows(db, "PRAGMA journal_mode") == [("delete",)]
    assert _readonly(db, "SELECT total, calls, unknown_calls, highest_cost FROM spend") == [
        (0, 0, 0, None)
    ]
    assert _readonly(db, "SELECT * FROM notices") == []


def test_the_views_carry_the_columns_the_readers_use(db, counter):
    counter.check()
    names = {
        view: [row[1] for row in _rows(db, f"PRAGMA table_info({view})")]
        for view in ("spend", "unknown_calls", "notices")
    }
    assert names == {
        "spend": ["total", "calls", "unknown_calls", "highest_cost"],
        "unknown_calls": ["id", "unknown_at", "dismissed_at"],
        "notices": ["id", "total", "at", "calls"],
    }


def test_the_row_is_written_before_the_call_and_completed_after_it(db, counter):
    before = _now()
    entry = counter.start(HAIKU)
    [(component, model, status, started, overdue, finished, cost)] = _rows(
        db,
        "SELECT component, model, status, started_at, overdue_at, finished_at, cost FROM calls",
    )
    assert (component, model, status, finished, cost) == ("shop", HAIKU, "open", None, None)
    assert before <= started <= _now()
    assert started + 10 * MINUTE <= overdue <= _now() + 10 * MINUTE
    counter.finish(entry, Outcome("known", 700_000, 5000, 400))
    assert _rows(db, "SELECT status, cost, input_tokens, output_tokens FROM calls") == [
        ("known", 700_000, 5000, 400)
    ]
    assert _rows(db, "SELECT finished_at >= started_at FROM calls") == [(1,)]


def test_the_moments_in_the_record_are_the_real_ones(db):
    base = _now()
    moment = [base]
    record = SpendRecord(db, clock=lambda: moment[0])
    counter = SpendCounter(record, clock=lambda: moment[0])
    entry = counter.start(HAIKU)
    moment[0] += 5_000
    counter.finish(entry, _known(5 * USD))
    _call(counter, UNKNOWN)
    moment[0] += 5_000
    record.dismiss("5")
    record.dismiss(f"unknown:{base + 5_000}")
    assert _rows(db, "SELECT started_at, finished_at, dismissed_at FROM calls ORDER BY rowid") == [
        (base, base + 5_000, None),
        (base + 5_000, base + 5_000, base + 10_000),
    ]
    assert _rows(db, "SELECT at, dismissed_at FROM warnings") == [
        (base + 5_000, base + 10_000)
    ]


def test_a_foreign_or_newer_database_is_never_written(tmp_path):
    for name, sql in (("foreign", "CREATE TABLE t (x)"), ("newer", "PRAGMA user_version = 2")):
        path = tmp_path / f"{name}.sqlite3"
        conn = sqlite3.connect(path)
        conn.execute(sql)
        conn.commit()
        conn.close()
        before = path.read_bytes()
        counter = SpendCounter(SpendRecord(path))
        _call(counter, _known(1))
        assert path.read_bytes() == before
        assert counter.counting is False
        with pytest.raises(SpendRecordError):
            counter.record.read()


def test_a_relative_path_is_refused_rather_than_resolved_against_the_folder(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    counter = SpendCounter(SpendRecord("spend.sqlite3"))
    _call(counter, _known(1))
    assert counter.counting is False
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("folder", ["a#b", "a?b=c", "a b%20"])
def test_a_folder_name_with_address_characters_works(tmp_path, folder):
    counter = SpendCounter(SpendRecord(tmp_path / folder / "s.sqlite3"))
    _call(counter, _known(7))
    assert counter.record.read().total == 7
    assert (tmp_path / folder / "s.sqlite3").is_file()


# ── AC-20: 4 to 11, one warning per step, restart, two processes ─────────────


def test_ac20_from_4_to_11_gives_one_warning_at_5_and_one_at_10(db):
    first = SpendCounter(SpendRecord(db))
    _call(first, _known(4 * USD))
    assert first.record.read().notices == ()
    _call(first, _known(1_250_000_000))          # 5.25
    [five] = first.record.read().notices
    assert (five.id, five.total) == ("5", 5_250_000_000)

    second = SpendCounter(SpendRecord(db))       # a restart
    _call(second, _known(4 * USD))               # 9.25
    assert [n.id for n in second.record.read().notices] == ["5"]
    _call(second, _known(1_750_000_000))         # 11.00
    summary = second.record.read()
    assert summary.total == 11 * USD
    assert [(n.id, n.total) for n in summary.notices] == [
        ("5", 5_250_000_000), ("10", 11 * USD),
    ]


def test_a_step_reached_exactly_raises_its_warning_and_just_below_does_not(counter):
    _call(counter, _known(4_999_999_999))
    assert counter.record.read().notices == ()
    _call(counter, _known(1))                    # exactly 5.000000000
    assert [(n.id, n.total) for n in counter.record.read().notices] == [("5", 5 * USD)]
    _call(counter, _known(1))                    # beyond it: not a second time
    assert [n.id for n in counter.record.read().notices] == ["5"]


def test_one_call_that_passes_two_steps_raises_both(counter):
    _call(counter, _known(4 * USD))
    _call(counter, _known(7 * USD))
    assert [(n.id, n.total) for n in counter.record.read().notices] == [
        ("5", 11 * USD), ("10", 11 * USD),
    ]


def test_fifty_small_costs_reach_the_step_without_drift(counter):
    for _ in range(50):
        _call(counter, _known(100_000_000))      # 50 x US$0.10
    assert [n.id for n in counter.record.read().notices] == ["5"]


def test_another_step_size_names_its_steps_in_dollars(db):
    counter = SpendCounter(SpendRecord(db, warn_step=2_500_000_000))
    _call(counter, _known(5_100_000_000))
    assert [n.id for n in counter.record.read().notices] == ["2.5", "5"]
    assert counter.record.dismiss("2.5") == "dismissed"
    assert [n.id for n in counter.record.read().notices] == ["5"]


_WORKER = """
import importlib.util, sys
spec = importlib.util.spec_from_file_location("spend", sys.argv[1])
spend = importlib.util.module_from_spec(spec); sys.modules["spend"] = spend
spec.loader.exec_module(spend)
counter = spend.SpendCounter(spend.SpendRecord(sys.argv[2], timeout=60))
print("ready", flush=True); sys.stdin.readline()
for _ in range(int(sys.argv[3])):
    counter.finish(counter.start("p/m"), spend.Outcome("known", 100_000_000, 1, 1))
print("counting" if counter.counting else "NOT COUNTING", flush=True)
"""


def test_two_processes_lose_and_repeat_nothing(db):
    """2 x 110 calls of US$0.10 are US$22: steps 5, 10, 15 and 20, once each, every call
    counted. `spend.py` is loaded by path, as the scripts load it."""
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", _WORKER, str(SPEND_PY), str(db), "110"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
        )
        for _ in range(2)
    ]
    for proc in procs:
        assert proc.stdout.readline() == "ready\n"
    for proc in procs:                           # start together, on a file not yet created
        proc.stdin.write("\n")
        proc.stdin.flush()
    outputs = [proc.communicate(timeout=300)[0] for proc in procs]
    assert outputs == ["counting\n", "counting\n"]
    summary = SpendRecord(db).read()
    assert (summary.total, summary.calls) == (22 * USD, 220)
    assert _rows(db, "SELECT step, total FROM warnings ORDER BY step") == [
        (5 * USD, 5 * USD), (10 * USD, 10 * USD), (15 * USD, 15 * USD), (20 * USD, 20 * USD),
    ]


def test_a_write_waits_for_another_writer_before_it_reads_the_total(db):
    """`BEGIN IMMEDIATE`: a writer that read first and wrote later would fail at once."""
    counter = SpendCounter(SpendRecord(db, timeout=30))
    _call(counter, _known(4 * USD))
    entry = counter.start(HAIKU)
    other = sqlite3.connect(db, isolation_level=None)
    other.execute("BEGIN IMMEDIATE")
    other.execute(
        "INSERT INTO calls (id, component, model, status, cost, started_at, overdue_at, "
        "finished_at) VALUES ('other', 'shop', 'p/m', 'known', 900000000, 1, 2, 2)"
    )
    thread = threading.Thread(target=counter.finish, args=(entry, _known(200_000_000)))
    thread.start()
    thread.join(0.3)
    assert thread.is_alive()
    other.execute("COMMIT")
    other.close()
    thread.join(30)
    assert counter.counting is True
    # 4.0 + 0.9 (the other writer) + 0.2: the step is seen only if the total was read after it
    assert [(n.id, n.total) for n in counter.record.read().notices] == [("5", 5_100_000_000)]


def test_every_write_transaction_takes_the_lock_first(db, monkeypatch):
    """Read off what is sent to SQLite: no transaction that writes starts with a plain
    `BEGIN`."""
    counter = SpendCounter(SpendRecord(db))
    sent: list[str] = []
    real = sqlite3.connect

    def traced(*args, **kwargs):
        conn = real(*args, **kwargs)
        conn.set_trace_callback(sent.append)
        return conn

    monkeypatch.setattr(spend.sqlite3, "connect", traced)
    _call(counter, _known(6 * USD))
    counter.record.dismiss("5")
    writes, begin = 0, None
    for statement in sent:
        text = statement.strip()
        if text.upper().startswith("BEGIN"):
            begin = text.upper().rstrip(";")
        elif text.split(None, 1)[0].upper() in {"INSERT", "UPDATE"}:
            writes += 1
            assert begin == "BEGIN IMMEDIATE", (begin, text)
    assert writes >= 4                           # row, completion, warning, dismissal


# ── unknown calls ────────────────────────────────────────────────────────────


def test_an_unknown_call_is_neither_free_nor_in_the_total(counter):
    _call(counter, _known(USD))
    _call(counter, UNKNOWN)
    _call(counter, FREE)
    summary = counter.record.read()
    assert (summary.total, summary.calls, summary.unknown_calls, summary.highest_cost) == (
        USD, 3, 1, USD,
    )
    [notice] = summary.notices
    assert notice.id == f"unknown:{notice.at}"
    assert (notice.calls, notice.total) == (1, USD)


def test_a_running_call_becomes_unknown_after_ten_minutes_and_not_before(db):
    young = _shifted(db, -9 * MINUTE)
    young.start(HAIKU)
    assert _readonly(db, "SELECT COUNT(*) FROM unknown_calls") == [(0,)]
    old = _shifted(db, -10 * MINUTE - 1000)
    entry = old.start(HAIKU)
    [(call_id, unknown_at)] = _readonly(db, "SELECT id, unknown_at FROM unknown_calls")
    assert call_id == entry.id
    [(overdue,)] = _rows(db, f"SELECT overdue_at FROM calls WHERE id = '{entry.id}'")
    assert unknown_at == overdue
    # a reader that may write stores the same moment, so the notice keeps its id
    [notice] = old.record.read().notices
    assert notice.id == f"unknown:{overdue}"
    assert _rows(db, f"SELECT unknown_at FROM calls WHERE id = '{entry.id}'") == [(overdue,)]


@pytest.mark.parametrize("ahead_ms, unknown", [(9 * MINUTE, 0), (11 * MINUTE, 1)])
def test_an_open_row_far_in_the_future_counts_and_a_small_clock_step_does_not(
    db, ahead_ms, unknown
):
    _shifted(db, ahead_ms).start(HAIKU)
    assert _readonly(db, "SELECT unknown_calls FROM spend") == [(unknown,)]


def test_a_future_row_does_not_let_an_old_dismissal_cover_a_later_call(db):
    """Once a writer has seen it, the row's `unknown_at` is the moment it was seen, not its
    future date: a call that becomes unknown afterwards is always later."""
    _shifted(db, 60 * MINUTE).start(HAIKU)
    counter = SpendCounter(SpendRecord(db))
    counter.check()
    [shown] = counter.record.read().notices
    assert shown.at <= _now()
    _call(counter, UNKNOWN)
    assert counter.record.dismiss(shown.id) == "dismissed"
    [left] = counter.record.read().notices
    assert left.calls == 1


def test_a_late_answer_takes_the_call_out_of_the_unknown_ones(db):
    counter = _shifted(db, -20 * MINUTE)
    entry = counter.start(HAIKU)
    assert counter.record.read().unknown_calls == 1
    counter.finish(entry, _known(6 * USD))
    summary = counter.record.read()
    assert (summary.unknown_calls, summary.total) == (0, 6 * USD)
    assert [n.id for n in summary.notices] == ["5"]


def test_a_dismissed_call_that_finishes_late_and_unknown_stays_dismissed(db):
    counter = _shifted(db, -20 * MINUTE)
    entry = counter.start(HAIKU)
    [notice] = counter.record.read().notices
    counter.record.dismiss(notice.id)
    counter.finish(entry, UNKNOWN)
    summary = counter.record.read()
    assert summary.unknown_calls == 1            # still reported beside the total
    assert summary.notices == ()
    assert _rows(db, "SELECT unknown_at FROM calls") == [(notice.at,)]


def test_dismiss_late_answer_new_unknown_call_the_notice_returns(db):
    """The count goes 1, 0, 1: a dismissal kept as a count would hide the second call."""
    old = _shifted(db, -20 * MINUTE)
    entry = old.start(HAIKU)
    [first] = old.record.read().notices
    assert first.calls == 1
    old.record.dismiss(first.id)
    old.finish(entry, _known(1))
    assert old.record.read().unknown_calls == 0
    now = SpendCounter(SpendRecord(db))
    _call(now, UNKNOWN)
    [second] = now.record.read().notices
    assert second.calls == 1 and second.id != first.id


def test_a_call_that_becomes_unknown_after_the_notice_was_shown_is_not_dismissed(counter):
    _call(counter, UNKNOWN)
    [shown] = counter.record.read().notices
    _call(counter, UNKNOWN)
    assert counter.record.dismiss(shown.id) == "dismissed"
    [left] = counter.record.read().notices
    assert left.calls == 1
    assert left.at > shown.at


def test_a_dismissal_does_not_hide_a_call_that_was_never_shown_after_the_clock_was_set_back(
    db, caplog
):
    """A became unknown while the clock was 5 minutes ahead. B becomes overdue after the
    correction, so its moment is before A's although it is news."""
    server = SpendCounter(SpendRecord(db))
    _call(_shifted(db, 5 * MINUTE), UNKNOWN)
    server.check()
    [shown] = server.record.read().notices
    _shifted(db, -20 * MINUTE).start(HAIKU)
    assert server.record.dismiss(shown.id) == "dismissed"
    caplog.clear()
    server.check()
    [left] = server.record.read().notices
    assert (left.calls, left.at) == (1, shown.at + 1)
    assert _warnings(caplog) == [
        "1 of the shop's paid calls has an unknown cost. Known total so far: US$0.00."
    ]


def test_dismissing_a_moment_in_the_future_covers_only_the_call_it_names(db):
    """The same through a read-only page, which stores nothing: it showed one row dated an
    hour ahead, and another call became overdue before the owner's command."""
    _shifted(db, 60 * MINUTE).start(HAIKU)
    [(shown,)] = _readonly(db, "SELECT id FROM notices")
    _shifted(db, -20 * MINUTE).start(HAIKU)
    # that write has stored the first row's moment; undo it, as if no writer had run between
    conn = sqlite3.connect(db)
    conn.execute("UPDATE calls SET unknown_at = NULL")
    conn.commit()
    conn.close()
    record = SpendRecord(db)
    assert record.dismiss(shown) == "dismissed"
    [left] = record.read().notices
    assert left.calls == 1


def test_dismissing_an_overdue_notice_clears_every_call_it_showed(db):
    """S-8. A killed server left two calls open; a page that stores nothing showed both."""
    moments = iter([_now() - 30 * MINUTE, _now() - 20 * MINUTE])
    SpendRecord(db, clock=lambda: next(moments)).write(
        [spend.Entry(name, HAIKU, _now() - 30 * MINUTE) for name in ("first", "second")]
    )
    assert _rows(db, "SELECT count(*), count(unknown_at) FROM calls") == [(2, 0)]
    [(shown, calls)] = _readonly(db, "SELECT id, calls FROM notices")
    assert calls == 2
    record = SpendRecord(db)
    assert record.dismiss(shown) == "dismissed"
    assert record.read().notices == ()


def test_two_unknown_calls_in_the_same_millisecond_are_told_apart(db):
    frozen = _now()
    counter = SpendCounter(SpendRecord(db, clock=lambda: frozen), clock=lambda: frozen)
    _call(counter, UNKNOWN)
    [shown] = counter.record.read().notices
    _call(counter, UNKNOWN)
    counter.record.dismiss(shown.id)
    assert [n.calls for n in counter.record.read().notices] == [1]


# ── dismissing ───────────────────────────────────────────────────────────────


def test_a_dismissed_step_stays_dismissed_and_the_next_one_still_comes(db, counter):
    _call(counter, _known(6 * USD))
    assert counter.record.dismiss("5") == "dismissed"
    assert counter.record.dismiss("5") == "already"
    assert SpendRecord(db).read().notices == ()
    _call(counter, _known(5 * USD))
    assert [n.id for n in counter.record.read().notices] == ["10"]


@pytest.mark.parametrize(
    "bad", ["10", "5.5", "", "unknown", "unknown:", "unknown:1", "unknown:x", "-5", "5; DROP",
            "٥", "5\n", "unknown:99999999999999", "9" * 40]
)
def test_an_id_that_was_never_a_notice_is_refused(counter, bad):
    _call(counter, _known(6 * USD))
    _call(counter, UNKNOWN)
    with pytest.raises(spend.NoSuchNoticeError):
        counter.record.dismiss(bad)
    assert len(counter.record.read().notices) == 2


def test_an_unknown_notice_already_cleared_is_reported_not_refused(counter):
    _call(counter, UNKNOWN)
    [notice] = counter.record.read().notices
    assert counter.record.dismiss(notice.id) == "dismissed"
    assert counter.record.dismiss(notice.id) == "already"


# ── when the record cannot be written ────────────────────────────────────────


def _block(db: Path):
    """Another process holding the write lock: every write fails after the short timeout."""
    conn = sqlite3.connect(db, isolation_level=None)
    conn.execute("BEGIN IMMEDIATE")
    return conn


def _unblock(conn) -> None:
    conn.execute("ROLLBACK")
    conn.close()


@pytest.mark.parametrize(
    "outcome, expected",
    [(_known(3 * USD), (3 * USD, 0)), (FREE, (0, 0)), (UNKNOWN, (0, 1))],
    ids=["known", "free", "unknown"],
)
@pytest.mark.parametrize("fails", ["before", "after", "both"])
def test_a_write_failure_before_or_after_the_call_counts_it_once(
    db, caplog, outcome, expected, fails
):
    counter = SpendCounter(SpendRecord(db, timeout=0.05))
    counter.check()
    lock = _block(db) if fails != "after" else None
    entry = counter.start(HAIKU)
    if fails == "before":
        assert counter.counting is False
        _unblock(lock)
        counter.finish(entry, outcome)           # writes what was waiting as well
    else:
        lock = lock or _block(db)
        counter.finish(entry, outcome)
        assert counter.counting is False
        assert any("not being counted" in w and "1 call" in w for w in _warnings(caplog))
        _unblock(lock)
        counter.check()
    assert counter.counting is True
    counter.check()
    summary = counter.record.read()
    assert (summary.calls, summary.total, summary.unknown_calls) == (1, *expected)


def test_an_entry_that_waited_longer_than_ten_minutes_is_not_unknown_when_it_is_written(db):
    record = SpendRecord(db)
    record.write([spend.Entry("a", HAIKU, _now() - 11 * MINUTE)])
    assert record.read().unknown_calls == 0      # ten minutes from the write, not the start


def test_a_locked_record_holds_a_call_up_for_two_seconds_at_most(db):
    counter = SpendCounter(SpendRecord(db))
    counter.check()
    lock = _block(db)
    asked = []
    real = sqlite3.connect
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(spend.sqlite3, "connect", lambda *a, **k: (
            asked.append(k["timeout"]), real(*a, **k))[1])
        _call(counter, UNKNOWN)
    _unblock(lock)
    # The second attempt knows the record is unavailable, and does not wait for it again.
    assert asked == [2.0, 0.1]


# ── after an outage: the calls that waited ───────────────────────────────────


@pytest.fixture()
def sent(monkeypatch) -> list[str]:
    """Every statement sent to SQLite, in order."""
    statements: list[str] = []
    real = sqlite3.connect

    def traced(*args, **kwargs):
        conn = real(*args, **kwargs)
        conn.set_trace_callback(statements.append)
        return conn

    monkeypatch.setattr(spend.sqlite3, "connect", traced)
    return statements


def _outage(db: Path, calls: int, cost: int = USD // 100) -> SpendCounter:
    """A counter whose last `calls` finished calls wait in memory, on a record that can be
    written again."""
    counter = SpendCounter(SpendRecord(db))
    counter.check()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(SpendRecord, "write", lambda *_, **__: 1 / 0)
        for _ in range(calls):
            _call(counter, _known(cost))
    assert counter.waiting == calls
    return counter


def test_a_visitors_call_does_not_carry_what_waits(db, sent):
    """Work is counted, not timed: with 1,000 calls waiting, a call sends SQLite as much as
    with none."""
    counter = _outage(db, 0)
    del sent[:]
    _call(counter, _known(1))
    alone = len(sent)
    counter = _outage(db, 1_000)
    del sent[:]
    _call(counter, _known(1))
    assert (len(sent), counter.waiting, counter.counting) == (alone, 1_000, False)


def test_the_check_writes_what_waits_in_short_transactions(db, sent):
    """The lock is free between two parts, and one part reads the whole table as often as a
    single call does, however many calls it holds."""
    def full_reads(statements):
        return sum("MAX(unknown_at)" in s or " FROM spend" in s or "unknown_calls" in s
                   for s in statements if s.startswith("SELECT"))

    single = _outage(db, 0)
    del sent[:]
    entry = single.start(HAIKU)
    del sent[:]
    single.finish(entry, _known(1))
    for_one = full_reads(sent)
    assert for_one > 0

    counter = _outage(db, 120, cost=USD // 10)   # US$12 in all
    del sent[:]
    counter._write_waiting()
    parts = "\n".join(sent).split("BEGIN IMMEDIATE")[1:]
    assert [part.count("INSERT INTO calls") for part in parts] == [50, 50, 20]
    assert [full_reads(part.split("\n")) for part in parts] == [for_one] * 3
    assert counter.counting is True
    summary = counter.record.read()
    assert (summary.calls, summary.total) == (121, 12 * USD + 1)
    assert [(n.id, n.total) for n in summary.notices] == [
        ("5", 5 * USD + 1), ("10", 10 * USD + 1)
    ]


def test_other_writers_get_a_turn_between_two_parts(db, monkeypatch):
    counter = _outage(db, 120)
    pauses = []

    def between(seconds):
        other = SpendRecord(db, timeout=0)       # would fail at once if the lock were held
        other.write([spend.Entry(f"o{len(pauses)}", "m", 1, _known(1), 2)])
        pauses.append(seconds)

    monkeypatch.setattr(spend.time, "sleep", between)
    counter.check()
    assert pauses == [0.1, 0.1]
    assert counter.record.read().calls == 122


def test_a_failure_between_two_parts_loses_and_repeats_nothing(db, monkeypatch):
    counter = _outage(db, 120, cost=USD // 10)
    real, parts = SpendRecord.write, []

    def second_part_fails(self, entries, **kwargs):
        entries = list(entries)
        parts.append(len(entries))
        real(self, entries, **kwargs)
        if len(parts) == 2:                      # saved, but reported as failed
            raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(SpendRecord, "write", second_part_fails)
    counter.check()
    assert (parts, counter.waiting, counter.counting) == ([50, 50], 70, False)
    counter.check()
    assert (counter.waiting, counter.counting) == (0, True)
    summary = counter.record.read()
    assert (summary.calls, summary.total) == (120, 12 * USD)
    assert [n.id for n in summary.notices] == ["5", "10"]


def test_a_server_killed_between_two_parts_leaves_exactly_the_written_ones(db):
    """What was only in memory is gone, as the plan says; the log has said how many waited.
    The record holds whole parts, each call once, and its steps, and goes on from there."""
    code = f"""
import importlib.util, os, sys
found = importlib.util.spec_from_file_location("spend", {str(SPEND_PY)!r})
spend = sys.modules["spend"] = importlib.util.module_from_spec(found)
found.loader.exec_module(spend)
record = spend.SpendRecord({str(db)!r})
counter = spend.SpendCounter(record)
record.write([])
real, spend.SpendRecord.write = spend.SpendRecord.write, lambda *a, **k: 1 / 0
for _ in range(120):
    counter.finish(counter.start("m"), spend.Outcome("known", 200_000_000, 1, 1))
spend.SpendRecord.write = real
spend.time.sleep = lambda _s: os._exit(9)
counter.check()
"""
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert done.returncode == 9, done.stderr
    assert "120 calls waiting to be written" in done.stderr
    record = SpendRecord(db)
    summary = record.read()
    assert (summary.calls, summary.total) == (50, 10 * USD)
    assert [(n.id, n.total) for n in summary.notices] == [("5", 5 * USD), ("10", 10 * USD)]
    _call(SpendCounter(record), _known(5 * USD))
    assert [n.id for n in record.read().notices] == ["5", "10", "15"]


def test_a_call_that_ends_while_writing_the_waiting_ones_fails_keeps_its_cost(db, monkeypatch):
    """The check waits up to two seconds for a lock; the outcome that arrives meanwhile must
    not be replaced by the open entry the check failed to write."""
    counter = SpendCounter(SpendRecord(db))
    counter.check()
    real = SpendRecord.write
    monkeypatch.setattr(SpendRecord, "write", lambda *_, **__: 1 / 0)
    entry = counter.start(HAIKU)
    meanwhile = [lambda: counter.finish(entry, _known(3 * USD))]

    def write(self, entries, **kwargs):
        if meanwhile:
            meanwhile.pop()()
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(SpendRecord, "write", write)
    counter.check()
    monkeypatch.setattr(SpendRecord, "write", real)
    counter.check()
    assert _rows(db, "SELECT status, cost FROM calls") == [("known", 3 * USD)]


def test_a_call_that_ends_while_the_waiting_ones_are_written_keeps_its_cost(db, monkeypatch):
    counter = SpendCounter(SpendRecord(db))
    counter.check()
    real = SpendRecord.write
    monkeypatch.setattr(SpendRecord, "write", lambda *_, **__: 1 / 0)
    entry = counter.start(HAIKU)
    meanwhile = [lambda: counter.finish(entry, _known(3 * USD))]

    def write(self, entries, **kwargs):
        if not meanwhile:
            raise sqlite3.OperationalError("database is locked")
        real(self, entries, **kwargs)            # the row, still open
        meanwhile.pop()()                        # the call ends, and cannot be written

    monkeypatch.setattr(SpendRecord, "write", write)
    counter._write_waiting()
    assert counter.waiting == 1
    monkeypatch.setattr(SpendRecord, "write", real)
    counter.check()
    assert _rows(db, "SELECT status, cost FROM calls") == [("known", 3 * USD)]


def test_a_call_still_running_when_writing_works_again_gets_an_open_row(db):
    counter = SpendCounter(SpendRecord(db, timeout=0.05))
    counter.check()
    lock = _block(db)
    entry = counter.start(HAIKU)
    _unblock(lock)
    counter.check()
    assert _rows(db, "SELECT status FROM calls") == [("open",)]
    assert counter.counting is True
    counter.finish(entry, _known(5))
    assert _rows(db, "SELECT status, cost FROM calls") == [("known", 5)]


def test_an_entry_written_late_is_not_covered_by_a_notice_shown_before(db):
    """The missed call is older than the notice on the page, and still must not be hidden by
    dismissing that notice."""
    late = SpendCounter(SpendRecord(db, timeout=0.05), clock=Clock(-30 * MINUTE))
    late.check()
    lock = _block(db)
    late.finish(late.start(HAIKU), UNKNOWN)      # happened 30 minutes ago, not written
    _unblock(lock)
    other = SpendCounter(SpendRecord(db))
    _call(other, UNKNOWN)
    [shown] = other.record.read().notices
    late.check()                                 # now it is
    other.record.dismiss(shown.id)
    [left] = other.record.read().notices
    assert left.calls == 1


def test_the_message_stays_until_nothing_is_waiting(db):
    counter = SpendCounter(SpendRecord(db, timeout=0.05))
    counter.check()
    lock = _block(db)
    entries = [counter.start(HAIKU) for _ in range(2)]
    counter.finish(entries[0], _known(1))
    assert counter.waiting == 2
    _unblock(lock)
    assert counter.counting is False             # writable again is not yet counted
    counter.check()
    assert (counter.waiting, counter.counting) == (0, True)


def test_a_commit_that_reports_failure_after_it_was_saved_counts_once(db, monkeypatch):
    counter = SpendCounter(SpendRecord(db))
    entry = counter.start(HAIKU)
    real = SpendRecord.write

    def saved_then_fails(self, entries, **kwargs):
        real(self, entries, **kwargs)
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(SpendRecord, "write", saved_then_fails)
    counter.finish(entry, _known(6 * USD))
    assert counter.counting is False
    monkeypatch.setattr(SpendRecord, "write", real)
    counter.check()
    summary = counter.record.read()
    assert (summary.calls, summary.total) == (1, 6 * USD)
    assert [n.id for n in summary.notices] == ["5"]


def test_a_completed_call_is_never_changed_by_a_repeated_entry(db):
    record = spend.SpendRecord(db)
    first = spend.Entry("a", "m", 1, spend.Outcome("known", 1_000_000_000, 1, 1), 2)
    record.write([first])
    record.write([first, spend.Entry("a", "m", 1, spend.Outcome("known", 7_000_000_000, 1, 1), 3)])
    record.write([spend.Entry("a", "m", 1, spend.Outcome("unknown"), 4)])
    summary = record.read()
    assert (summary.total, summary.calls, summary.unknown_calls) == (1_000_000_000, 1, 0)
    assert summary.notices == ()


def test_no_failure_of_the_record_reaches_the_caller(tmp_path, monkeypatch):
    (tmp_path / "file").write_text("in the way")
    counter = SpendCounter(SpendRecord(tmp_path / "file" / "spend.sqlite3"))
    _call(counter, _known(1))
    counter.check()
    assert counter.waiting == 1
    monkeypatch.setattr(SpendRecord, "write", lambda *_, **__: 1 / 0)
    _call(counter, _known(1))
    assert counter.waiting == 2


def test_an_unwritable_record_is_announced_before_any_call_and_once(tmp_path, caplog):
    path = tmp_path / "s.sqlite3"
    path.write_bytes(b"this is not a database, and long enough to be read as one" * 20)
    counter = SpendCounter(SpendRecord(path))
    counter.check(start=True)
    counter.check()
    assert counter.counting is False
    assert len([w for w in _warnings(caplog) if "not being counted" in w]) == 1


def test_what_is_still_waiting_at_shutdown_is_said(db, caplog):
    counter = SpendCounter(SpendRecord(db, timeout=0.05))
    counter.check()
    lock = _block(db)
    counter.start(HAIKU)
    caplog.clear()
    counter.check(final=True)
    _unblock(lock)
    assert any("1 call was never written" in w for w in _warnings(caplog))


# ── the terminal ─────────────────────────────────────────────────────────────


def test_the_terminal_says_each_notice_once_and_again_when_another_call_joins(db, caplog):
    counter = SpendCounter(SpendRecord(db))
    counter.check(start=True)
    _call(counter, _known(10_039_999_999))
    _call(counter, UNKNOWN)
    caplog.clear()
    counter.check()
    counter.check()
    assert _warnings(caplog) == [
        "The shop's paid calls have passed US$5. Total so far: US$10.03, plus 1 call of "
        "unknown cost.",
        "The shop's paid calls have passed US$10. Total so far: US$10.03, plus 1 call of "
        "unknown cost.",
        "1 of the shop's paid calls has an unknown cost. Known total so far: US$10.03.",
    ]
    caplog.clear()
    _call(counter, UNKNOWN)
    counter.check()
    counter.check()
    assert _warnings(caplog) == [
        "2 of the shop's paid calls have an unknown cost. Known total so far: US$10.03."
    ]


def test_a_step_dismissed_before_the_next_check_is_still_said_once(db, caplog):
    """D1. The presenter page shows a notice within seconds, so it can be gone in a minute."""
    counter = SpendCounter(SpendRecord(db, warn_step=5 * USD // 2))
    counter.check(start=True)
    _call(counter, _known(8 * USD))
    counter.record.dismiss("2.5")
    counter.record.dismiss("7.5")
    counter.check()
    counter.check()
    assert _warnings(caplog) == [
        f"The shop's paid calls have passed US${step}. Total so far: US$8.00."
        for step in ("2.5", "5", "7.5")
    ]
    counter.record.dismiss("5")
    counter.check()
    assert len(_warnings(caplog)) == 3


@pytest.mark.parametrize("readable_at_start", [True, False])
def test_a_step_dismissed_before_the_server_started_is_not_said(db, caplog, readable_at_start):
    first = SpendCounter(SpendRecord(db))
    _call(first, _known(6 * USD))
    first.record.dismiss("5")
    good = db.read_bytes()
    if not readable_at_start:
        db.write_bytes(b"garbage" * 500)
    again = SpendCounter(SpendRecord(db))
    again.check(start=True)
    db.write_bytes(good)
    again.check()
    again.check()
    assert not any("passed US$" in w for w in _warnings(caplog))
    _call(again, _known(5 * USD))
    again.record.dismiss("10")
    again.check()
    assert [w for w in _warnings(caplog) if "passed US$" in w] == [
        "The shop's paid calls have passed US$10. Total so far: US$11.00."
    ]


def test_two_checks_at_the_same_moment_say_a_step_once(db, caplog, monkeypatch):
    """S-7. At shutdown the last check can start while the minute's one still runs. Each is
    held where it has decided what is new, until the other had time to get there too."""
    counter = SpendCounter(SpendRecord(db))
    _call(counter, _known(6 * USD))
    both = threading.Barrier(2)
    real = spend.Notice.__getattribute__

    def slow(self, name):
        if name == "id":
            with contextlib.suppress(threading.BrokenBarrierError):
                both.wait(0.5)
        return real(self, name)

    monkeypatch.setattr(spend.Notice, "__getattribute__", slow)
    checks = [threading.Thread(target=counter.check, kwargs=k) for k in ({}, {"final": True})]
    for check in checks:
        check.start()
    for check in checks:
        check.join(20)
    assert _warnings(caplog) == [
        "The shop's paid calls have passed US$5. Total so far: US$6.00."
    ]


def test_an_unknown_call_that_is_solved_is_not_announced_again(db, caplog):
    old = _shifted(db, -20 * MINUTE)
    old.start(HAIKU)
    time.sleep(0.01)
    newest = old.start(HAIKU)
    counter = SpendCounter(SpendRecord(db))
    counter.check()
    caplog.clear()
    old.finish(newest, _known(1))                # the notice's id moves back
    counter.check()
    assert _warnings(caplog) == []


def test_a_restart_says_the_open_notices_in_one_line_and_does_not_repeat_them(db, caplog):
    first = SpendCounter(SpendRecord(db))
    _call(first, _known(11 * USD))
    _call(first, UNKNOWN)
    first.record.dismiss("5")
    again = SpendCounter(SpendRecord(db))
    caplog.clear()
    again.check(start=True)
    again.check()
    [line] = _warnings(caplog)
    assert "Total so far: US$11.00, plus 1 call of unknown cost." in line
    assert "open notices: US$10, 1 call of unknown cost" in line


def test_a_call_left_open_by_a_killed_server_is_announced_after_the_restart(db, caplog):
    """The killed server's row is not yet 10 minutes old when the next server starts, and
    nothing is written afterwards; the repeated check finds it."""
    _shifted(db, -10 * MINUTE + 3000).start(HAIKU)
    server = SpendCounter(SpendRecord(db))
    server.check(start=True)
    assert _warnings(caplog) == []
    deadline = time.monotonic() + 30
    while not _warnings(caplog) and time.monotonic() < deadline:
        time.sleep(0.1)
        server.check()
    assert _warnings(caplog) == [
        "1 of the shop's paid calls has an unknown cost. Known total so far: US$0.00."
    ]


def test_a_notice_missed_at_start_is_said_later(db, caplog):
    _call(SpendCounter(SpendRecord(db)), _known(6 * USD))
    good = db.read_bytes()
    db.write_bytes(b"garbage" * 500)
    server = SpendCounter(SpendRecord(db))
    server.check(start=True)
    db.write_bytes(good)
    caplog.clear()
    server.check()
    assert any("passed US$5" in w for w in _warnings(caplog))


@pytest.mark.parametrize(
    "nanos, text",
    [(0, "US$0.00"), (1, "less than US$0.01"), (9_999_999, "less than US$0.01"),
     (10_000_000, "US$0.01"), (4_999_999_999, "US$4.99"), (5 * USD, "US$5.00"),
     (1_234_567_890_000, "US$1,234.56")],
)
def test_money_is_shown_in_cents_and_never_rounded_up_to_a_step(nanos, text):
    assert spend.usd(nanos) == text


# ── price and cost ───────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "tokens_in, tokens_out, nanos",
    [
        # US$0.10 and US$0.50 per million: 1,000,000 output tokens alone are US$0.50
        (5_000, 400, 700_000),                   # 0.0005 + 0.0002 = US$0.0007
        (1, 0, 100),
        (100_000, 1_000_000, 510_000_000),       # 0.01 + 0.50
        # over 100,000 prompt tokens: US$0.50 and US$2.50 per million, for the whole call
        (100_001, 1_000, 52_500_500),            # 0.0500005 + 0.0025
    ],
)
def test_haikus_price_in_both_tiers(tokens_in, tokens_out, nanos):
    assert spend.PRICES[HAIKU].cost(tokens_in, tokens_out) == nanos


def test_a_part_of_a_billionth_is_rounded_up():
    price = spend.TokenPrice(Decimal("0.0001"), Decimal("0"))
    assert price.cost(1, 0) == 1                 # 0.1 billionths


def test_the_overlay_sets_or_changes_a_price():
    price = spend.price_for("p/m", {"price": {"input": 3, "output": 15.5}})
    assert price.cost(1_000_000, 1_000_000) == 18_500_000_000
    tiered = spend.price_for(
        HAIKU, {"price": {"input": 1, "output": 2, "long": {"over": 10, "input": 3, "output": 4}}}
    )
    assert (tiered.cost(10, 1), tiered.cost(11, 1)) == (12_000, 37_000)
    assert spend.price_for(HAIKU, {}).cost(1_000_000, 0) == 500_000_000
    assert spend.price_for("other/model", {}) is None


def test_a_price_with_one_zero_is_a_price():
    """An embedder charges nothing for output."""
    assert spend.price_for("p/m", {"price": {"input": 1, "output": 0}}).cost(1_000, 0) == 1_000_000


def test_a_price_of_zero_is_refused_in_the_log_by_name(caplog):
    assert spend.price_for("zero/model", {"price": {"input": 0, "output": 0}}) is None
    [line] = _warnings(caplog)
    assert "zero/model" in line and "zero" in line and "unknown" in line


@pytest.mark.parametrize(
    "bad",
    [None, 3, "0.1", {}, {"input": 1}, {"input": 1, "ouput": 2}, {"input": "1", "output": 2},
     {"input": -1, "output": 2}, {"input": True, "output": 2}, {"input": float("nan"), "output": 1},
     {"input": float("inf"), "output": 1}, {"input": 1, "output": 1e9},
     {"input": 1, "output": 2, "long": {"over": 5, "input": 1}},
     {"input": 1, "output": 2, "long": {"over": -1, "input": 1, "output": 1}},
     {"input": 1, "output": 2, "typo": 3}, {"input": 0, "output": 0}, {"input": 0.0, "output": 0},
     {"input": 1, "output": 2, "long": {"over": 5, "input": 0, "output": 0}}],
)
def test_a_broken_price_makes_the_cost_unknown_and_never_the_constant(bad):
    assert spend.price_for(HAIKU, {"price": bad}) is None


# ── which addresses are counted ──────────────────────────────────────────────


@pytest.fixture()
def names(monkeypatch):
    """`getaddrinfo` over a table; numeric forms go to the real one, which needs no network."""
    table: dict[str, list[str]] = {}
    real = socket.getaddrinfo

    def fake(host, *args, **kwargs):
        if host in table:
            return [(None, None, None, "", (addr, 0)) for addr in table[host]]
        if re.search(r"[g-wyz]", host):          # not a number in any base
            raise socket.gaierror("not known")
        return real(host, *args, **kwargs)

    monkeypatch.setattr(spend.socket, "getaddrinfo", fake)
    return table


@pytest.mark.parametrize(
    "host",
    ["127.0.0.1", "127.1.2.3", "10.0.0.5", "172.16.0.1", "172.31.255.254", "192.168.1.9",
     "169.254.1.1", "[::1]", "[fc00::1]", "[fd12:3456::1]", "[fe80::1]", "[::ffff:192.168.1.9]",
     "127.1", "2130706433", "0x7f.0.0.1"],
)
def test_addresses_on_this_machine_or_a_private_network_are_local(names, host):
    assert spend.is_local_address(f"http://{host}:1234/v1/chat/completions") is True


@pytest.mark.parametrize(
    "url",
    ["https://api.anthropic.com/v1", "http://8.8.8.8/v1", "http://172.32.0.1/v1",
     "http://172.15.0.1/", "http://192.169.0.1/", "http://11.0.0.1/", "http://100.64.0.1/",
     "http://[2606:4700::1111]/v1", "http://[::ffff:8.8.8.8]/", "http://010.0.0.1/",
     "http://0.0.0.0:1234/v1", "http://[::]/", "http://203.0.113.4/",
     "http://127.0.0.1@api.example.com/", "http://127.0.0.1.example.com/",
     "http://localhost.example.com/", "http://unresolvable.local/", "http:///v1", "nonsense",
     "", "http://[bad/"],
)
def test_everything_else_and_every_doubt_is_counted(names, url):
    names["api.anthropic.com"] = ["160.79.104.10"]
    names["api.example.com"] = names["127.0.0.1.example.com"] = ["93.184.216.34"]
    names["localhost.example.com"] = ["93.184.216.34"]
    assert spend.is_local_address(url) is False


def test_a_name_is_judged_by_where_it_leads(names):
    names["localhost"] = ["127.0.0.1", "::1"]
    names["host.docker.internal"] = ["192.168.65.254"]
    names["my-lm-studio"] = ["fe80::1%eth0", "10.1.2.3"]
    names["mixed"] = ["10.1.2.3", "93.184.216.34"]
    names["none"] = []
    names["ollama.internal"] = ["52.1.2.3"]
    judged = {n: spend.is_local_address(f"http://{n}:1234/v1") for n in list(names)}
    assert judged == {
        "localhost": True, "host.docker.internal": True, "my-lm-studio": True,
        "mixed": False, "none": False, "ollama.internal": False,
    }


# ── the outcome of a call ────────────────────────────────────────────────────


def _provider_error(kind, *, status=None, reason=None):
    exc = ProviderCallError("x", kind=kind, status=status)
    if reason is not None:
        exc.__cause__ = urllib.error.URLError(reason)
    return exc


@pytest.mark.parametrize(
    "exc, status",
    [
        *[(_provider_error("http", status=s), "free") for s in (400, 401, 403, 404, 422, 429, 499)],
        *[(_provider_error("http", status=s), "unknown") for s in (307, 399, 408, 500, 502, 529)],
        (_provider_error("connection", reason=ConnectionRefusedError(111, "refused")), "free"),
        (_provider_error("connection", reason=socket.gaierror(-2, "not known")), "free"),
        (_provider_error("connection", reason=ConnectionResetError(104, "reset")), "unknown"),
        (_provider_error("connection", reason=BrokenPipeError(32, "pipe")), "unknown"),
        (_provider_error("connection", reason="odd"), "unknown"),
        (_provider_error("connection"), "unknown"),
        (_provider_error("timeout"), "unknown"),
        (_provider_error("timeout", reason=TimeoutError()), "unknown"),
        (_provider_error("read"), "unknown"),
        (_provider_error("network"), "unknown"),
        (_provider_error("invalid_json"), "unknown"),
        (_provider_error("body_error"), "unknown"),
        (_provider_error("body_shape"), "unknown"),
        (_provider_error("malformed_request"), "unknown"),
        (RuntimeError("anything"), "unknown"),
        (KeyboardInterrupt(), "unknown"),
    ],
)
def test_the_outcome_of_a_failed_call(exc, status):
    assert spend.failed_outcome(exc) == Outcome(status)


@pytest.mark.parametrize(
    "body, expected",
    [
        ({"usage": {"prompt_tokens": 5000, "completion_tokens": 400}},
         Outcome("known", 700_000, 5000, 400)),
        ({"usage": {"prompt_tokens": 5000, "completion_tokens": 400, "total_tokens": 5400}},
         Outcome("known", 700_000, 5000, 400)),
        # tokens a provider bills but lists only in the total
        ({"usage": {"prompt_tokens": 5000, "completion_tokens": 400, "total_tokens": 9000}},
         UNKNOWN),
        # a total that is there and cannot be used puts the parts in doubt
        ({"usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": "9"}}, UNKNOWN),
        ({"usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 10**9}}, UNKNOWN),
        ({"usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": None}}, UNKNOWN),
        ({}, UNKNOWN),
        ({"usage": None}, UNKNOWN),
        ({"usage": []}, UNKNOWN),
        ({"usage": {"prompt_tokens": 5000}}, UNKNOWN),
        ({"usage": {"prompt_tokens": 0, "completion_tokens": 0}}, UNKNOWN),
        ({"usage": {"prompt_tokens": -1, "completion_tokens": 4}}, UNKNOWN),
        ({"usage": {"prompt_tokens": 1.5, "completion_tokens": 4}}, UNKNOWN),
        ({"usage": {"prompt_tokens": "5", "completion_tokens": 4}}, UNKNOWN),
        ({"usage": {"prompt_tokens": True, "completion_tokens": 4}}, UNKNOWN),
        ({"usage": {"prompt_tokens": 10**30, "completion_tokens": 4}}, UNKNOWN),
    ],
)
def test_the_outcome_of_an_answer(body, expected):
    assert spend.answered_outcome(body, spend.PRICES[HAIKU]) == expected


def test_an_answer_of_a_model_without_a_price_keeps_its_tokens_and_is_unknown():
    body = {"usage": {"prompt_tokens": 7, "completion_tokens": 9}}
    assert spend.answered_outcome(body, None) == Outcome("unknown", None, 7, 9)


# ── a writer killed while saving, and shop_spend.sh ──────────────────────────

_KILLED = """
import os, signal, sqlite3, sys
conn = sqlite3.connect(sys.argv[1], isolation_level=None)
conn.execute("PRAGMA cache_size = 1")
conn.execute("BEGIN IMMEDIATE")
for i in range(3000):
    conn.execute("INSERT INTO calls (id, component, model, status, started_at, overdue_at) "
                 "VALUES (?, 'shop', 'p/m', 'open', 1, 2)", ("x" * 200 + str(i),))
conn.execute("UPDATE calls SET model = 'changed'")
os.kill(os.getpid(), signal.SIGKILL)
"""


def _kill_a_writer(db: Path) -> None:
    """Leaves the file half changed; the read-only read below proves it."""
    proc = subprocess.run([sys.executable, "-c", _KILLED, str(db)], timeout=120)
    assert proc.returncode == -signal.SIGKILL
    with pytest.raises(sqlite3.OperationalError):
        _readonly(db, "SELECT total FROM spend")


def _script(db: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [str(SCRIPT), *args], capture_output=True, text=True, timeout=120, cwd="/",
        env={**os.environ, "FALKORCHAT_SPEND_DB": str(db)},
    )


def test_the_script_makes_a_record_left_by_a_killed_writer_readable_again(db, counter):
    _call(counter, _known(6 * USD))
    _kill_a_writer(db)
    done = _script(db)
    assert done.returncode == 0, done.stderr
    assert "US$6.00" in done.stdout
    assert _readonly(db, "SELECT total, calls FROM spend") == [(6 * USD, 1)]


def test_the_servers_check_repairs_it_too(db, counter):
    _call(counter, _known(6 * USD))
    _kill_a_writer(db)
    counter.check()
    assert _readonly(db, "SELECT total, calls FROM spend") == [(6 * USD, 1)]


def test_the_script_shows_the_total_and_the_command_for_each_notice(db, counter):
    _call(counter, _known(10_030_000_000))
    _call(counter, UNKNOWN)
    [_, _, unknown] = counter.record.read().notices
    done = _script(db)
    assert done.returncode == 0, done.stderr
    assert "Total so far: US$10.03, plus 1 call of unknown cost." in done.stdout
    for notice_id in ("5", "10", unknown.id):
        assert f"falkor-chat/scripts/shop_spend.sh --dismiss {notice_id}\n" in done.stdout


def test_the_script_dismisses_and_refuses(db, counter):
    _call(counter, _known(6 * USD))
    assert _script(db, "--dismiss", "5").returncode == 0
    assert counter.record.read().notices == ()
    again = _script(db, "--dismiss", "5")
    assert again.returncode == 0 and "already" in again.stdout
    never = _script(db, "--dismiss", "10")
    assert never.returncode != 0 and "10" in never.stderr
    assert _script(db, "--dismiss").returncode != 0
    assert _script(db, "--nonsense").returncode != 0


def test_the_script_does_not_make_a_record_and_says_when_it_cannot_read_one(tmp_path):
    missing = tmp_path / "none" / "s.sqlite3"
    done = _script(missing)
    assert done.returncode == 0 and "no record" in done.stdout.lower()
    assert _script(missing, "--dismiss", "5").returncode != 0
    assert not missing.parent.exists()
    broken = tmp_path / "broken.sqlite3"
    broken.write_bytes(b"not a database at all" * 100)
    done = _script(broken)
    assert done.returncode != 0 and done.stderr and "Traceback" not in done.stderr
    assert "US$" not in done.stdout


# ── nothing private is kept ──────────────────────────────────────────────────


def test_the_wrapper_records_neither_text_nor_address_nor_key(db, counter, caplog, names):
    caplog.set_level(logging.DEBUG)
    names["paid.example.com"] = ["93.184.216.34"]
    secret, words = "sk-very-secret", "my name is Zoraide"

    def transport(url, payload):
        raise ProviderCallError(f"{url}: {secret} {words}", kind="http", status=500, detail=words)

    counted = spend.counting_transport(
        transport, local=transport, counter=counter, model=HAIKU, price=None
    )
    with pytest.raises(ProviderCallError):
        counted(f"https://u:{secret}@paid.example.com/v1", {"messages": [{"content": words}]})
    counter.check()
    raw = db.read_bytes() + "\n".join(r.getMessage() for r in caplog.records).encode()
    for private in (secret, words, "paid.example.com"):
        assert private.encode() not in raw
    assert _rows(db, "SELECT status, model FROM calls") == [("unknown", HAIKU)]
