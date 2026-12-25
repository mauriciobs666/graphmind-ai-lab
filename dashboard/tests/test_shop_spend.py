"""The `shop-spend` check on records written by falkor-chat's real `spend.py` (FR-19, AC-20;
plan `docs/plans/cyber-storefront.md` 3.9). Expected amounts are written out, never computed."""

from __future__ import annotations

import contextlib
import os
import shlex
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
import spendrecord
from fakes import FakeCheck
from spendrecord import REPO, USD, Shop

from dashboard.checks import shop_spend
from dashboard.checks.shop_spend import ShopSpendCheck
from dashboard.compose import compose
from dashboard.config import load
from dashboard.registry import build_checks

needs_permissions = pytest.mark.skipif(os.geteuid() == 0, reason="root ignores file modes")


@pytest.fixture
def path(tmp_path) -> Path:
    return tmp_path / "state" / "spend.sqlite3"


def run(path: Path, *, is_set: bool = True):
    return ShopSpendCheck(path, path_is_set=is_set).run()


def titles(result) -> list[str]:
    assert result.unreadable is None
    return [f.title for f in result.findings]


def area(result) -> dict:
    """What "Waiting on you" shows for this result alone."""
    check = FakeCheck("shop-spend", areas=("waiting",))
    return compose({"shop-spend": result}, {"shop-spend": check}, result.observed_at)["areas"][0]


def assert_unreadable(result) -> None:
    assert (result.unreadable, result.findings) == ("record-unreadable", ())
    shown = area(result)
    assert (shown["state"], shown["count"]) == ("unreadable", 1)
    assert shown["notices"] == [
        {"source": "shop-spend", "text": "shop-spend unreadable: record-unreadable"}
    ]


def second(what: str, path: Path) -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, spendrecord.__file__, what, str(path)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    )  # fmt: skip


@contextlib.contextmanager
def running(what: str, path: Path):
    """A second process, past its first step; killed at the end."""
    proc = second(what, path)
    try:
        assert proc.stdout.readline() == "ready\n"
        yield proc
    finally:
        proc.kill()
        proc.communicate()


def killed(what: str, path: Path) -> None:
    proc = second(what, path)
    proc.communicate(timeout=60)
    assert proc.returncode == -9


def default_in(home: Path) -> Path:
    return home / ".local/state/graphmind-ai-lab/spend.sqlite3"


def paste(command: str, home: Path) -> subprocess.CompletedProcess:
    """A command as the owner would paste it: into a shell, at the repo root, with nothing set.
    `home` is a test folder, so that the default record is never the owner's own."""
    env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": str(home)}
    return subprocess.run(
        ["bash", "-c", command], cwd=REPO, env=env, capture_output=True, text=True, timeout=60
    )


# --- what is shown ------------------------------------------------------------------------------


def test_from_4_to_11_dollars_one_warning_at_5_and_one_at_10_across_a_restart(path):
    """AC-20 on the dashboard."""
    shop = Shop(path)
    shop.paid(4 * USD)
    assert area(run(path))["state"] == "clear"  # a total without a warning is not a problem
    shop.paid(1_020_000_000)
    assert titles(run(path)) == ["Shop spending passed US$5, now US$5.02"]
    shop = Shop(path)  # a restart
    shop.paid(5_010_000_000)
    assert titles(run(path)) == [
        "Shop spending passed US$5, now US$10.03",
        "Shop spending passed US$10, now US$10.03",
    ]
    shop.paid(970_000_000)
    assert titles(run(path)) == [
        "Shop spending passed US$5, now US$11.00",
        "Shop spending passed US$10, now US$11.00",
    ]
    shop.timed_out()
    result = run(path)
    assert titles(result)[2:] == ["1 shop call of unknown cost, known total US$11.00"]
    assert (area(result)["state"], area(result)["count"]) == ("problems", 3)
    for notice_id in ("5", "10", f"unknown:{spendrecord.AT}"):
        shop.dismiss(notice_id)
    assert area(run(path))["state"] == "clear"


def test_the_details_of_a_step_and_of_the_unknown_calls(path):
    shop = Shop(path)
    shop.paid(10_039_999_999)  # one call past two steps; rounded down to whole cents
    shop.timed_out()
    shop.at += 120_000
    shop.timed_out()
    shop.paid(2 * USD)
    five, ten, unknown = run(path, is_set=False).findings
    assert (five.kind, ten.kind, unknown.kind) == (
        "spend-warning", "spend-warning", "spend-unknown",
    )  # fmt: skip
    assert {f.area for f in (five, ten, unknown)} == {"waiting"}
    assert five.detail["to dismiss"] == "falkor-chat/scripts/shop_spend.sh --dismiss 5"
    assert ten.title == "Shop spending passed US$10, now US$12.03"
    assert dict(ten.detail) == {
        "total at that step": "US$10.03",
        "passed at": "2026-12-24 14:03 UTC",
        "calls of unknown cost": "2",
        "to dismiss": "falkor-chat/scripts/shop_spend.sh --dismiss 10",
    }
    assert unknown.title == "2 shop calls of unknown cost, known total US$12.03"
    assert dict(unknown.detail) == {
        "latest at": "2026-12-24 14:05 UTC",
        "to dismiss": "falkor-chat/scripts/shop_spend.sh --dismiss unknown:1798121100000",
    }


def test_unknown_calls_alone_do_not_wait_for_a_step(path):
    Shop(path).timed_out()
    assert titles(run(path)) == ["1 shop call of unknown cost, known total US$0.00"]


def test_a_running_call_is_not_unknown_but_one_left_open_by_a_dead_server_is(path):
    Shop(path, at=spendrecord.spend.now_ms()).started()
    assert run(path).findings == ()
    Shop(path).started()  # yesterday
    assert titles(run(path)) == ["1 shop call of unknown cost, known total US$0.00"]


def test_a_row_stays_the_same_row_while_the_total_and_the_calls_change(path):
    shop = Shop(path)
    shop.paid(5 * USD)
    shop.timed_out()
    before = run(path).findings
    shop.at += 1000
    shop.paid(1 * USD)
    shop.timed_out()
    after = run(path).findings
    assert [f.id for f in after] == [f.id for f in before] and len({f.id for f in after}) == 2
    assert [f.title for f in after] == [
        "Shop spending passed US$5, now US$6.00",
        "2 shop calls of unknown cost, known total US$6.00",
    ]


def test_a_step_still_counts_the_unknown_calls_after_their_notice_was_dismissed(path):
    """As the presenter page does: they are still missing from the total."""
    shop = Shop(path)
    shop.paid(5 * USD)
    shop.timed_out()
    shop.dismiss(f"unknown:{spendrecord.AT}")
    (step,) = run(path).findings
    assert (step.kind, step.detail["calls of unknown cost"]) == ("spend-warning", "1")


def test_a_dismissed_unknown_call_stays_away_until_another_one_joins(path):
    shop = Shop(path)
    shop.timed_out()
    shop.dismiss(f"unknown:{spendrecord.AT}")
    assert run(path).findings == ()
    shop.at += 1000
    shop.timed_out()
    assert titles(run(path)) == ["1 shop call of unknown cost, known total US$0.00"]


def test_steps_are_in_order_of_amount_and_a_step_may_have_cents(path):
    Shop(path, warn_step=2_500_000_000).paid(10 * USD)
    result = run(path)
    assert titles(result) == [
        "Shop spending passed US$2.5, now US$10.00",
        "Shop spending passed US$5, now US$10.00",
        "Shop spending passed US$7.5, now US$10.00",
        "Shop spending passed US$10, now US$10.00",
    ]
    assert result.findings[0].detail["to dismiss"].endswith(" --dismiss 2.5")


@pytest.mark.parametrize(
    ("nanos", "text"),
    [
        (0, "US$0.00"),
        (1, "less than US$0.01"),
        (10_000_000, "US$0.01"),
        (9_999_999_999, "US$9.99"),
        (1_234_560_000_000, "US$1,234.56"),
    ],
)
def test_amounts_are_in_whole_cents_rounded_down(nanos, text):
    assert shop_spend._usd(nanos) == text


def _warnings_of_both_kinds(path: Path) -> None:
    shop = Shop(path)
    shop.paid(10 * USD)
    shop.timed_out()


AWKWARD = """it's  a "$HOME" `id` $(id) \\ #1; é!&*.sqlite3"""


@pytest.mark.parametrize(
    "name", [None, "spend.sqlite3", AWKWARD], ids=["default", "set", "awkward"]
)
def test_the_command_shown_clears_its_own_row_in_the_record_that_was_read(
    tmp_path, monkeypatch, name
):
    """Both records hold the same notices: a command for the wrong one would also "work"."""
    monkeypatch.setenv("HOME", str(tmp_path))
    path, other = default_in(tmp_path), tmp_path / "own  folder" / (name or "other.sqlite3")
    env = {}
    if name is not None:
        path, other = other, path
        env = {"DASHBOARD_SHOP_SPEND_DB": str(path)}
    _warnings_of_both_kinds(path)
    _warnings_of_both_kinds(other)
    check, untouched = from_env(env), other.read_bytes()
    rows = {f.id: f for f in check.run().findings}
    assert len(rows) == 3
    while rows:
        gone = rows.popitem()[1]
        proc = paste(gone.detail["to dismiss"], tmp_path)
        assert (proc.returncode, proc.stderr) == (0, ""), proc
        assert {f.id for f in check.run().findings} == set(rows)
    assert other.read_bytes() == untouched


def _long(root: Path, command_length: int) -> Path:
    """A path that makes the command for US$5 exactly this long. SQLite takes no path over 512
    bytes, so it needs apostrophes: each one becomes five characters in the command."""
    fixed = len("FALKORCHAT_SPEND_DB='' falkor-chat/scripts/shop_spend.sh --dismiss 5")
    folder = root / ("'" * 50)
    left = command_length - fixed - len(str(folder)) - 4 * 50
    if left > 202:
        folder /= "d" * 200
        left -= 201
    return folder / ("f" * (left - 1))


@pytest.mark.parametrize(
    ("make", "whole"),
    [
        (lambda root: _long(root, 600), True),
        (lambda root: _long(root, 601), False),
        (lambda root: root / "a\nb.sqlite3", False),
        (lambda root: root / "a\u202eb.sqlite3", False),
        (lambda root: root / os.fsdecode(b"a\xffb.sqlite3"), False),
    ],
    ids=["longest", "too-long", "newline", "reversed-text", "not-utf-8"],
)
def test_a_path_that_cannot_be_shown_whole_gives_words_never_a_cut_command(tmp_path, make, whole):
    path = make(tmp_path)
    Shop(path).paid(5 * USD)
    (row,) = run(path).findings
    shown = row.detail["to dismiss"]
    if whole:
        assert len(shown) == 600
        proc = paste(shown, tmp_path)
        assert (proc.returncode, proc.stderr) == (0, ""), proc
        assert run(path).findings == ()
    else:
        assert shown == (
            "(the record's path cannot be shown here) give FALKORCHAT_SPEND_DB the value of "
            "DASHBOARD_SHOP_SPEND_DB, then run falkor-chat/scripts/shop_spend.sh --dismiss 5"
        )


# --- the states of the file ---------------------------------------------------------------------


@pytest.mark.parametrize("folder", [True, False])
def test_a_missing_file_means_nothing_was_counted_only_at_the_default_path(path, folder):
    if folder:
        path.parent.mkdir()
    result = run(path, is_set=False)
    assert (result.unreadable, result.findings) == (None, ())
    assert area(result)["state"] == "clear"
    assert_unreadable(run(path, is_set=True))
    assert path.parent.exists() is folder  # nothing was created


@pytest.mark.parametrize("link", ["file", "folder"])
def test_a_broken_link_at_the_default_path_is_unreadable_and_a_whole_one_is_followed(
    tmp_path, path, link
):
    target = tmp_path / "other-disk" / "spend.sqlite3"
    if link == "file":
        path.parent.mkdir()
        path.symlink_to(target)
    else:
        path.parent.symlink_to(target.parent)
    assert_unreadable(run(path, is_set=False))
    if link == "folder":
        target.parent.mkdir()  # the disk is back, and nothing was counted yet
        assert area(run(path, is_set=False))["state"] == "clear"
    Shop(target).paid(5 * USD)
    assert titles(run(path, is_set=False)) == ["Shop spending passed US$5, now US$5.00"]


@needs_permissions
@pytest.mark.parametrize("closed", ["file", "folder"])
def test_a_forbidden_record_is_unreadable_not_missing(path, closed):
    Shop(path).paid(5 * USD)
    target = path if closed == "file" else path.parent
    target.chmod(0)
    try:
        assert_unreadable(run(path, is_set=False))
    finally:
        target.chmod(0o700)
    assert len(run(path, is_set=False).findings) == 1


def _directory(path):
    path.mkdir(parents=True)


def _not_a_database(path):
    path.parent.mkdir()
    path.write_text("not a database, but long enough to have a header\n" * 40)


def _empty(path):
    path.parent.mkdir()
    path.touch()


def _folder_is_a_file(path):
    path.parent.write_text("")


def _pipe(path):
    path.parent.mkdir()
    os.mkfifo(path)


def _version(number):
    def make(path):
        Shop(path).paid(5 * USD)
        with contextlib.closing(sqlite3.connect(path)) as conn:
            conn.execute(f"PRAGMA user_version = {number}")

    return make


def _no_views(path):
    path.parent.mkdir()
    with contextlib.closing(sqlite3.connect(path)) as conn:
        conn.execute("PRAGMA user_version = 1")


def _step(text):
    """A step that is not an amount must never become part of a command."""

    def make(path):
        Shop(path).paid(5 * USD)
        with contextlib.closing(sqlite3.connect(path, isolation_level=None)) as conn:
            conn.execute("DROP VIEW notices")
            conn.execute(f"CREATE VIEW notices AS SELECT '{text}' id, 1 total, 1 at, NULL calls")

    return make


@pytest.mark.parametrize(
    "make",
    [_directory, _not_a_database, _empty, _folder_is_a_file, _pipe, _version(0), _version(2),
     _no_views, _step("5; reboot"), _step("-5"), _step("5\n")],
    ids=["directory", "not-a-database", "empty", "folder-is-a-file", "pipe", "version-0",
         "version-2", "no-views", "step-with-command", "step-negative", "step-with-newline"],
)  # fmt: skip
def test_a_file_that_is_not_a_version_1_record_is_unreadable(path, make):
    make(path)
    got = []
    worker = threading.Thread(target=lambda: got.append(run(path, is_set=False)), daemon=True)
    worker.start()
    worker.join(30)  # opening the pipe would block for good
    assert got, "the check hangs on this file"
    assert_unreadable(got[0])


@pytest.mark.parametrize("name", ["a#b", "a?mode=rwc", "a%23b", "a b", "é&x=1", "a'b"])
def test_any_character_in_the_path_reaches_the_same_file(tmp_path, name):
    path = tmp_path / name / f"{name}.sqlite3"
    Shop(path).paid(5 * USD)
    assert titles(run(path)) == ["Shop spending passed US$5, now US$5.00"]
    assert [p.name for p in tmp_path.iterdir()] == [name]
    assert titles(run(Path("/" + str(path)))) == ["Shop spending passed US$5, now US$5.00"]


def test_a_locked_record_is_unreadable_after_one_short_wait_and_readable_again(path):
    Shop(path).paid(5 * USD)
    with running("hold", path):
        began = time.monotonic()
        result = run(path)
        took = time.monotonic() - began
    assert_unreadable(result)
    assert shop_spend.LOCK_WAIT_S == 2.0  # the plan's number
    # it does wait, and far less than the 12 s after which the scheduler gives up
    assert 1.8 <= took < 6
    assert len(run(path).findings) == 1


def test_a_short_lock_is_waited_for(path):
    Shop(path).paid(5 * USD)
    with running("hold", path) as proc:
        threading.Timer(0.3, proc.kill).start()
        assert len(run(path).findings) == 1


def test_reading_works_while_the_shop_writes(path):
    Shop(path).paid(5 * USD)
    seen = []
    with running("pay", path):
        end = time.monotonic() + 30
        while time.monotonic() < end and len(set(seen)) < 5:
            seen += titles(run(path))  # readable every time
    assert len(set(seen)) >= 5 and all(t.startswith("Shop spending passed US$5, ") for t in seen)


def test_a_payment_between_the_two_reads_does_not_appear_in_half(path, monkeypatch):
    """The total and the notices are of one moment."""
    Shop(path).paid(4 * USD)
    entry = spendrecord.spend.Entry(
        "between", "m", spendrecord.AT, spendrecord.spend.Outcome("known", USD), spendrecord.AT
    )
    impatient = spendrecord.spend.SpendRecord(path, clock=lambda: spendrecord.AT, timeout=0)
    refused = []

    class Between(sqlite3.Connection):
        def execute(self, sql, *args):
            if "FROM notices" in sql:
                try:
                    impatient.write([entry])
                except spendrecord.spend.SpendRecordError as exc:
                    refused.append(str(exc))
            return super().execute(sql, *args)

    real = sqlite3.connect

    def connect(*args, **kwargs):  # `spend.py`, which shares this function, opens no URI
        return real(*args, **kwargs, **({"factory": Between} if kwargs.get("uri") else {}))

    with monkeypatch.context() as patch:
        patch.setattr(shop_spend.sqlite3, "connect", connect)
        assert titles(run(path)) == []
    assert refused == ["OperationalError: database is locked"]  # it waits for the reader
    impatient.write([entry])
    assert titles(run(path)) == ["Shop spending passed US$5, now US$5.00"]


def test_a_writer_killed_while_saving_makes_the_record_unreadable_until_it_is_repaired(path):
    Shop(path).paid(5 * USD)
    killed("die-saving", path)
    assert_unreadable(run(path))
    command = f"FALKORCHAT_SPEND_DB={shlex.quote(str(path))} falkor-chat/scripts/shop_spend.sh"
    proc = paste(command, path.parent)
    assert proc.returncode == 0, proc
    assert titles(run(path)) == ["Shop spending passed US$5, now US$5.00"]


def test_a_writer_killed_before_its_data_reached_the_file_changes_nothing(path):
    Shop(path).paid(5 * USD)
    killed("die-before-saving", path)
    assert titles(run(path)) == ["Shop spending passed US$5, now US$5.00"]


# --- read-only ----------------------------------------------------------------------------------


def _folder(root: Path) -> dict:
    return {
        str(p.relative_to(root)): (p.stat().st_mtime_ns, p.read_bytes() if p.is_file() else None)
        for p in root.rglob("*")
    }


@pytest.mark.parametrize("state", ["healthy", "killed-writer", "no-record"])
def test_a_check_changes_no_file(tmp_path, path, state):
    if state == "no-record":
        path.parent.mkdir()
    else:
        Shop(path).paid(5 * USD)
    if state == "killed-writer":
        killed("die-saving", path)
        assert Path(f"{path}-journal").stat().st_size > 0  # what a writable reader would undo
    before = _folder(tmp_path)
    result = run(path, is_set=False)
    assert (result.unreadable is not None) is (state == "killed-writer")
    assert _folder(tmp_path) == before


def test_the_connection_itself_refuses_a_write(path, monkeypatch):
    Shop(path).paid(5 * USD)
    seen = []
    real = sqlite3.connect

    def connect(*args, **kwargs):
        conn = real(*args, **kwargs)
        for sql in ("PRAGMA query_only = 0", "UPDATE warnings SET dismissed_at = 1"):
            try:
                conn.execute(sql)
            except sqlite3.OperationalError as exc:
                seen.append(str(exc))
        return conn

    monkeypatch.setattr(shop_spend.sqlite3, "connect", connect)
    assert len(run(path).findings) == 1
    assert seen == ["attempt to write a readonly database"]


# --- through the configuration ------------------------------------------------------------------


def from_env(env):
    return next(c for c in build_checks(load(env)) if c.source == "shop-spend")


def test_the_configured_and_the_default_path_reach_the_check(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    assert from_env({}).run().unreadable is None  # nothing there yet
    default = default_in(tmp_path)
    assert_unreadable(from_env({"DASHBOARD_SHOP_SPEND_DB": str(default)}).run())
    Shop(default).paid(5 * USD)
    other = tmp_path / "other.sqlite3"
    shutil.copy(default, other)
    Shop(other).paid(1 * USD)
    assert titles(from_env({}).run()) == ["Shop spending passed US$5, now US$5.00"]
    assert titles(from_env({"DASHBOARD_SHOP_SPEND_DB": str(other)}).run()) == [
        "Shop spending passed US$5, now US$6.00"
    ]


def test_the_default_path_is_the_shops_own(monkeypatch):
    monkeypatch.delenv("FALKORCHAT_SPEND_DB", raising=False)
    assert str(load({}).shop_spend_db) == spendrecord.spend.db_path_from_env()
