"""``ccg.broker.simplekey``: the key, price and record rules it repeats from the gateway, over the shared table
``llm-gateway/tests/simple_key_cases.json`` (docs/plans/simple-hosted-key.md §3.3, §3.5). Every section of the table is run here; the ``rows`` and the
``test_key`` cases against the whole exchanger are in ``test_broker_simplekey.py``."""
from __future__ import annotations

import contextlib
import os
import pwd
import sqlite3
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from ccg.broker import simplekey
from ccg.broker.simplekey import NotRecorded, Refused, SpendLog, read_figures
from simple_key_helpers import (  # noqa: F401
    AGENT, CASES, GATEWAY_TESTS, OWNER, ROOMY, cases, home, messages_reply, random_key, real_private_folder_untouched, rows, save_key, save_limits)

TABLE = CASES["table"]
BODY = {"max_tokens": 384, "thinking": {"type": "disabled"}}
SENT = 1000  # the length of the request body, in bytes
MESSAGES = CASES["limits_messages"]


def test_every_section_of_the_table_is_known_here():
    """A section added to the table fails this test until the broker's tests run it."""
    assert set(CASES) == {
        "about", "paths", "model", "endpoint", "price_version", "test_key", "places", "key_files", "prices", "usage", "reported_models",
        "stop_reasons", "names", "settings", "rows", "record_files", "completions", "first_write", "table",
        "limits_files", "limits_messages", "amounts", "bound", "counting", "limit_checks", "who", "month", "upgrade"}


def test_the_fixed_values():
    assert simplekey.MODEL == CASES["model"] == "claude-haiku-5-5"
    assert simplekey.ENDPOINT == CASES["endpoint"] == "https://api.anthropic.com:443"
    assert simplekey.PRICE_VERSION == CASES["price_version"]
    assert simplekey.TEST_KEY_PREFIX == CASES["test_key"]["prefix"]
    assert simplekey.COMPONENT == CASES["rows"]["asked"]["component"] == "ccg"
    assert simplekey.BUSY_WAIT_S == TABLE["busy_wait_s"]


# ------------------------------------------------------------------ the key file


def build(root: Path, place: dict) -> None:
    for name in place.get("folders", ()):
        (root / name).mkdir(parents=True)
    for name, text in place.get("files", {}).items():
        (root / name).write_text(text)
    for name, target in place.get("links", {}).items():
        (root / name).symlink_to(root / target)


def chain(error) -> str:
    seen, texts = set(), []
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        texts += [str(error), repr(error), repr(vars(error))]
        error = error.__cause__ or error.__context__
    return "\n".join(texts)


def frames(error):
    tb = error.__traceback__
    while tb:
        if tb.tb_frame.f_code.co_filename == simplekey.__file__:
            yield tb.tb_frame
        tb = tb.tb_next


@pytest.mark.parametrize("case", cases("key_files"))
def test_key_file(case, tmp_path, monkeypatch):
    key = random_key(case.get("key_length", 40))
    content = case.get("content", "").replace("{key}", key).replace("{pad}", " " * case.get("pad_length", 0))
    place, kind = CASES["places"][case.get("place", "plain")], case.get("kind", "file")
    build(tmp_path, place)
    path = tmp_path / place["key"]
    if kind in ("file", "symlink"):
        target = tmp_path / "target" if kind == "symlink" else path
        target.write_bytes(content.encode("latin-1"))
        target.chmod(int(case.get("mode", "0600"), 8))
        if kind == "symlink":
            path.symlink_to(target)
    elif kind == "dangling":
        path.symlink_to(tmp_path / "nothing")
    elif kind == "folder":
        path.mkdir(mode=0o700)
    elif kind == "fifo":
        os.mkfifo(path, 0o600)
    else:
        assert kind == "none"
    if "owner" in case:
        uid, real = {"other": os.getuid() + 1, "root": 0}[case["owner"]], os.fstat
        monkeypatch.setattr(os, "fstat", lambda fd: os.stat_result((*real(fd)[:4], uid, *real(fd)[5:])))
    if case["outcome"] == "ok":
        assert str(simplekey.read_key(path, environ=OWNER)) == content.strip(" \t\r\n\v\f")
        return
    with pytest.raises(Refused) as error:
        simplekey.read_key(path, environ=OWNER)
    assert error.value.reason == {"missing": "no-key", "unsafe": "unsafe-key"}[case["outcome"]]
    assert key not in chain(error.value) and error.value.detail
    if len(key) >= 12:
        assert all(key[:12] not in repr(f.f_locals) for f in frames(error.value))


def test_the_key_and_the_record_are_where_the_table_says(home, monkeypatch):  # noqa: F811
    for name in ("HOME", "XDG_CONFIG_HOME", "XDG_STATE_HOME"):
        monkeypatch.setenv(name, str(home / "decoy"))
    assert simplekey.key_path() == home / CASES["paths"]["key"]
    assert simplekey.record_path() == home / CASES["paths"]["record"]
    key = random_key()
    save_key(home, key)
    assert simplekey.read_key(environ=OWNER) == key
    save_limits(home)
    SpendLog().begin(None, BODY, body_bytes=SENT)
    assert len(rows(home / CASES["paths"]["record"])) == 1


def test_the_key_is_text_that_does_not_show_itself(home):  # noqa: F811
    key = random_key()
    save_key(home, key)
    got = simplekey.read_key(environ=OWNER)
    assert got == key and got.encode() == key.encode()
    for shown in (repr(got), repr(got[:30]), repr({"x-api-key": got}), f"{got!r}"):
        assert key[:12] not in shown


def test_an_agents_script_cannot_read_the_key_through_the_module(home, monkeypatch):  # noqa: F811
    path = save_key(home, random_key())
    for call in (lambda: simplekey.read_key(path, environ=AGENT), simplekey.read_key):
        monkeypatch.setenv("CLAUDE_CODE_CHILD_SESSION", "1")
        with pytest.raises(Refused, match="agent") as error:
            call()
        assert error.value.reason == "unsafe-key"
    monkeypatch.delenv("CLAUDE_CODE_CHILD_SESSION")
    assert simplekey.read_key()


@pytest.mark.parametrize("case", CASES["test_key"]["cases"])
def test_the_test_key_is_refused_for_the_real_address_only(case):
    if case["allowed"]:
        simplekey.refuse_test_key(case["key"], case["endpoint"])
        return
    with pytest.raises(Refused, match="only the test key is saved") as error:
        simplekey.refuse_test_key(case["key"], case["endpoint"])
    assert error.value.reason == "test-key"


@pytest.mark.parametrize("endpoint", ["https://API.anthropic.com:443", "https://api.anthropic.com", "https://api.anthropic.com:8443"])
def test_another_spelling_of_the_real_address_does_not_let_the_test_key_through(endpoint):
    with pytest.raises(Refused):
        simplekey.refuse_test_key(CASES["test_key"]["prefix"] + "x", endpoint)


# ------------------------------------------------------------------ prices and what a reply says


@pytest.mark.parametrize("case", cases("prices"))
def test_cost(case):
    got = simplekey.cost_nanousd(case["input_tokens"], case["output_tokens"])
    assert got == case["cost_nanousd"] and type(got) is type(case["cost_nanousd"])


def reply(**change) -> dict:
    return {"model": CASES["model"], "stop_reason": "end_turn", "usage": {"input_tokens": 100, "output_tokens": 10}, **change}


@pytest.mark.parametrize("case", cases("usage"))
def test_usage(case):
    data = reply()
    del data["usage"]
    if "reply" in case:
        data["usage"] = case["reply"]
    got = read_figures(data)
    names = ("input_tokens", "output_tokens", "cost_nanousd")
    assert [got[n] for n in names] == [case[n] for n in names]


@pytest.mark.parametrize("case", cases("reported_models"))
def test_a_reported_model_is_priced_only_when_it_is_the_one_asked(case):
    got = read_figures(reply(model=case["reported"]))
    assert got["model"] == case["recorded"] and got["cost_nanousd"] == (15000 if case["same_model"] else None)
    assert (got["input_tokens"], got["output_tokens"]) == (100, 10)


@pytest.mark.parametrize("case", cases("stop_reasons"))
def test_stop_reason(case):
    assert read_figures(reply(stop_reason=case["reported"]))["stop_reason"] == case["recorded"]


# ------------------------------------------------------------------ the record


@pytest.fixture
def path(tmp_path, limits):
    return tmp_path / "a" / "r"


@pytest.fixture
def limits(tmp_path_factory, monkeypatch):
    """A home outside `tmp_path`, and ``limits(month=..)`` to set what it allows."""
    folder = tmp_path_factory.mktemp("account")
    real = pwd.getpwuid(os.getuid())
    entry = pwd.struct_passwd((*real[:5], str(folder), real[6]))
    monkeypatch.setattr(pwd, "getpwuid", lambda uid: entry)

    def set_to(**amounts):
        save_limits(folder, **amounts)

    set_to()
    return set_to


def state_of(root: Path) -> dict:
    found = {str(p.relative_to(root)): p.lstat() for p in root.rglob("*")}
    return {name: (s.st_mode, s.st_size, s.st_mtime_ns) for name, s in found.items()}


def contents(root: Path) -> dict:
    """`state_of` without the times of folders: SQLite's journal comes and goes in an empty one."""
    return {name: s[:2] if stat.S_ISDIR(s[0]) else s for name, s in state_of(root).items()}


def test_the_table_is_the_shared_one(path):
    SpendLog(path).begin(None, BODY, body_bytes=SENT)
    with contextlib.closing(sqlite3.connect(path)) as db:
        found = [dict(zip(("name", "type", "notnull", "pk"), (c[1], c[2], c[3], c[5]))) for c in db.execute(f"PRAGMA table_info({TABLE['name']})")]
        assert found == TABLE["columns"]
        assert db.execute("PRAGMA user_version").fetchone() == (TABLE["user_version"],)
        assert db.execute("PRAGMA journal_mode").fetchone() == (TABLE["journal_mode"],)


def test_the_file_is_private_before_anything_is_written(path, monkeypatch):
    seen, real = [], sqlite3.connect

    def connect(*args, **kw):
        seen.append(stat.S_IMODE(path.stat().st_mode))
        return real(*args, **kw)

    monkeypatch.setattr(sqlite3, "connect", connect)
    before = os.umask(0)
    try:
        SpendLog(path).begin(None, BODY, body_bytes=SENT)
    finally:
        os.umask(before)
    assert seen == [int(TABLE["file_mode"], 8)] == [stat.S_IMODE(path.stat().st_mode)]
    assert stat.S_IMODE(path.parent.stat().st_mode) == int(CASES["paths"]["folder_mode"], 8)


@pytest.mark.parametrize("case", cases("names"))
def test_a_run_id_is_a_plain_identifier(path, case):
    if case["allowed"]:
        SpendLog(path).begin(case["name"], BODY, body_bytes=SENT)
        assert [(r["component"], r["run_id"]) for r in rows(path)] == [("ccg", case["name"])]
        return
    with pytest.raises(NotRecorded):
        SpendLog(path).begin(case["name"], BODY, body_bytes=SENT)
    assert not path.exists()


@pytest.mark.parametrize("case", cases("settings"))
def test_only_the_two_settings_are_recorded(path, case):
    if case["recorded"] is None:
        with pytest.raises(NotRecorded) as error:
            SpendLog(path).begin(None, case["body"], body_bytes=SENT)
        assert "secret" not in str(error.value) and not path.exists()
        return
    SpendLog(path).begin(None, case["body"], body_bytes=SENT)
    assert rows(path)[0]["settings"] == case["recorded"]


@pytest.mark.parametrize("case", cases("record_files"))
def test_where_a_record_may_be(tmp_path, case, limits):
    build(tmp_path, case)
    path, existing = tmp_path / case["record"], case.get("existing", "none")  # noqa: F811
    if existing in ("empty", "text"):
        path.write_text("" if existing == "empty" else "not a database, but a longer text " * 40)
        path.chmod(0o600)
    elif existing == "folder":
        path.mkdir()
    elif existing == "fifo":
        os.mkfifo(path, 0o600)
    elif existing == "version-1":
        version_1(path)
    elif existing != "none":
        SpendLog(path).begin(None, BODY, body_bytes=SENT)
        with contextlib.closing(sqlite3.connect(path)) as db:
            db.execute(f"PRAGMA user_version={existing}")
    before = state_of(tmp_path)
    if case["outcome"] == "ok":
        SpendLog(path).begin(None, BODY, body_bytes=SENT)
        assert len(rows(path)) == (2 if existing in (2, "version-1") else 1)
        return
    with pytest.raises(NotRecorded):
        SpendLog(path).begin(None, BODY, body_bytes=SENT)
    assert state_of(tmp_path) == before


def change_record(root: Path, changed: str) -> None:
    """What the table's ``completions`` describes; the record is ``root/a/r``."""
    path, moved = root / "a" / "r", root / "b"  # noqa: F811
    if changed == "moved_and_linked":
        path.rename(moved)
        path.symlink_to(moved)
        return
    path.unlink()
    if changed == "folder_removed":
        path.parent.rmdir()
    elif changed == "linked_to_nothing":
        path.symlink_to(moved)
    elif changed == "empty_file":
        path.touch(0o600)
    elif changed == "other_record":
        SpendLog(path).begin(None, BODY, body_bytes=SENT)
    else:
        assert changed == "removed"


@pytest.mark.parametrize("case", cases("completions"))
def test_a_record_changed_during_the_call_is_left_as_it_is(tmp_path, path, case):
    log = SpendLog(path)
    call_id = log.begin(None, BODY, body_bytes=SENT)
    change_record(tmp_path, case["changed"])
    before = contents(tmp_path)
    with pytest.raises(NotRecorded):
        log.finish(call_id, 200, read_figures(reply()))
    assert contents(tmp_path) == before


class Killed(BaseException):
    pass


@pytest.mark.parametrize("statement", CASES["first_write"]["stopped_before"])
def test_a_first_write_that_is_killed_leaves_a_usable_record(path, monkeypatch, statement):
    killed = []

    class Connection(sqlite3.Connection):
        def execute(self, sql, *args):
            if sql.startswith(statement):
                killed.append(sql)
                raise Killed
            return super().execute(sql, *args)

    real = sqlite3.connect
    monkeypatch.setattr(sqlite3, "connect", lambda *a, **kw: real(*a, **kw, factory=Connection))
    with pytest.raises(Killed):
        SpendLog(path).begin(None, BODY, body_bytes=SENT)
    monkeypatch.setattr(sqlite3, "connect", real)
    assert len(killed) == 1
    with contextlib.closing(sqlite3.connect(path)) as db:
        assert db.execute("PRAGMA user_version").fetchone() == (CASES["first_write"]["left_version"],)
        assert db.execute("SELECT name FROM sqlite_master").fetchall() == []
    SpendLog(path).begin(None, BODY, body_bytes=SENT)
    assert len(rows(path)) == 1


def test_completing_a_row_changes_only_that_row(path):
    log = SpendLog(path)
    first, second = log.begin(None, BODY, body_bytes=SENT), log.begin("r", BODY, body_bytes=SENT)
    before = rows(path)
    log.finish(second, 200, read_figures(reply()))
    one, two = rows(path)
    assert one == before[0] and one["id"] == first
    assert two == {**before[1], "http_status": 200, "input_tokens": 100, "output_tokens": 10, "cost_nanousd": 15000, "stop_reason": "end_turn"}


@contextlib.contextmanager
def locked(path):  # noqa: F811
    with contextlib.closing(sqlite3.connect(path, isolation_level=None)) as db:
        db.execute("BEGIN EXCLUSIVE")
        yield


def test_a_lock_is_waited_for_and_after_five_seconds_the_call_is_not_recorded(path):
    log = SpendLog(path)
    call_id = log.begin(None, BODY, body_bytes=SENT)
    held = threading.Event()

    def hold():
        with locked(path):
            held.set()
            time.sleep(0.5)

    thread = threading.Thread(target=hold)
    thread.start()
    held.wait()
    log.finish(call_id, 200)
    thread.join()
    assert rows(path)[0]["http_status"] == 200
    with locked(path):
        started = time.monotonic()
        with pytest.raises(NotRecorded, match="database is locked"):
            log.begin(None, BODY, body_bytes=SENT)
        waited = time.monotonic() - started
    assert waited > TABLE["busy_wait_s"] - 0.5 and len(rows(path)) == 1


# ------------------------------------------------------------------ the limits file


@pytest.mark.parametrize("case", cases("limits_files"))
def test_the_limits_file(case, tmp_path, monkeypatch):
    content = case["content"].replace("{pad}", " " * case.get("pad_length", 0))
    place, kind = CASES["places"][case.get("place", "plain")], case.get("kind", "file")
    build(tmp_path, place)
    path = tmp_path / place["key"]
    if kind in ("file", "symlink"):
        target = tmp_path / "target" if kind == "symlink" else path
        target.write_bytes(content.encode("latin-1"))
        target.chmod(int(case.get("mode", "0600"), 8))
        if kind == "symlink":
            path.symlink_to(target)
    elif kind == "dangling":
        path.symlink_to(tmp_path / "nothing")
    elif kind == "folder":
        path.mkdir(mode=0o700)
    elif kind == "fifo":
        os.mkfifo(path, 0o600)
    else:
        assert kind == "none"
    if "owner" in case:
        uid, real = {"other": os.getuid() + 1, "root": 0}[case["owner"]], os.fstat
        monkeypatch.setattr(os, "fstat", lambda fd: os.stat_result((*real(fd)[:4], uid, *real(fd)[5:])))
    if case["outcome"] == "ok":
        assert simplekey.read_limits(path) == {"run_nanousd": case["run_nanousd"], "month_nanousd": case["month_nanousd"]}
        return
    with pytest.raises(Refused) as error:
        simplekey.read_limits(path)
    assert error.value.reason == case["outcome"]
    assert error.value.detail == MESSAGES[case["outcome"]].replace("{path}", str(path))


def test_the_limits_file_is_where_the_table_says(home):  # noqa: F811
    save_limits(home, run=3, month=4)
    assert simplekey.read_limits() == {"run_nanousd": 3, "month_nanousd": 4}
    assert simplekey.limits_path() == home / CASES["paths"]["limits"]


@pytest.mark.parametrize("case", CASES["amounts"], ids=lambda c: c["shown"])
def test_how_an_amount_is_written(case):
    assert simplekey.format_usd(case["nanousd"]) == case["shown"]


# ------------------------------------------------------------------ what counts, and the check


def refused(log, run_id=None):
    with pytest.raises(Refused) as error:
        log.begin(run_id, BODY, body_bytes=SENT)
    return error.value


def add(path, *, component="model-bench", run_id=None, ts=None, cost=None, status=None, bound=None):
    """A row written here, not by the code under test; the record must exist."""
    with contextlib.closing(sqlite3.connect(path, isolation_level=None)) as db:
        db.execute("INSERT INTO simple_key_calls (id, ts, component, run_id, model, settings, price_version, cost_nanousd, http_status,"
                   " bound_nanousd) VALUES (?, ?, ?, ?, 'm', 's', 'p', ?, ?, ?)",
                   (os.urandom(8).hex(), time.time() if ts is None else ts, component, run_id, cost, status, bound))


def empty_record(path):
    SpendLog(path).begin(None, BODY, body_bytes=SENT)
    with contextlib.closing(sqlite3.connect(path, isolation_level=None)) as db:
        db.execute("DELETE FROM simple_key_calls")


@pytest.mark.parametrize("case", CASES["bound"]["cases"], ids=str)
def test_the_bound_of_a_new_row(path, case):
    body = {"max_tokens": case["max_tokens"], "thinking": {"type": "disabled"}}
    SpendLog(path).begin(None, body, body_bytes=case["body_bytes"])
    assert [r["bound_nanousd"] for r in rows(path)] == [case["bound_nanousd"]]


@pytest.mark.parametrize("case", CASES["counting"]["cases"], ids=lambda c: c["name"])
def test_what_a_row_counts(path, limits, case):
    empty_record(path)
    add(path, cost=case["cost_nanousd"], status=case["http_status"], bound=case["bound_nanousd"])
    add(path, component="ccg", cost=7)  # and the rows of every component are summed
    total = case["counts"] + 7
    limits(month=total)
    error = refused(SpendLog(path))
    assert error.reason == "month-limit" and len(rows(path)) == 2
    assert f"US${simplekey.format_usd(total)} counted" in error.detail
    limits(month=total + 1)
    SpendLog(path).begin(None, BODY, body_bytes=SENT)


@pytest.mark.parametrize("case", CASES["limit_checks"], ids=str)
def test_a_call_is_refused_when_what_is_spent_reaches_the_months_limit(path, limits, case):
    empty_record(path)
    if case["spent"]:
        add(path, cost=case["spent"])
    limits(month=case["limit"])
    if not case["refused"]:
        SpendLog(path).begin(None, BODY, body_bytes=SENT)
        return
    error = refused(SpendLog(path))
    wanted = MESSAGES["month-limit"].replace("{limit}", simplekey.format_usd(case["limit"]))
    assert (error.reason, error.detail) == ("month-limit", wanted.replace("{counted}", simplekey.format_usd(case["spent"])))
    assert len(rows(path)) == bool(case["spent"])


def test_ccg_has_no_run_limit(path, limits):
    assert {"component": simplekey.COMPONENT, "run_id": "r1", "run_limit": False} in CASES["who"]
    empty_record(path)
    add(path, component="ccg", run_id="r1", cost=50)
    limits(run=0)
    SpendLog(path).begin("r1", BODY, body_bytes=SENT)


@pytest.fixture
def zone(monkeypatch):
    def set_zone(name):
        monkeypatch.setenv("TZ", name)
        time.tzset()

    yield set_zone
    monkeypatch.undo()
    time.tzset()


@pytest.mark.parametrize("case", cases("month"))
def test_only_the_rows_of_the_calendar_month_count(path, limits, zone, case):
    zone(case["tz"])
    empty_record(path)
    log = SpendLog(path, clock=lambda: case["now"])
    add(path, ts=case["start"] - 0.5, cost=1000)
    add(path, ts=case["next"], cost=1000)
    add(path, ts=case["start"], cost=10)
    add(path, ts=case["next"] - 0.5, cost=5)
    limits(month=15)
    error = refused(log)
    assert error.reason == "month-limit" and "US$0.000000015 counted" in error.detail
    limits(month=16)
    log.begin(None, BODY, body_bytes=SENT)
    assert rows(path)[-1]["ts"] == case["now"]


def test_two_calls_at_the_line_add_one_row(path, limits, monkeypatch):
    """The sum and the row are one transaction: after its sum, each call gives the other every chance to come between."""
    empty_record(path)
    limits(month=1)
    summed, real = [], sqlite3.connect

    class Slow(sqlite3.Connection):
        def execute(self, sql, *args):
            if sql.startswith("BEGIN") and summed:
                time.sleep(0.5)  # a transaction of its own after the sum: the lock is free here
            found = super().execute(sql, *args)
            if sql.startswith("SELECT COALESCE(SUM"):
                summed.append(sql)
                time.sleep(0.3)
            return found

    monkeypatch.setattr(sqlite3, "connect", lambda *a, **kw: real(*a, **kw, factory=Slow))
    said = []

    def call():
        try:
            SpendLog(path).begin(None, BODY, body_bytes=SENT)
            said.append("added")
        except Refused as exc:
            said.append(exc.reason)

    threads = [threading.Thread(target=call) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)
    assert sorted(said) == ["added", "month-limit"] and len(rows(path)) == 1


# ------------------------------------------------------------------ the record of version 1


def version_1(path, statements=()):
    path.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.closing(sqlite3.connect(path, isolation_level=None)) as db:
        for statement in (*CASES["upgrade"]["version_1"], *statements):
            db.execute(statement)
    path.chmod(0o600)


def shape(path):
    with contextlib.closing(sqlite3.connect(path)) as db:
        (version,) = db.execute("PRAGMA user_version").fetchone()
        return version, [c[1] for c in db.execute("PRAGMA table_info(simple_key_calls)")]


def test_the_first_call_upgrades_a_record_of_version_1_and_keeps_its_rows(path):
    version_1(path)
    SpendLog(path).begin(None, BODY, body_bytes=SENT)
    assert shape(path) == (2, [c["name"] for c in TABLE["columns"]])
    old, new = rows(path)
    assert (old["id"], old["bound_nanousd"]) == ("old", None) and new["bound_nanousd"] == 394400


def test_an_old_row_without_a_cost_counts_the_fixed_bound(path, limits):
    version_1(path, [f"UPDATE simple_key_calls SET ts = {time.time()}"])
    limits(month=CASES["counting"]["unbounded_nanousd"])
    assert refused(SpendLog(path)).reason == "month-limit"
    limits(month=CASES["counting"]["unbounded_nanousd"] + 1)
    SpendLog(path).begin(None, BODY, body_bytes=SENT)


def test_a_refused_call_changes_nothing_of_a_record_of_version_1(path, limits):
    version_1(path)
    before = path.read_bytes()
    limits(month=0)
    refused(SpendLog(path))
    assert path.read_bytes() == before


def test_a_record_of_version_1_is_not_completed_without_being_upgraded(path):
    version_1(path)
    with pytest.raises(NotRecorded, match="version 1"):
        SpendLog(path).finish("old", 200)
    assert shape(path)[0] == 1


@pytest.mark.parametrize("first", ["gateway", "broker"])
def test_gateway_and_broker_rows_reach_the_months_limit_together(path, limits, first):
    from llmgateway.simplekey import LimitRefused, SpendLog as Gateway
    body = {"max_tokens": 1, "thinking": {"type": "disabled"}}
    begins = {"gateway": lambda: Gateway(path).begin("model-bench", run_id=None, settings=body, body_bytes=10),
              "broker": lambda: SpendLog(path).begin(None, body, body_bytes=10)}
    one = (10 + 1024) * 100 + 500  # the bound of each row, in flight
    limits(month=2 * one)
    second = "broker" if first == "gateway" else "gateway"
    begins[first](), begins[second]()
    with pytest.raises(Refused, match=f"US\\${simplekey.format_usd(2 * one)} counted"):
        begins["broker"]()
    with pytest.raises(LimitRefused):
        begins["gateway"]()
    assert len(rows(path)) == 2


# ------------------------------------------------------------------ the gateway and the broker on one record

WRITER = """
import sys
sys.path.insert(0, sys.argv[2])
import private_dir_block
private_dir_block.install_in_child()
import os, pwd
real = pwd.getpwuid(os.getuid())
entry = pwd.struct_passwd((*real[:5], sys.argv[3], real[6]))
pwd.getpwuid = lambda uid: entry
sys.path[:0] = sys.argv[4:]
which, body = sys.argv[1], {"max_tokens": 1, "thinking": {"type": "disabled"}}
reply = {"model": "claude-haiku-5-5", "stop_reason": "end_turn", "usage": {"input_tokens": 1, "output_tokens": 1}}
path = sys.stdin.readline().strip()
if which == "ccg":
    from ccg.broker.simplekey import SpendLog, read_figures
    log = SpendLog(path)
    begin = lambda: log.begin(None, body, body_bytes=10)
else:
    from llmgateway.simplekey import SpendLog, read_figures
    log = SpendLog(path)
    begin = lambda: log.begin("model-bench", run_id=None, settings=body, body_bytes=10)
print("ready", flush=True)
sys.stdin.readline()
for _ in range(20):
    log.finish(begin(), 200, read_figures(reply))
begin()
"""


def test_the_gateway_and_the_broker_write_one_record_at_once_and_spend_adds_it_up(path):
    from llmgateway.spend import totals
    sources = [str(GATEWAY_TESTS), pwd.getpwuid(os.getuid()).pw_dir, str(Path(__file__).resolve().parents[1]), str(GATEWAY_TESTS.parent / "src")]
    pipe = subprocess.PIPE
    both = [subprocess.Popen([sys.executable, "-c", WRITER, which, *sources], stdin=pipe, stdout=pipe, text=True) for which in ("ccg", "model-bench")]
    for process in both:
        process.stdin.write(f"{path}\n")
        process.stdin.flush()
        assert process.stdout.readline() == "ready\n"
    for process in both:
        process.stdin.write("\n")
        process.stdin.flush()
    for process in both:
        process.communicate(timeout=120)
        assert process.returncode == 0
    found = rows(path)
    assert sorted({r["component"] for r in found}) == ["ccg", "model-bench"] and len(found) == 42
    got = totals(path)
    assert (got.overall.calls, got.overall.cost_nanousd, got.overall.unknown) == (42, 40 * 600, 2)
    assert {name: (f.calls, f.input_tokens, f.output_tokens, f.unknown) for name, f in got.components.items()} == {
        "ccg": (21, 20, 20, 1), "model-bench": (21, 20, 20, 1)}
