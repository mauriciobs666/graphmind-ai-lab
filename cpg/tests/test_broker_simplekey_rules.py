"""``ccg.broker.simplekey``: the key, price and record rules it repeats from the gateway, over the shared table
``llm-gateway/tests/simple_key_cases.json`` (docs/plans/simple-hosted-key.md §3.3, §3.5). Every section of the table is run here; the ``rows`` and the
``test_key`` cases against the whole exchanger are in ``test_broker_simplekey.py``."""
from __future__ import annotations

import contextlib
import os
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
    AGENT, CASES, GATEWAY_TESTS, OWNER, cases, home, messages_reply, random_key, real_private_folder_untouched, rows, save_key)

TABLE = CASES["table"]
BODY = {"max_tokens": 384, "thinking": {"type": "disabled"}}


def test_every_section_of_the_table_is_known_here():
    """A section added to the table fails this test until the broker's tests run it."""
    assert set(CASES) == {
        "about", "paths", "model", "endpoint", "price_version", "test_key", "places", "key_files", "prices", "usage", "reported_models",
        "stop_reasons", "names", "settings", "rows", "record_files", "completions", "first_write", "table"}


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
    SpendLog().begin(None, BODY)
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
def path(tmp_path):
    return tmp_path / "a" / "r"


def state_of(root: Path) -> dict:
    found = {str(p.relative_to(root)): p.lstat() for p in root.rglob("*")}
    return {name: (s.st_mode, s.st_size, s.st_mtime_ns) for name, s in found.items()}


def contents(root: Path) -> dict:
    """`state_of` without the times of folders: SQLite's journal comes and goes in an empty one."""
    return {name: s[:2] if stat.S_ISDIR(s[0]) else s for name, s in state_of(root).items()}


def test_the_table_is_the_shared_one(path):
    SpendLog(path).begin(None, BODY)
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
        SpendLog(path).begin(None, BODY)
    finally:
        os.umask(before)
    assert seen == [int(TABLE["file_mode"], 8)] == [stat.S_IMODE(path.stat().st_mode)]
    assert stat.S_IMODE(path.parent.stat().st_mode) == int(CASES["paths"]["folder_mode"], 8)


@pytest.mark.parametrize("case", cases("names"))
def test_a_run_id_is_a_plain_identifier(path, case):
    if case["allowed"]:
        SpendLog(path).begin(case["name"], BODY)
        assert [(r["component"], r["run_id"]) for r in rows(path)] == [("ccg", case["name"])]
        return
    with pytest.raises(NotRecorded):
        SpendLog(path).begin(case["name"], BODY)
    assert not path.exists()


@pytest.mark.parametrize("case", cases("settings"))
def test_only_the_two_settings_are_recorded(path, case):
    if case["recorded"] is None:
        with pytest.raises(NotRecorded) as error:
            SpendLog(path).begin(None, case["body"])
        assert "secret" not in str(error.value) and not path.exists()
        return
    SpendLog(path).begin(None, case["body"])
    assert rows(path)[0]["settings"] == case["recorded"]


@pytest.mark.parametrize("case", cases("record_files"))
def test_where_a_record_may_be(tmp_path, case):
    build(tmp_path, case)
    path, existing = tmp_path / case["record"], case.get("existing", "none")  # noqa: F811
    if existing in ("empty", "text"):
        path.write_text("" if existing == "empty" else "not a database, but a longer text " * 40)
        path.chmod(0o600)
    elif existing == "folder":
        path.mkdir()
    elif existing == "fifo":
        os.mkfifo(path, 0o600)
    elif existing != "none":
        SpendLog(path).begin(None, BODY)
        with contextlib.closing(sqlite3.connect(path)) as db:
            db.execute(f"PRAGMA user_version={existing}")
    before = state_of(tmp_path)
    if case["outcome"] == "ok":
        SpendLog(path).begin(None, BODY)
        assert len(rows(path)) == (2 if existing == 1 else 1)
        return
    with pytest.raises(NotRecorded):
        SpendLog(path).begin(None, BODY)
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
        SpendLog(path).begin(None, BODY)
    else:
        assert changed == "removed"


@pytest.mark.parametrize("case", cases("completions"))
def test_a_record_changed_during_the_call_is_left_as_it_is(tmp_path, path, case):
    log = SpendLog(path)
    call_id = log.begin(None, BODY)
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
        SpendLog(path).begin(None, BODY)
    monkeypatch.setattr(sqlite3, "connect", real)
    assert len(killed) == 1
    with contextlib.closing(sqlite3.connect(path)) as db:
        assert db.execute("PRAGMA user_version").fetchone() == (CASES["first_write"]["left_version"],)
        assert db.execute("SELECT name FROM sqlite_master").fetchall() == []
    SpendLog(path).begin(None, BODY)
    assert len(rows(path)) == 1


def test_completing_a_row_changes_only_that_row(path):
    log = SpendLog(path)
    first, second = log.begin(None, BODY), log.begin("r", BODY)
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
    call_id = log.begin(None, BODY)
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
            log.begin(None, BODY)
        waited = time.monotonic() - started
    assert waited > TABLE["busy_wait_s"] - 0.5 and len(rows(path)) == 1


# ------------------------------------------------------------------ the gateway and the broker on one record

WRITER = """
import sys
sys.path.insert(0, sys.argv[2])
import private_dir_block
private_dir_block.install_in_child()
sys.path[:0] = sys.argv[3:]
which, body = sys.argv[1], {"max_tokens": 1, "thinking": {"type": "disabled"}}
reply = {"model": "claude-haiku-5-5", "stop_reason": "end_turn", "usage": {"input_tokens": 1, "output_tokens": 1}}
path = sys.stdin.readline().strip()
if which == "ccg":
    from ccg.broker.simplekey import SpendLog, read_figures
    log = SpendLog(path)
    begin = lambda: log.begin(None, body)
else:
    from llmgateway.simplekey import SpendLog, read_figures
    log = SpendLog(path)
    begin = lambda: log.begin("model-bench", run_id=None, settings=body)
print("ready", flush=True)
sys.stdin.readline()
for _ in range(20):
    log.finish(begin(), 200, read_figures(reply))
begin()
"""


def test_the_gateway_and_the_broker_write_one_record_at_once_and_spend_adds_it_up(path):
    from llmgateway.spend import totals
    sources = [str(GATEWAY_TESTS), str(Path(__file__).resolve().parents[1]), str(GATEWAY_TESTS.parent / "src")]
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
