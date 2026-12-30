"""`llmgateway.simplekey.SpendLog`: one row per hosted call, in its own database
(docs/plans/simple-hosted-key.md §3.3)."""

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
from simple_key_env import CASES, build_place, cases, home, limited, save_limits  # noqa: F401

from llmgateway.simplekey import NotRecorded, SpendLog, read_figures

TABLE = CASES["table"]
SENT = {"max_tokens": 64, "thinking": {"type": "disabled"}}
MODEL = CASES["model"]
BODY = 1000

pytestmark = pytest.mark.usefixtures("limited")


@pytest.fixture
def path(tmp_path):
    return tmp_path / "state" / "calls.sqlite3"


def begin(log, component="model-bench", run_id="r1", settings=SENT):
    return log.begin(component, run_id=run_id, settings=settings, body_bytes=BODY)


def rows(path):
    with contextlib.closing(sqlite3.connect(path)) as db:
        db.row_factory = sqlite3.Row
        return [dict(r) for r in db.execute(f"SELECT * FROM {TABLE['name']} ORDER BY ts, rowid")]


def reply(**change):
    usage = {"input_tokens": 100, "output_tokens": 10}
    return {"model": MODEL, "stop_reason": "end_turn", "usage": usage, **change}


# --- the table and its file ---


def test_the_table_is_the_shared_one(path):
    begin(SpendLog(path))
    with contextlib.closing(sqlite3.connect(path)) as db:
        found = [
            dict(zip(("name", "type", "notnull", "pk"), (c[1], c[2], c[3], c[5]), strict=True))
            for c in db.execute(f"PRAGMA table_info({TABLE['name']})")
        ]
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
        begin(SpendLog(path))
    finally:
        os.umask(before)
    assert seen == [int(TABLE["file_mode"], 8)]
    assert stat.S_IMODE(path.stat().st_mode) == int(TABLE["file_mode"], 8)
    assert stat.S_IMODE(path.parent.stat().st_mode) == int(CASES["paths"]["folder_mode"], 8)


def test_the_default_place_is_the_accounts_state_folder(home):  # noqa: F811
    save_limits(home)
    begin(SpendLog())
    assert len(rows(home / CASES["paths"]["record"])) == 1


# --- a call: begun as unknown, completed from the reply ---


def test_a_row_begins_unknown(path):
    before = time.time()
    call_id = begin(SpendLog(path))
    (row,) = rows(path)
    assert before <= row.pop("ts") <= time.time()
    assert row == {
        "id": call_id,
        "component": "model-bench",
        "run_id": "r1",
        "model": MODEL,
        "settings": CASES["settings"][0]["recorded"].replace("384", "64"),
        "input_tokens": None,
        "output_tokens": None,
        "cost_nanousd": None,
        "price_version": CASES["price_version"],
        "http_status": None,
        "stop_reason": None,
        "bound_nanousd": (BODY + 1024) * 100 + 64 * 500,
    }


def test_a_reply_completes_its_own_row_only(path):
    log = SpendLog(path)
    first, second = begin(log), begin(log, run_id=None)
    log.finish(second, 200, read_figures(reply()))
    one, two = rows(path)
    assert (one["id"], one["http_status"], one["input_tokens"]) == (first, None, None)
    assert two["id"] == second and two["run_id"] is None
    assert (two["input_tokens"], two["output_tokens"], two["cost_nanousd"]) == (100, 10, 15000)
    assert (two["http_status"], two["stop_reason"], two["model"]) == (200, "end_turn", MODEL)


def test_an_error_status_completes_the_row_without_figures(path):
    log = SpendLog(path)
    log.finish(begin(log), 401)
    (row,) = rows(path)
    assert row["http_status"] == 401 and row["model"] == MODEL
    assert row["input_tokens"] is row["cost_nanousd"] is row["stop_reason"] is None


# --- what a reply says ---


@pytest.mark.parametrize("case", cases("usage"))
def test_usage(case):
    data = reply()
    if "reply" in case:
        data["usage"] = case["reply"]
    else:
        del data["usage"]
    got = read_figures(data)
    assert (got.input_tokens, got.output_tokens, got.cost_nanousd) == (
        case["input_tokens"],
        case["output_tokens"],
        case["cost_nanousd"],
    )


@pytest.mark.parametrize("case", cases("reported_models"))
def test_a_reported_model_is_recorded_and_priced_only_when_it_is_the_one_asked(case):
    got = read_figures(reply(model=case["reported"]))
    assert (got.model, got.same_model) == (case["recorded"], case["same_model"])
    assert got.cost_nanousd == (15000 if case["same_model"] else None)
    assert (got.input_tokens, got.output_tokens) == (100, 10)


@pytest.mark.parametrize("case", cases("stop_reasons"))
def test_stop_reason(case):
    assert read_figures(reply(stop_reason=case["reported"])).stop_reason == case["recorded"]


# --- only these values ---


@pytest.mark.parametrize(
    "settings",
    [
        {},
        {"max_tokens": 64},
        {**SENT, "system": "secret"},
        {**SENT, "max_tokens": "secret"},
        {**SENT, "max_tokens": True},
        {**SENT, "max_tokens": 0},
        {**SENT, "thinking": "secret"},
        {**SENT, "thinking": {"type": "disabled", "note": "secret"}},
        {**SENT, "thinking": {"type": "enabled"}},
    ],
)
def test_settings_hold_only_the_two_values_sent(path, settings):
    with pytest.raises(NotRecorded) as error:
        begin(SpendLog(path), settings=settings)
    assert "secret" not in str(error.value) and not path.exists()


@pytest.mark.parametrize("field", ["component", "run_id"])
@pytest.mark.parametrize("case", cases("names"))
def test_names_are_plain_identifiers(path, case, field):
    if case["allowed"]:
        begin(SpendLog(path), **{field: case["name"]})
        assert rows(path)[0][field] == case["name"]
        return
    with pytest.raises(NotRecorded):
        begin(SpendLog(path), **{field: case["name"]})
    assert not path.exists()


# --- a record that cannot be written ---


def state_of(root):
    """Everything below a folder: kind, mode, size and time of the last change."""
    found = {str(p.relative_to(root)): p.lstat() for p in root.rglob("*")}
    return {name: (s.st_mode, s.st_size, s.st_mtime_ns) for name, s in found.items()}


@pytest.mark.parametrize("case", cases("record_files"))
def test_where_a_record_may_be(tmp_path, case):
    build_place(tmp_path, case)
    path, existing = tmp_path / case["record"], case.get("existing", "none")
    if existing in ("empty", "text"):
        path.write_text("" if existing == "empty" else "not a database, but a longer text " * 40)
        path.chmod(0o600)
    elif existing == "folder":
        path.mkdir()
    elif existing == "fifo":
        os.mkfifo(path, 0o600)
    elif existing == "version-1":
        with contextlib.closing(sqlite3.connect(path, isolation_level=None)) as db:
            for statement in CASES["upgrade"]["version_1"]:
                db.execute(statement)
        path.chmod(0o600)
    elif existing != "none":
        begin(SpendLog(path))
        with contextlib.closing(sqlite3.connect(path)) as db:
            db.execute(f"PRAGMA user_version={existing}")
    before = state_of(tmp_path)
    if case["outcome"] == "ok":
        begin(SpendLog(path))
        assert len(rows(path)) == (2 if existing in (2, "version-1") else 1)
        return
    with pytest.raises(NotRecorded):
        begin(SpendLog(path))
    assert state_of(tmp_path) == before


def contents(root):
    """`state_of` without the times of folders: SQLite's journal comes and goes in an empty one."""
    return {name: s[:2] if stat.S_ISDIR(s[0]) else s for name, s in state_of(root).items()}


def change_record(root, changed):
    """What the table's `completions` describes; the record is `root/a/r`."""
    path, moved = root / "a" / "r", root / "b"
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
        begin(SpendLog(path))
    else:
        assert changed == "removed"


@pytest.mark.parametrize("case", cases("completions"))
def test_a_record_changed_during_the_call_is_left_as_it_is(tmp_path, case):
    log = SpendLog(tmp_path / "a" / "r")
    call_id = begin(log)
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
        begin(SpendLog(path))
    monkeypatch.setattr(sqlite3, "connect", real)
    assert len(killed) == 1
    with contextlib.closing(sqlite3.connect(path)) as db:
        assert db.execute("PRAGMA user_version").fetchone() == (
            CASES["first_write"]["left_version"],
        )
        assert db.execute("SELECT name FROM sqlite_master").fetchall() == []
    begin(SpendLog(path))
    assert len(rows(path)) == 1


def refused(path, match):
    with pytest.raises(NotRecorded, match=match):
        begin(SpendLog(path))


def test_a_link_in_the_place_of_the_record_is_not_followed(path):
    path.parent.mkdir()
    elsewhere = path.parent.parent / "elsewhere"
    for link in (path, Path(f"{path}-journal")):
        link.symlink_to(elsewhere)
        refused(path, "is a link|unable to open")  # SQLite itself refuses a linked journal
        assert not elsewhere.exists()
        link.unlink()
    begin(SpendLog(path))


def test_a_link_in_the_place_of_its_folder_is_not_followed(path):
    elsewhere = path.parent.parent / "elsewhere"
    elsewhere.mkdir()
    path.parent.symlink_to(elsewhere)
    refused(path, "is a link")
    assert os.listdir(elsewhere) == []


def test_a_record_that_became_a_link_is_not_completed_through_it(path):
    log = SpendLog(path)
    call_id = begin(log)
    moved = path.rename(path.parent / "moved")
    path.symlink_to(moved)
    with pytest.raises(NotRecorded, match="is a link"):
        log.finish(call_id, 200, read_figures(reply()))
    assert rows(moved)[0]["http_status"] is None


def test_the_record_is_never_inside_a_git_tree(tmp_path):
    (tmp_path / "repo" / ".git").mkdir(parents=True)
    (tmp_path / "repo" / "sub").mkdir()
    (tmp_path / "state").symlink_to(tmp_path / "repo" / "sub")
    for place in ("repo/calls.sqlite3", "repo/a/b/calls.sqlite3", "state/a/calls.sqlite3"):
        refused(tmp_path / place, "inside a git work tree")
    assert sorted(p.name for p in (tmp_path / "repo").rglob("*")) == [".git", "sub"]
    begin(SpendLog(tmp_path / "beside" / "calls.sqlite3"))


def test_a_folder_reached_through_a_link_further_up_is_used(tmp_path):
    (tmp_path / "disk").mkdir()
    (tmp_path / "local").symlink_to(tmp_path / "disk")
    begin(SpendLog(tmp_path / "local" / "state" / "calls.sqlite3"))
    assert (tmp_path / "disk" / "state" / "calls.sqlite3").exists()


def test_a_file_that_is_not_the_record_is_refused_and_left_as_it_is(path):
    path.parent.mkdir()
    path.write_bytes(b"something else entirely, longer than a header " * 40)
    before = path.read_bytes()
    refused(path, "DatabaseError")
    assert path.read_bytes() == before


@pytest.mark.parametrize("version", [3, 99])
def test_a_record_of_another_version_is_refused(path, version):
    begin(SpendLog(path))
    with contextlib.closing(sqlite3.connect(path)) as db:
        db.execute(f"PRAGMA user_version={version}")
    refused(path, f"version {version}")
    assert len(rows(path)) == 1


def test_a_folder_or_a_fifo_in_its_place_is_refused(path):
    path.mkdir(parents=True)
    refused(path, "calls.sqlite3: (IsADirectory|Permission)Error")
    path.rmdir()
    os.mkfifo(path, 0o600)
    refused(path, "not a regular file")


@pytest.mark.skipif(os.getuid() == 0, reason="root writes anywhere")
def test_a_folder_that_cannot_be_written_is_refused(path):
    path.parent.mkdir(mode=0o500)
    refused(path, "calls.sqlite3: (IsADirectory|Permission)Error")


def test_a_removed_record_is_not_created_again_to_complete_a_call(path):
    log = SpendLog(path)
    call_id = begin(log)
    path.unlink()
    with pytest.raises(NotRecorded):
        log.finish(call_id, 200, read_figures(reply()))
    assert not path.exists()
    begin(log)
    with pytest.raises(NotRecorded):
        log.finish(call_id, 200, read_figures(reply()))
    assert rows(path)[0]["http_status"] is None


# --- several writers ---


@contextlib.contextmanager
def locked(path):
    with contextlib.closing(sqlite3.connect(path, isolation_level=None)) as db:
        db.execute("BEGIN EXCLUSIVE")
        yield db


def test_a_lock_is_waited_for(path):
    log = SpendLog(path)
    call_id = begin(log)
    held = threading.Event()

    def hold():
        with locked(path):
            held.set()
            time.sleep(0.5)

    for write in (lambda: begin(log), lambda: log.finish(call_id, 200, read_figures(reply()))):
        held.clear()
        thread = threading.Thread(target=hold)
        thread.start()
        held.wait()
        started = time.monotonic()
        write()
        assert time.monotonic() - started > 0.2
        thread.join()
    assert [r["http_status"] for r in rows(path)] == [200, None]


def test_the_wait_for_a_lock_ends_after_five_seconds(path):
    log = SpendLog(path)
    begin(log)
    with locked(path):
        started = time.monotonic()
        with pytest.raises(NotRecorded, match="database is locked"):
            begin(log)
        waited = time.monotonic() - started
    assert TABLE["busy_wait_s"] - 0.5 < waited < TABLE["busy_wait_s"] + 2
    assert len(rows(path)) == 1


WRITER = """
import sys
sys.path[:0] = sys.argv[3:]
import private_dir_block
private_dir_block.install_in_child()
import os, pwd
real = pwd.getpwuid(os.getuid())
entry = pwd.struct_passwd((*real[:5], sys.argv[2], real[6]))
pwd.getpwuid = lambda uid: entry
from llmgateway.simplekey import SpendLog, read_figures
usage = {"input_tokens": 1, "output_tokens": 1}
reply = {"model": "claude-haiku-5-5", "stop_reason": "end_turn", "usage": usage}
log = SpendLog(sys.argv[1])
print("ready", flush=True)
sys.stdin.readline()
for _ in range(40):
    sent = {"max_tokens": 1, "thinking": {"type": "disabled"}}
    call = log.begin("c", run_id=None, settings=sent, body_bytes=9)
    log.finish(call, 200, read_figures(reply))
"""


def test_two_processes_write_at_once_from_a_record_that_does_not_exist_yet(path, limited):  # noqa: F811
    here = Path(__file__).resolve().parent
    command = [
        sys.executable,
        "-c",
        WRITER,
        str(path),
        str(limited),
        str(here.parent / "src"),
        str(here),
    ]
    pipe = subprocess.PIPE
    both = [subprocess.Popen(command, stdin=pipe, stdout=pipe, text=True) for _ in range(2)]
    for process in both:
        assert process.stdout.readline() == "ready\n"
    for process in both:
        process.stdin.write("\n")
        process.stdin.flush()
    for process in both:
        process.communicate(timeout=60)
        assert process.returncode == 0
    found = rows(path)
    assert len(found) == 80 and {r["cost_nanousd"] for r in found} == {600}
