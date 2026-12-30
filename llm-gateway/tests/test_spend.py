"""`llmgateway.spend` and `bin/spend`: what the simple key mode's calls cost
(docs/plans/simple-hosted-key.md §3.3, FR-15, AC-14)."""

import contextlib
import os
import runpy
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from simple_key_env import CASES, home, limited, save_limits  # noqa: F401

from llmgateway import spend
from llmgateway.simplekey import SpendLog, read_figures
from llmgateway.spend import SpendUnreadable, run_figures, totals

# pytest's fixtures are used by their argument names
# ruff: noqa: F811

ROOT = Path(__file__).resolve().parents[2]
SETTINGS = {"max_tokens": 64, "thinking": {"type": "disabled"}}

pytestmark = pytest.mark.usefixtures("limited")


@pytest.fixture
def path(tmp_path):
    return tmp_path / "state" / "calls.sqlite3"


def record(path, component, status=None, tokens=None, model="claude-haiku-5-5", run_id=None):
    log = SpendLog(path)
    call_id = log.begin(component, run_id=run_id, settings=SETTINGS, body_bytes=100)
    if status is not None:
        figures = None
        if tokens is not None:
            usage = {"input_tokens": tokens[0], "output_tokens": tokens[1]}
            figures = read_figures({"model": model, "usage": usage})
        log.finish(call_id, status, figures)


def fill(path):
    record(path, "model-bench", 200, (1000, 11))  # 105,500 billionths of a dollar
    record(path, "model-bench", 200, (100_001, 2))  # 50,005,500
    record(path, "model-bench", 429)
    record(path, "model-bench")  # a timeout
    record(path, "ccg", 200, (7, 3))  # 2,200
    record(path, "ccg", 200)  # a reply without usage
    record(path, "ccg", 200, (50, 5), model="claude-opus-5-6")  # no price known
    record(path, "ccg", 302)


def figures(f):
    return (f.calls, f.input_tokens, f.output_tokens, f.cost_nanousd, f.refused, f.unknown)


def test_totals_are_the_sums_of_the_rows_overall_and_for_each_component(path):
    fill(path)
    got = totals(path)
    assert figures(got.overall) == (8, 101_058, 21, 50_113_200, 1, 4)
    assert {name: figures(f) for name, f in got.components.items()} == {
        "ccg": (4, 57, 8, 2_200, 0, 3),
        "model-bench": (4, 101_001, 13, 50_111_000, 1, 1),
    }
    with contextlib.closing(sqlite3.connect(path)) as db:
        columns = "COUNT(*), SUM(input_tokens), SUM(output_tokens), SUM(cost_nanousd)"
        (rows,) = db.execute(f"SELECT {columns} FROM simple_key_calls")
    assert rows == figures(got.overall)[:4]


@pytest.mark.parametrize(
    "status, refused",
    [
        (399, 0),
        (400, 1),
        (407, 1),
        (408, 0),
        (409, 1),
        (499, 1),
        (503, 1),
        (504, 0),
        (505, 1),
        (523, 1),
        (524, 0),
        (525, 1),
        (529, 1),
    ],
)
def test_a_refusal_is_an_error_status_that_is_never_billed(path, status, refused):
    """408, 504 and 524 are time-outs: the provider may have done the work."""
    record(path, "c", status)
    assert (totals(path).overall.refused, totals(path).overall.unknown) == (refused, 1 - refused)


def killed_while_writing(path, rows):
    """What a killed writer leaves: a part of its changes in the file, and the journal that takes
    them back. A copy taken during the write is the same."""
    with contextlib.closing(sqlite3.connect(path, isolation_level=None)) as db:
        db.execute("PRAGMA cache_size=1")  # changes reach the file before the end
        db.execute("BEGIN IMMEDIATE")
        db.executemany(
            "INSERT INTO simple_key_calls (id, ts, component, model, settings, price_version)"
            " VALUES (?, 1, 'c', 'm', 's', 'p')",
            [(f"{n:0200}",) for n in range(rows)],
        )
        killed = path.parent.parent / "killed"
        shutil.copytree(path.parent, killed)
        db.execute("ROLLBACK")
    return killed / path.name


def test_a_killed_writer_does_not_stop_the_command(path):
    fill(path)
    killed = killed_while_writing(path, 500)
    assert os.listdir(killed.parent) != [killed.name]  # its journal is still there
    assert totals(killed) == totals(path)
    assert os.listdir(killed.parent) == [killed.name]


def test_a_lock_is_waited_for(path):
    fill(path)
    held, done = threading.Event(), threading.Event()

    def hold():
        with contextlib.closing(sqlite3.connect(path, isolation_level=None)) as db:
            db.execute("BEGIN EXCLUSIVE")
            held.set()
            time.sleep(0.4)
            done.set()

    thread = threading.Thread(target=hold)
    thread.start()
    held.wait()
    assert totals(path).overall.calls == 8 and done.is_set()
    thread.join()


def test_it_does_not_keep_a_writer_waiting(path, monkeypatch):
    """Nothing of it is left open or locked, whether it could read the record or not."""
    fill(path)
    monkeypatch.setattr("llmgateway.simplekey.BUSY_WAIT_S", 0)
    totals(path)
    SpendLog(path, busy_wait_s=0).begin("c", run_id=None, settings=SETTINGS, body_bytes=100)
    with contextlib.closing(sqlite3.connect(path)) as db:
        db.execute("PRAGMA user_version=3")
    with pytest.raises(SpendUnreadable) as error:
        totals(path)
    with contextlib.closing(sqlite3.connect(path, timeout=0)) as db:
        db.execute("PRAGMA user_version=2")
    assert error.value


def test_no_record_means_no_calls_and_creates_nothing(path):
    assert figures(totals(path).overall) == (0, 0, 0, 0, 0, 0) and totals(path).components == {}
    assert not path.parent.exists()


def test_a_record_that_was_begun_but_never_written_means_no_calls(path):
    path.parent.mkdir()
    path.touch()
    assert totals(path).overall.calls == 0 and path.stat().st_size == 0


def test_an_unreadable_record_is_an_error_and_not_zero(path):
    record(path, "c", 200, (1, 1))
    with contextlib.closing(sqlite3.connect(path)) as db:
        db.execute("PRAGMA user_version=3")
    with pytest.raises(SpendUnreadable, match="version 3"):
        totals(path)
    path.write_bytes(b"not a database, and longer than a header " * 40)
    with pytest.raises(SpendUnreadable):
        totals(path)
    path.unlink()
    path.mkdir()
    with pytest.raises(SpendUnreadable):
        totals(path)


@pytest.mark.skipif(os.getuid() == 0, reason="root reads anything")
def test_a_record_or_folder_without_permission_is_an_error_and_not_zero(path):
    record(path, "c", 200, (1, 1))
    for place, mode in ((path, 0o000), (path.parent, 0o000)):
        before = place.stat().st_mode
        place.chmod(mode)
        try:
            with pytest.raises(SpendUnreadable):
                totals(path)
        finally:
            place.chmod(before)
    assert totals(path).overall.calls == 1


def test_a_record_removed_while_it_is_opened_is_not_created_again(path, monkeypatch):
    record(path, "c", 200, (1, 1))
    monkeypatch.setattr(spend.os, "stat", lambda p: path.unlink())
    with pytest.raises(SpendUnreadable):
        totals(path)
    monkeypatch.undo()
    assert not path.exists()


def test_reading_changes_nothing(path):
    fill(path)
    before = (path.read_bytes(), path.stat().st_mtime_ns, os.listdir(path.parent))
    totals(path)
    assert (path.read_bytes(), path.stat().st_mtime_ns, os.listdir(path.parent)) == before


# --- one run ---


def test_the_figures_of_a_run_are_those_of_its_own_rows(path):
    fill(path)
    record(path, "model-bench", run_id="r1")  # a timeout, made again
    record(path, "model-bench", 200, (100, 10), run_id="r1")  # 15,000
    record(path, "model-bench", 504, run_id="r1")
    record(path, "model-bench", 429, run_id="r1")
    record(path, "model-bench", 200, (7, 3), run_id="r1")  # 2,200
    record(path, "model-bench", 200, (1, 1), run_id="r2")  # 600
    record(path, "ccg", 200, (1000, 0), run_id="r1")  # another component's run of that name
    assert figures(run_figures(path, "model-bench", "r1")) == (5, 107, 13, 17_200, 1, 2)
    assert figures(run_figures(path, "model-bench", "r2")) == (1, 1, 1, 600, 0, 0)
    assert figures(run_figures(path, "ccg", "r1")) == (1, 1000, 0, 100_000, 0, 0)
    assert figures(run_figures(path, "model-bench", "r")) == (0, 0, 0, 0, 0, 0)


def test_a_run_without_a_record_has_no_calls_and_an_unreadable_record_is_an_error(path):
    assert run_figures(path, "c", "r1").calls == 0 and not path.parent.exists()
    path.mkdir(parents=True)
    with pytest.raises(SpendUnreadable):
        run_figures(path, "c", "r1")


# --- the command ---


def test_the_command_shows_each_component_and_the_total(home, capsys):
    save_limits(home)
    fill(home / CASES["paths"]["record"])
    assert spend.main([]) == 0
    lines = capsys.readouterr().out.splitlines()
    table = [line.split() for line in lines]
    assert ["ccg", "4", "57", "8", "0.000002", "0", "3"] in table
    assert ["model-bench", "4", "101,001", "13", "0.050111", "1", "1"] in table
    assert ["total", "8", "101,058", "21", "0.050113", "1", "4"] in table
    assert "estimate" in "\n".join(lines) and "The cost of 4 calls" in "\n".join(lines)


def test_without_unknown_calls_the_command_does_not_mention_them(home, capsys):
    save_limits(home)
    record(home / CASES["paths"]["record"], "c", 200, (1, 1))
    assert spend.main([]) == 0
    assert "The cost of" not in capsys.readouterr().out


@pytest.mark.parametrize("status", [None, 504, 200])
def test_a_record_with_only_calls_of_unknown_cost_is_shown(home, capsys, status):
    save_limits(home)
    record(home / CASES["paths"]["record"], "c", status)
    assert spend.main([]) == 0
    out = capsys.readouterr().out
    assert ["total", "1", "0", "0", "0.000000", "0", "1"] in [x.split() for x in out.splitlines()]
    assert "The cost of 1 call " in out and "No hosted calls" not in out


def test_with_no_record_the_command_says_so_and_creates_nothing(home, capsys):
    assert spend.main([]) == 0
    assert "No hosted calls are recorded" in capsys.readouterr().out
    assert os.listdir(home) == []


def test_an_unreadable_record_is_an_exit_code_and_a_message(home, capsys):
    (home / CASES["paths"]["record"]).mkdir(parents=True)
    assert spend.main([]) == 1
    out = capsys.readouterr()
    assert out.out == "" and "cannot be read" in out.err


def test_the_command_takes_no_arguments(home):
    with pytest.raises(SystemExit) as stop:
        spend.main(["--path", "x"])
    assert stop.value.code == 2


def test_the_script_runs_that_command_from_its_own_checkout(home, monkeypatch, capsys):
    save_limits(home)
    record(home / CASES["paths"]["record"], "c", 200, (1, 1))
    monkeypatch.setattr(sys, "argv", ["spend"])
    monkeypatch.setattr(sys, "path", list(sys.path))
    with pytest.raises(SystemExit) as stop:
        runpy.run_path(str(ROOT / "llm-gateway" / "bin" / "spend"), run_name="__main__")
    assert stop.value.code == 0 and "total" in capsys.readouterr().out


def test_the_script_finds_its_own_source_from_any_folder_with_any_python(tmp_path):
    # --help reads no record, so the account's own one is not touched.
    script = ROOT / "llm-gateway" / "bin" / "spend"
    link = tmp_path / "spend"
    link.symlink_to(script)
    for command in ([shutil.which("python3"), str(script)], [str(link)]):
        done = subprocess.run(
            [*command, "--help"], cwd=tmp_path, env={"PATH": "/usr/bin:/bin"}, capture_output=True
        )
        assert done.returncode == 0 and b"usage: spend" in done.stdout


def test_a_record_of_version_1_is_still_summed(path):
    path.parent.mkdir()
    with contextlib.closing(sqlite3.connect(path, isolation_level=None)) as db:
        for statement in CASES["upgrade"]["version_1"]:
            db.execute(statement)
    assert figures(totals(path).overall) == (1, 0, 0, 0, 0, 1)
