"""The hosted-key guard against real bash: a short run of `shell_comparison` with a fixed seed. The
long one, by hand with any seed, is `proof/shell_comparison_run.py`."""

import os
import pathlib
import re
import time

import pytest
import shell_comparison
from hosted_guard_harness import GUARD

# With this seed and number no script falls into an accepted class (the list is in the long run's
# docstring). After a change to the lists of statements, look for another such pair.
SEED, SCRIPTS = 1, 400


@pytest.fixture(scope="module")
def place(tmp_path_factory):
    return shell_comparison.make_place(tmp_path_factory.mktemp("comparison"))


def everything_below(folder: pathlib.Path) -> dict[str, bytes | None]:
    return {
        str(path): path.read_bytes() if path.is_file() and not path.is_symlink() else None
        for path in folder.rglob("*")
    }


@pytest.fixture(scope="module")
def ran(place):
    """The scripts with what real bash did; they must leave the folder as it was."""
    root = place.programs.parent
    before = everything_below(root)
    ran = shell_comparison.run_all(place, shell_comparison.scripts(SEED, SCRIPTS))
    assert everything_below(root) == before
    return ran


def compare(place, ran, source):
    return shell_comparison.compare(place, shell_comparison.load_guard(source), ran)


def test_no_script_prints_the_key_while_the_guard_allows_it(place, ran):
    result = compare(place, ran, GUARD.read_text())
    assert result.broken == []
    assert result.misses == []
    assert result.counts["leak refused"] >= 50, result.counts  # it did compare something
    assert result.counts["no leak allowed"] >= 200, result.counts
    assert result.counts["not run"] <= SCRIPTS // 20, result.counts


@pytest.mark.parametrize(
    "right, wrong",
    [
        # Two faults of the guard's first version, put back.
        ("word = [] if empty else self.word_or_none() or []", "word = self.word_or_none() or []"),
        ("self.check_key(path, st)\n            self.check_roots(archived", "self.check_roots([]"),
    ],
    ids=["`X= cmd` reads the command as the value", "`tar -C` ignored"],
)
def test_a_fault_of_the_guard_is_found(place, ran, right, wrong):
    source = GUARD.read_text()
    assert source.count(right) == 1
    leaks = [each for each in ran if each[1]]
    result = compare(place, leaks, source.replace(right, wrong))
    assert result.misses and not result.broken


def test_a_guard_that_fails_is_not_taken_for_one_that_refuses(place, ran):
    source = GUARD.read_text()
    right = "clean = text.translate(_NO_MARKERS)"
    assert source.count(right) == 1
    result = compare(place, ran[:5], source.replace(right, "clean = 1 / 0"))
    assert len(result.broken) == 5 and "ZeroDivisionError" in result.broken[0][1]


def test_the_scripts_differ_by_seed_only():
    assert shell_comparison.scripts(3, 20) == shell_comparison.scripts(3, 20)
    assert shell_comparison.scripts(3, 20) != shell_comparison.scripts(4, 20)


# What a script can touch.


def test_a_script_reads_through_the_listed_programs_only(place):
    assert {path.name for path in place.programs.iterdir()} == {
        "bash", "cat", "env", "find", "grep", "head", "ls", "sort", "tar", "timeout", "xargs"
    }  # fmt: skip
    for script in shell_comparison.scripts(SEED, 3000):
        assert not re.search(r"/(?:bin|usr|etc|tmp|proc|dev/(?!null\b))|-(?:exec|delete)", script)
        assert not re.search(r">(?!/dev/null\b)", script), script


def limited(place, script):
    return shell_comparison.run_in_bash(place, script, shell_comparison.task_limit())


def test_the_key_is_seen_and_ordinary_text_is_not(place):
    assert limited(place, "cat ~/.config/llmgateway/x") == (True, "")
    assert limited(place, "cat ~/.config/other/x; cd ~; ls -a .config") == (False, "")
    assert limited(place, "cat ~/.config/llmgateway/x; if")[0] is None


def test_nothing_can_be_written_or_removed(place):
    assert "not found" in limited(place, "rm -f x; curl http://localhost")[1]
    limited(place, "(echo text > ~/new); cat ~/prg/x > ~/new2")
    sizes = [path.stat().st_size for path in place.home.glob("new*")]
    assert sizes == [0] * len(sizes)
    for path in place.home.glob("new*"):
        path.unlink()


def test_processes_and_time_are_limited(place, monkeypatch):
    _, errors = shell_comparison.run_in_bash(place, "ulimit -t >&2; ulimit -u >&2", 12345)
    assert errors == "4\n12345\n"
    leaked, errors = limited(place, "f() { f & f; }; f; wait")
    assert "maximum function nesting level exceeded" in errors
    monkeypatch.setattr(shell_comparison, "LIMIT_S", 1)
    monkeypatch.setattr(shell_comparison, "CPU_LIMIT_S", 20)
    mark = "mark" + os.urandom(6).hex()
    started = time.monotonic()
    assert limited(place, f": {mark}; (while :; do :; done) & while :; do :; done")[0] is None
    assert time.monotonic() - started < 10
    time.sleep(0.2)
    running = [p for p in pathlib.Path("/proc").glob("[0-9]*/cmdline") if mark in text_of(p)]
    assert running == []


def text_of(path: pathlib.Path) -> str:
    try:
        return path.read_text(errors="replace")
    except OSError:
        return ""  # it has just ended
