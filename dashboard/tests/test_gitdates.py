"""`checks/gitdates.py` against real planted repositories (plan `docs/plans/dashboard4.md` 2.5).

Dates are planted with `GIT_COMMITTER_DATE`; the unit under test runs the real `git` except where
a recording wrapper is needed to see its argv and environment.
"""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

import pytest

from dashboard.checks import gitdates
from dashboard.checks.gitdates import build_argv, last_changes

GIT = shutil.which("git") or "git"
WALL = datetime(2026, 6, 1, tzinfo=UTC).timestamp()
DOC_DIR = "docs/plans"


def sh(cwd: Path, *args: str, date: str | None = None) -> None:
    env = {
        "PATH": os.environ["PATH"],
        "HOME": str(cwd),
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@t",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@t",
    }
    if date:
        env["GIT_COMMITTER_DATE"] = date
        env["GIT_AUTHOR_DATE"] = date
    subprocess.run([GIT, *args], cwd=cwd, env=env, check=True, capture_output=True)


def init(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    sh(path, "init", "-q", "-b", "main")
    return path


def commit(repo: Path, name: str, date: str, text: str = "x") -> str:
    rel = f"{DOC_DIR}/{name}"
    f = repo / rel
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(text + date)
    sh(repo, "add", "--", rel)
    sh(repo, "commit", "-q", "-m", f"c {name}", date=date)
    return rel


def stamp(y, mo, d, h=0, mi=0, s=0) -> datetime:
    return datetime(y, mo, d, h, mi, s, tzinfo=UTC)


def run(repo: Path, paths, **kw):
    kw.setdefault("wall", lambda: WALL)
    return last_changes(repo, paths, GIT, **kw)


@pytest.fixture
def repo(tmp_path):
    return init(tmp_path / "repo")


def test_commit_date_is_the_newest_commit_per_path_in_utc(repo):
    a = commit(repo, "a.md", "2026-03-01T10:00:00+02:00")
    commit(repo, "a.md", "2026-04-01T10:00:00+00:00")
    b = commit(repo, "b.md", "2026-02-01T00:00:00-03:00")
    res = run(repo, [a, b])
    assert res.failure is None
    assert res.changed[a] == stamp(2026, 4, 1, 10)
    assert res.changed[b] == stamp(2026, 2, 1, 3)


def test_a_path_with_no_history_is_not_recorded(repo):
    a = commit(repo, "a.md", "2026-03-01T00:00:00+00:00")
    res = run(repo, [a, f"{DOC_DIR}/ghost.md"])
    assert res.changed[f"{DOC_DIR}/ghost.md"] is None
    assert res.changed[a] is not None


def test_a_bracket_name_is_not_a_glob_for_its_neighbour(repo):
    one = commit(repo, "a1.md", "2026-03-01T00:00:00+00:00")
    br = commit(repo, "a[1].md", "2026-05-01T00:00:00+00:00")
    res = run(repo, [one, br])
    assert res.changed[one] == stamp(2026, 3, 1)
    assert res.changed[br] == stamp(2026, 5, 1)


def test_a_name_starting_with_a_dash_is_read_as_a_path(repo):
    dash = commit(repo, "-rf.md", "2026-03-05T00:00:00+00:00")
    assert run(repo, [dash]).changed[dash] == stamp(2026, 3, 5)


def test_a_touched_unchanged_file_does_not_count(repo):
    a = commit(repo, "a.md", "2026-01-01T00:00:00+00:00")
    os.utime(repo / a, (WALL - 10, WALL - 10))
    assert run(repo, [a]).changed[a] == stamp(2026, 1, 1)


def test_an_uncommitted_edit_counts_by_file_time(repo):
    a = commit(repo, "a.md", "2026-01-01T00:00:00+00:00")
    (repo / a).write_text("edited")
    mt = WALL - 86400
    os.utime(repo / a, (mt, mt))
    assert run(repo, [a]).changed[a] == datetime.fromtimestamp(mt, UTC)


def test_an_untracked_file_counts_by_file_time(repo):
    commit(repo, "a.md", "2026-01-01T00:00:00+00:00")
    new = f"{DOC_DIR}/new.md"
    (repo / new).write_text("n")
    mt = WALL - 3600
    os.utime(repo / new, (mt, mt))
    assert run(repo, [new]).changed[new] == datetime.fromtimestamp(mt, UTC)


def test_a_gitignored_untracked_file_has_no_date(repo):
    commit(repo, "a.md", "2026-01-01T00:00:00+00:00")
    (repo / ".gitignore").write_text("ig.md\n")
    ig = f"{DOC_DIR}/ig.md"
    (repo / ig).write_text("n")
    os.utime(repo / ig, (WALL - 100, WALL - 100))  # in bounds: only the ignore rule can hide it
    assert run(repo, [ig]).changed[ig] is None


def test_a_staged_edit_counts_by_file_time(repo):
    a = commit(repo, "a.md", "2026-01-01T00:00:00+00:00")
    (repo / a).write_text("staged edit")
    sh(repo, "add", "--", a)
    mt = WALL - 7200
    os.utime(repo / a, (mt, mt))
    assert run(repo, [a]).changed[a] == datetime.fromtimestamp(mt, UTC)


def test_a_staged_new_file_counts_by_file_time(repo):
    commit(repo, "a.md", "2026-01-01T00:00:00+00:00")
    new = f"{DOC_DIR}/new.md"
    (repo / new).write_text("n")
    sh(repo, "add", "--", new)
    mt = WALL - 7200
    os.utime(repo / new, (mt, mt))
    assert run(repo, [new]).changed[new] == datetime.fromtimestamp(mt, UTC)


def test_a_planted_replace_ref_cannot_redate_a_document(repo):
    commit(repo, "a.md", "2026-01-01T00:00:00+00:00")
    a = commit(repo, "a.md", "2026-02-01T00:00:00+00:00")
    sha = subprocess.run(
        [GIT, "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()
    fake = subprocess.run(
        [GIT, "rev-parse", "HEAD~1"], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()
    # replace HEAD by its parent: `git log` would then show the January commit, or nothing newer
    sh(repo, "replace", sha, fake)
    assert run(repo, [a]).changed[a] == stamp(2026, 2, 1)


def test_the_newest_committer_date_wins_over_log_order(repo):
    commit(repo, "a.md", "2026-05-01T00:00:00+00:00")
    a = commit(repo, "a.md", "2026-03-01T00:00:00+00:00")  # listed first, older (clock skew)
    assert run(repo, [a]).changed[a] == stamp(2026, 5, 1)


def test_a_user_level_ignore_file_cannot_hide_a_document(repo, tmp_path):
    commit(repo, "a.md", "2026-01-01T00:00:00+00:00")
    home = tmp_path / "home"
    (home / ".config" / "git").mkdir(parents=True)
    (home / ".config" / "git" / "ignore").write_text("*.md\n")
    new = f"{DOC_DIR}/new.md"
    (repo / new).write_text("n")
    os.utime(repo / new, (WALL - 100, WALL - 100))
    res = last_changes(repo, [new], GIT, lambda: WALL, home=str(home))
    assert res.changed[new] == datetime.fromtimestamp(WALL - 100, UTC)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf"), 1e30])
def test_an_unusable_clock_is_not_recorded_and_not_a_git_failure(repo, bad):
    a = commit(repo, "a.md", "2026-03-01T00:00:00+00:00")
    res = last_changes(repo, [a], GIT, lambda: bad)
    assert res.failure is None
    assert res.changed == {a: None}


def test_git_runs_with_stdin_closed(repo, tmp_path):
    rel = commit(repo, "a.md", "2026-03-01T00:00:00+00:00")
    out = tmp_path / "stdin"
    fake = script(tmp_path, f'readlink /proc/self/fd/0 > {out}\nexec {GIT} "$@"\n')
    r, w = os.pipe()
    saved = os.dup(0)
    os.dup2(r, 0)  # the parent's stdin is a live pipe: an inheriting child would show it
    try:
        last_changes(repo, [rel], fake, lambda: WALL)
    finally:
        os.dup2(saved, 0)
        for fd in (r, w, saved):
            os.close(fd)
    assert out.read_text().strip() == "/dev/null"


def test_a_deleted_document_keeps_its_commit_date(repo):
    a = commit(repo, "a.md", "2026-01-01T00:00:00+00:00")
    (repo / a).unlink()
    assert run(repo, [a]).changed[a] == stamp(2026, 1, 1)


# --- bounds: rejected, never clamped -------------------------------------------------------------


@pytest.mark.parametrize(
    "date,ok",
    [
        ("2026-06-01T01:00:00+00:00", True),  # exactly +3600 s
        ("2026-06-01T01:00:01+00:00", False),  # +3601 s
        ("2031-01-01T00:00:00+00:00", False),
        ("2000-01-01T00:00:00+00:00", True),
        ("1999-12-31T23:59:59+00:00", False),
        ("1970-01-02T00:00:00+00:00", False),
    ],
)
def test_commit_date_bounds(repo, date, ok):
    a = commit(repo, "a.md", date)
    got = run(repo, [a]).changed[a]
    assert (got is not None) is ok
    if ok:
        assert got == datetime.fromisoformat(date)


def test_a_bad_newest_commit_is_not_replaced_by_an_older_good_one(repo):
    commit(repo, "a.md", "2026-01-01T00:00:00+00:00")
    a = commit(repo, "a.md", "2035-01-01T00:00:00+00:00")
    res = run(repo, [a])
    assert res.failure is None
    assert res.changed[a] is None


@pytest.mark.parametrize("delta,ok", [(3600, True), (3601, False)])
def test_a_dirty_file_time_bound_ahead(repo, delta, ok):
    a = commit(repo, "a.md", "2026-01-01T00:00:00+00:00")
    (repo / a).write_text("edit")
    os.utime(repo / a, (WALL + delta, WALL + delta))
    got = run(repo, [a]).changed[a]
    assert (got is not None) is ok


def test_a_dirty_file_time_before_2000_is_not_recorded_not_the_older_commit(repo):
    a = commit(repo, "a.md", "2026-01-01T00:00:00+00:00")
    (repo / a).write_text("edit")
    os.utime(repo / a, (86400, 86400))
    assert run(repo, [a]).changed[a] is None


def test_the_newer_of_commit_and_file_time_wins(repo):
    a = commit(repo, "a.md", "2026-05-20T00:00:00+00:00")
    (repo / a).write_text("edit")
    old = datetime(2026, 5, 1, tzinfo=UTC).timestamp()  # checkout-style old mtime
    os.utime(repo / a, (old, old))
    assert run(repo, [a]).changed[a] == stamp(2026, 5, 20)


@pytest.mark.parametrize(
    "text,expected",
    [
        ("nan", None),
        ("inf", None),
        ("2026-03-01T00:00:00", None),  # naive
        ("2026-03-01", None),
        ("", None),
        ("9999999999999", None),
        ("2026-03-01T00:00:00+00:00", stamp(2026, 3, 1)),
    ],
)
def test_commit_stamp_parser(text, expected):
    assert gitdates._commit_stamp(text, WALL) == expected


@pytest.mark.parametrize("mtime", [float("nan"), float("inf"), -float("inf"), 1e30])
def test_file_stamp_rejects_non_finite_and_huge_times(tmp_path, monkeypatch, mtime):
    f = tmp_path / "f.md"
    f.write_text("x")
    real = Path.lstat

    class St:
        st_mode = stat.S_IFREG
        st_mtime = mtime

    monkeypatch.setattr(Path, "lstat", lambda self: St() if self == f else real(self))
    assert gitdates._file_stamp(f, WALL) == (True, None)
    assert gitdates._file_stamp(f, float("nan")) == (True, None)


def test_hostile_log_output_is_ignored_not_trusted(tmp_path):
    out = (
        b"\0not a date\nx.md\n\0 2026-03-01T00:00:00+00:00\nok.md\n\xff\xfe.md\n"
        b"\0\0\n\nplain line without nul\n"
    )
    got = gitdates._parse_log(out, WALL)
    assert got["x.md"] is None
    assert got["ok.md"] == stamp(2026, 3, 1)
    assert (
        got["plain line without nul"] is None
    )  # a stray name gets no date, a bad block no good one


# --- not recorded, quietly ----------------------------------------------------------------------


def test_no_git_entry_is_null_without_a_notice(tmp_path):
    (tmp_path / DOC_DIR).mkdir(parents=True)
    (tmp_path / DOC_DIR / "a.md").write_text("x")
    res = run(tmp_path, [f"{DOC_DIR}/a.md"])
    assert res.failure is None
    assert res.changed == {f"{DOC_DIR}/a.md": None}


def test_a_copy_nested_in_another_repository_is_not_dated(repo):
    commit(repo, "a.md", "2026-03-01T00:00:00+00:00")
    nested = repo / "copy"
    rel = f"{DOC_DIR}/a.md"
    (nested / DOC_DIR).mkdir(parents=True)
    (nested / rel).write_text("x")
    res = run(nested, [rel], wall=time.time)
    assert res.failure is None
    assert res.changed[rel] is None


def test_an_empty_git_dir_inside_another_repository_is_not_dated(repo):
    """git ignores a `.git` that is not a repository and finds the parent: the top level differs
    from the root, and the untracked copy's file time must not be passed off as its date."""
    commit(repo, "a.md", "2026-03-01T00:00:00+00:00")
    nested = repo / "copy"
    rel = f"{DOC_DIR}/a.md"
    (nested / ".git").mkdir(parents=True)
    (nested / DOC_DIR).mkdir(parents=True)
    (nested / rel).write_text("x")
    res = run(nested, [rel], wall=time.time)
    assert res.failure is None
    assert res.changed[rel] is None


def test_a_shallow_clone_is_not_dated(repo, tmp_path):
    commit(repo, "a.md", "2026-03-01T00:00:00+00:00")
    commit(repo, "b.md", "2026-03-02T00:00:00+00:00")
    clone = tmp_path / "shallow"
    subprocess.run(
        [GIT, "clone", "-q", "--depth", "1", f"file://{repo}", str(clone)],
        check=True,
        capture_output=True,
        env={"PATH": os.environ["PATH"], "HOME": str(tmp_path), "GIT_CONFIG_GLOBAL": "/dev/null"},
    )
    rel = f"{DOC_DIR}/a.md"
    res = run(clone, [rel])
    assert res.failure is None
    assert res.changed[rel] is None


def test_a_full_clone_is_dated(repo, tmp_path):
    rel = commit(repo, "a.md", "2026-03-01T00:00:00+00:00")
    clone = tmp_path / "full"
    subprocess.run(
        [GIT, "clone", "-q", f"file://{repo}", str(clone)],
        check=True,
        capture_output=True,
        env={"PATH": os.environ["PATH"], "HOME": str(tmp_path), "GIT_CONFIG_GLOBAL": "/dev/null"},
    )
    assert run(clone, [rel]).changed[rel] == stamp(2026, 3, 1)


def test_a_worktree_git_file_is_dated(repo, tmp_path):
    rel = commit(repo, "a.md", "2026-03-01T00:00:00+00:00")
    wt = tmp_path / "wt"
    sh(repo, "worktree", "add", "-q", str(wt), "-b", "other")
    assert (wt / ".git").is_file()
    assert run(wt, [rel]).changed[rel] == stamp(2026, 3, 1)


def test_a_symlinked_root_is_dated(repo, tmp_path):
    rel = commit(repo, "a.md", "2026-03-01T00:00:00+00:00")
    link = tmp_path / "link"
    link.symlink_to(repo, target_is_directory=True)
    res = run(link, [rel])
    assert res.failure is None
    assert res.changed[rel] == stamp(2026, 3, 1)


def test_no_paths_runs_nothing(tmp_path):
    res = last_changes(tmp_path, [], git="/nonexistent/git")
    assert res.changed == {} and res.failure is None


# --- failures become a reason, never an exception ----------------------------------------------


def test_missing_git_is_invalid_config(repo):
    rel = commit(repo, "a.md", "2026-03-01T00:00:00+00:00")
    res = last_changes(repo, [rel], git="no-such-git-binary", wall=lambda: WALL)
    assert res.failure == "invalid-config"
    assert res.changed == {rel: None}


def script(tmp_path: Path, body: str, name: str = "fakegit") -> str:
    p = tmp_path / name
    p.write_text("#!/bin/sh\n" + body)
    p.chmod(0o755)
    return str(p)


def test_a_sleeping_git_times_out_fast(repo, tmp_path):
    rel = commit(repo, "a.md", "2026-03-01T00:00:00+00:00")
    fake = script(tmp_path, "sleep 30\n")
    t0 = os.times().elapsed
    res = last_changes(repo, [rel], fake, lambda: WALL, timeout_s=0.6)
    assert res.failure == "timeout"
    assert res.changed == {rel: None}
    assert os.times().elapsed - t0 < 3


def test_a_grandchild_holding_the_pipe_is_killed_with_the_group(repo, tmp_path):
    rel = commit(repo, "a.md", "2026-03-01T00:00:00+00:00")
    marker = tmp_path / "alive"
    fake = script(tmp_path, f"(sleep 3; touch {marker}) &\nsleep 30\n")
    res = last_changes(repo, [rel], fake, lambda: WALL, timeout_s=0.6)
    assert res.failure == "timeout"
    time.sleep(3.5)
    assert not marker.exists()


def test_output_over_the_cap_is_a_failure(repo, tmp_path, monkeypatch):
    rel = commit(repo, "a.md", "2026-03-01T00:00:00+00:00")
    monkeypatch.setattr(gitdates, "MAX_OUTPUT", 1000)
    fake = script(tmp_path, "head -c 100000 /dev/zero | tr '\\0' 'a'\n")
    res = last_changes(repo, [rel], fake, lambda: WALL)
    assert res.failure == "unexpected"
    assert res.changed == {rel: None}


def test_output_just_under_the_cap_is_accepted(tmp_path, monkeypatch):
    run_out = gitdates._run(
        [script(tmp_path, "printf aaaa\n")],
        {"PATH": "/usr/bin:/bin"},
        tmp_path,
        time.monotonic() + 5,
    )
    assert run_out == b"aaaa"
    monkeypatch.setattr(gitdates, "MAX_OUTPUT", 3)
    with pytest.raises(gitdates._Failure):
        gitdates._run([script(tmp_path, "printf aaaa\n", "g2")], {}, tmp_path, time.monotonic() + 5)


def test_a_nonzero_exit_is_unexpected(repo, tmp_path):
    rel = commit(repo, "a.md", "2026-03-01T00:00:00+00:00")
    res = last_changes(repo, [rel], script(tmp_path, "exit 128\n"), lambda: WALL)
    assert res.failure == "unexpected"


def test_git_refusing_a_foreign_owned_repo_is_unexpected(repo, tmp_path):
    rel = commit(repo, "a.md", "2026-03-01T00:00:00+00:00")
    fake = script(tmp_path, "echo 'fatal: detected dubious ownership' >&2\nexit 128\n")
    res = last_changes(repo, [rel], fake, lambda: WALL)
    assert res.failure == "unexpected"


def test_a_chatty_stderr_cannot_stall_the_read(repo, tmp_path):
    rel = commit(repo, "a.md", "2026-03-01T00:00:00+00:00")
    real = GIT
    fake = script(tmp_path, f'head -c 1000000 /dev/zero >&2\nexec {real} "$@"\n')
    res = last_changes(repo, [rel], fake, lambda: WALL, timeout_s=4)
    assert res.failure is None
    assert res.changed[rel] == stamp(2026, 3, 1)


def test_failure_text_never_leaves_the_module(repo, tmp_path):
    rel = commit(repo, "a.md", "2026-03-01T00:00:00+00:00")
    fake = script(tmp_path, "echo SECRET-TOKEN >&2\necho SECRET-TOKEN\nexit 1\n")
    res = last_changes(repo, [rel], fake, lambda: WALL)
    assert "SECRET" not in repr(res)


# --- argv and environment pins ------------------------------------------------------------------


def recorder(tmp_path: Path) -> tuple[str, Path]:
    out = tmp_path / "rec"
    out.mkdir()
    body = (
        f"n=$(ls {out} | wc -l)\n"
        f'printf "%s\\n" "$@" > {out}/argv.$n\n'
        f"env > {out}/env.$n\n"
        f'exec {GIT} "$@"\n'
    )
    return script(tmp_path, body, "rec-git"), out


def recorded(out: Path):
    calls = []
    for argv_file in sorted(out.glob("argv.*"), key=lambda p: int(p.suffix[1:])):
        argv = argv_file.read_text().splitlines()
        env = dict(
            line.split("=", 1)
            for line in (out / argv_file.name.replace("argv", "env")).read_text().splitlines()
            if "=" in line
        )
        calls.append((argv, env))
    return calls


def verb_of(argv: list[str]) -> str:
    skip = 0
    for i, tok in enumerate(argv):
        if skip:
            skip -= 1
        elif tok == "-c":
            skip = 1
        elif not tok.startswith("-"):
            return tok
    raise AssertionError(argv)


def test_the_three_calls_are_read_only_literal_and_separated(repo, tmp_path):
    rel = commit(repo, "a.md", "2026-03-01T00:00:00+00:00")
    sh(repo, "config", "filter.f.clean", "cat")
    fake, out = recorder(tmp_path)
    res = last_changes(repo, [rel], fake, lambda: WALL)
    assert res.changed[rel] == stamp(2026, 3, 1)
    calls = recorded(out)
    for argv, _env in calls:  # every call that reads content or history neutralises the driver
        if verb_of(argv) in {"log", "ls-files", "diff-index"}:
            assert "filter.f.clean=" in argv and "filter.f.process=" in argv, argv
    assert [verb_of(a) for a, _ in calls] == [
        "rev-parse",
        "rev-parse",
        "config",
        "log",
        "ls-files",
        "diff-index",
    ]
    for argv, _env in calls:
        assert "--literal-pathspecs" in argv
        assert "--no-literal-pathspecs" not in argv
        assert "--no-optional-locks" in argv
        assert "-c" in argv
        assert verb_of(argv) in {"rev-parse", "config", "log", "ls-files", "diff-index"}
        assert "--no-replace-objects" in argv
        assert argv.index("--literal-pathspecs") < argv.index(verb_of(argv))
        assert argv.count("--") == (0 if verb_of(argv) == "config" else 1)
        assert not set(argv) & {"status", "add", "commit", "gc", "fetch", "update-index"}
        pairs = [argv[i + 1] for i, tok in enumerate(argv) if tok == "-c"]
        assert {"core.fsmonitor=false", "core.quotePath=false", "log.showSignature=false"} <= set(
            pairs
        )
    log_argv = calls[3][0]
    assert log_argv[log_argv.index("--") + 1 :] == [DOC_DIR]
    assert "--no-renames" in log_argv and "--name-only" in log_argv


def test_the_argv_builder_refuses_a_writing_verb():
    for verb in ("status", "add", "commit", "update-index", "gc"):
        with pytest.raises(ValueError):
            build_argv("git", verb)
    argv = build_argv("git", "log", pathspecs=["-weird", "a[1]"])
    assert argv[argv.index("--") :] == ["--", "-weird", "a[1]"]
    assert argv[:2] == ["git", "--no-pager"]


PLANTS = {
    "GIT_DIR": "/nonexistent",
    "GIT_WORK_TREE": "/nonexistent",
    "GIT_INDEX_FILE": "/nonexistent/idx",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES": "/nonexistent",
    "GIT_OBJECT_DIRECTORY": "/nonexistent",
    "GIT_NAMESPACE": "x",
    "GIT_CEILING_DIRECTORIES": "/",
    "GIT_DISCOVERY_ACROSS_FILESYSTEM": "1",
    "GIT_CONFIG_COUNT": "1",
    "GIT_CONFIG_KEY_0": "core.fsmonitor",
    "GIT_CONFIG_VALUE_0": "/bin/false",
    "GIT_CONFIG_PARAMETERS": "'core.pager=evil'",
    "GIT_CONFIG": "/nonexistent",
    "GIT_EXEC_PATH": "/nonexistent",
    "GIT_EXTERNAL_DIFF": "/bin/false",
    "GIT_PAGER": "evil",
    "GIT_SSH_COMMAND": "evil",
    "GIT_SSH": "evil",
    "GIT_ASKPASS": "evil",
    "GIT_TRACE": "1",
    "GIT_TRACE2": "1",
    "GIT_TRACE_PACKET": "1",
    "GIT_PROXY_COMMAND": "evil",
    "GIT_REPLACE_REF_BASE": "x",
    "GIT_NO_REPLACE_OBJECTS": "0",
    "GIT_ATTR_SOURCE": "x",
    "GIT_COMMITTER_DATE": "1999-01-01T00:00:00+00:00",
    "GIT_AUTHOR_DATE": "1999-01-01T00:00:00+00:00",
    "GIT_DEFAULT_HASH": "sha256",
    "LD_PRELOAD": "/nonexistent.so",
    "LD_LIBRARY_PATH": "/nonexistent",
    "PAGER": "evil",
    "EDITOR": "evil",
    "BASH_ENV": "/nonexistent",
    "ENV": "/nonexistent",
    "http_proxy": "http://evil",
    "HTTPS_PROXY": "http://evil",
    "SECRET_PARENT_VAR": "leak",
}


@pytest.mark.parametrize("var", sorted(PLANTS))
def test_a_parent_planted_variable_never_reaches_git(repo, tmp_path, monkeypatch, var):
    rel = commit(repo, "a.md", "2026-03-01T00:00:00+00:00")
    fake, out = recorder(tmp_path)
    monkeypatch.setenv(var, PLANTS[var])
    res = last_changes(repo, [rel], fake, lambda: WALL)
    assert res.changed[rel] == stamp(2026, 3, 1)  # and the planted value did not mislead git
    for _argv, env in recorded(out):
        assert var not in env, var


def test_the_environment_is_exactly_the_scrubbed_set(repo, tmp_path):
    rel = commit(repo, "a.md", "2026-03-01T00:00:00+00:00")
    fake, out = recorder(tmp_path)
    last_changes(repo, [rel], fake, lambda: WALL, home="/home/x")
    expected = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": "/home/x",
        "LC_ALL": "C",
        "GIT_OPTIONAL_LOCKS": "0",
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": "/dev/null",
    }
    calls = recorded(out)
    assert len(calls) == 6
    for _argv, env in calls:
        env = {k: v for k, v in env.items() if k not in {"PWD", "SHLVL", "_", "OLDPWD"}}
        assert env == expected


def _tree_bytes(git_dir: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(git_dir)): p.read_bytes()
        for p in sorted(git_dir.rglob("*"))
        if p.is_file()
    }


def test_the_git_directory_is_byte_identical_after_a_read(repo):
    a = commit(repo, "a.md", "2026-03-01T00:00:00+00:00")
    (repo / a).write_text("dirty")
    (repo / DOC_DIR / "u.md").write_text("new")
    before = _tree_bytes(repo / ".git")
    res = run(repo, [a, f"{DOC_DIR}/u.md"], wall=time.time)
    assert res.changed[a] is not None
    assert _tree_bytes(repo / ".git") == before


# --- configured filter drivers are programs: they must never run -------------------------------


def _filter_repo(repo: Path, tmp_path: Path, section: str, settings: dict[str, str]):
    """A committed doc, a `.gitattributes` bound to filter `f`, a touched (so content-compared)
    file, and a marker program that records that it ran."""
    rel = commit(repo, "a.md", "2026-03-01T00:00:00+00:00", "body")
    (repo / ".gitattributes").write_text("*.md filter=f\n")
    marker = tmp_path / "ran"
    prog = tmp_path / "prog.sh"
    prog.write_text(f"#!/bin/sh\ntouch {marker}\ncat\n")
    prog.chmod(0o755)
    for var, mode in settings.items():
        value = f"{prog}" if mode == "prog" else mode
        sh(repo, "config", f"filter.{section}.{var}", value)
    os.utime(repo / rel, (WALL - 50, WALL - 50))  # unchanged content, changed stat: git compares
    sh(repo, "add", "--", ".gitattributes")
    return rel, marker


@pytest.mark.parametrize("case", ["clean", "process", "all-three"])
def test_a_configured_filter_driver_never_runs(repo, tmp_path, case):
    settings = {
        "clean": {"clean": "prog"},
        "process": {"process": "prog"},
        "all-three": {"clean": "prog", "smudge": "prog", "process": "prog"},
    }[case]
    rel, marker = _filter_repo(repo, tmp_path, "f", settings)
    # positive control: the same repo under a bare `git ls-files -m` does run the driver
    subprocess.run([GIT, "ls-files", "-m", "-o", "--", DOC_DIR], cwd=repo, capture_output=True)
    assert marker.exists(), "control: the planted driver must fire without the neutralisation"
    marker.unlink()
    res = run(repo, [rel], wall=lambda: WALL)
    assert not marker.exists()
    assert res.failure is None


def test_a_filter_driver_name_with_dots_never_runs(repo, tmp_path):
    rel = commit(repo, "a.md", "2026-03-01T00:00:00+00:00", "body")
    (repo / ".gitattributes").write_text("*.md filter=a.b.c\n")
    marker = tmp_path / "ran"
    prog = tmp_path / "prog.sh"
    prog.write_text(f"#!/bin/sh\ntouch {marker}\ncat\n")
    prog.chmod(0o755)
    sh(repo, "config", "filter.a.b.c.clean", str(prog))
    os.utime(repo / rel, (WALL - 50, WALL - 50))
    subprocess.run([GIT, "ls-files", "-m", "--", DOC_DIR], cwd=repo, capture_output=True)
    assert marker.exists(), "control"
    marker.unlink()
    assert run(repo, [rel]).failure is None
    assert not marker.exists()


def test_a_required_failing_driver_cannot_fail_the_read(repo, tmp_path):
    rel, _ = _filter_repo(repo, tmp_path, "f", {"clean": "false", "required": "true"})
    res = run(repo, [rel])
    assert res.failure is None


def test_a_driver_name_git_cannot_carry_is_not_recorded_quietly(repo):
    rel = commit(repo, "a.md", "2026-03-01T00:00:00+00:00")
    sh(repo, "config", "filter.x=y.clean", "true")
    res = run(repo, [rel])
    assert res.failure is None
    assert res.changed == {rel: None}


def _off(driver: str) -> list[str]:
    return [f"filter.{driver}.{v}=" for v in ("clean", "smudge", "process")] + [
        f"filter.{driver}.required=false"
    ]


@pytest.mark.parametrize(
    "names,expected",
    [
        (b"", []),
        (b"filter.f.clean\0", _off("f")),
        (b"filter.a.b.clean\0filter.a.b.process\0", _off("a.b")),
        (b"filter.f.clean\0filter.g.smudge\0", _off("f") + _off("g")),
        (b"core.x\0", None),
        (b"filter.\0", None),
        (b"filter.x=y.clean\0", None),
        (b"filter.x\ny.clean\0", None),
    ],
)
def test_filter_overrides_parser(names, expected):
    assert gitdates.filter_overrides(names) == expected


def test_the_config_verb_is_only_a_name_listing():
    with pytest.raises(ValueError):
        build_argv("git", "config", "user.name", "x")
    with pytest.raises(ValueError):
        build_argv("git", "config", "--unset", "x")
    build_argv("git", "config", "-z", "--name-only", "--get-regexp", "^x")


def test_a_later_bad_date_does_not_keep_an_earlier_good_one(repo):
    commit(repo, "a.md", "2035-01-01T00:00:00+00:00")
    a = commit(repo, "a.md", "2026-03-01T00:00:00+00:00")  # newest in log order, good
    res = run(repo, [a])
    assert res.failure is None
    assert res.changed[a] is None


def test_a_repository_with_no_commit_is_quietly_not_recorded(repo):
    (repo / DOC_DIR).mkdir(parents=True)
    (repo / DOC_DIR / "a.md").write_text("x")
    res = run(repo, [f"{DOC_DIR}/a.md"])
    assert res.failure is None
    assert res.changed == {f"{DOC_DIR}/a.md": None}
