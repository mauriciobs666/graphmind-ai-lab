"""`identity_ro`: the registry read that takes no lock and writes nothing (plan 3.4, review M1)."""

from __future__ import annotations

import hashlib
import logging
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from dashboard.identity_ro import (
    WILIB_REL,
    ReadOnlyIdentity,
    WilibOriginError,
    assert_wilib_origin,
    import_pinned_wilib,
)

REPO = Path(__file__).resolve().parents[2]
PINNED = REPO / WILIB_REL
import_pinned_wilib(PINNED)

from coordgraph.identity import load_identity  # noqa: E402
from wilib import alloc, project  # noqa: E402


def git_common_dir(root: Path) -> Path:
    out = subprocess.run(
        ["git", "rev-parse", "--git-common-dir"],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    )
    return (root / out.stdout.strip()).resolve()


def snapshot(root: Path) -> dict[str, str]:
    """Every file under `.work-items/` and the git common dir: path -> sha256 of its bytes."""
    seen: dict[str, str] = {}
    for base in (root / ".work-items", git_common_dir(root)):
        for p in sorted(base.rglob("*")):
            if p.is_file():
                seen[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    return seen


@pytest.fixture
def repo(tmp_path):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    project.init(tmp_path, "GAL", ["a", "b", "repo"])
    initiative = alloc.new(tmp_path, "I", title="three")
    feature = alloc.new(tmp_path, "F", parent=initiative, title="a feature")
    return tmp_path, initiative, feature


def flush(root: Path) -> None:
    from wilib.store import Store

    Store(root, alloc.load_key(root)).flush()


def candidates(identity, token: str) -> frozenset[str]:
    return identity.resolve(token, "a").candidates


# --- it reads the same registry the locking loader does ----------------------------------------


def test_it_resolves_what_the_locking_loader_resolves(repo):
    root, initiative, feature = repo
    flush(root)
    mine = ReadOnlyIdentity(root, PINNED).load()
    theirs = load_identity(root)
    assert mine.registry is not None and theirs.registry is not None
    for token in (initiative, feature, "GAL-F9999", "K-050", "not a token"):
        a, b = mine.resolve(token, "a"), theirs.resolve(token, "a")
        assert (a.state, a.candidates) == (b.state, b.candidates), token
    assert mine.registry.unflushed == theirs.registry.unflushed == 0


def test_an_id_allocated_after_the_last_flush_still_resolves(repo):
    root, _, feature = repo
    flush(root)
    late = alloc.new(root, "T", parent=feature, title="journal only")
    ident = ReadOnlyIdentity(root, PINNED).load()
    assert ident.registry is not None
    assert ident.resolve(late, "a").state == "resolved"
    assert ident.registry.unflushed >= 1


def test_each_load_is_a_fresh_identity_so_new_ids_appear_without_a_restart(repo):
    root, _, feature = repo
    reader = ReadOnlyIdentity(root, PINNED)
    assert reader.load() is not reader.load()
    late = alloc.new(root, "T", parent=feature, title="after the first load")
    assert reader.load().resolve(late, "a").state == "resolved"


# --- it never writes or creates anything --------------------------------------------------------


def test_loading_leaves_work_items_and_the_git_common_dir_byte_identical(repo):
    root, _, _ = repo
    flush(root)
    before = snapshot(root)
    reader = ReadOnlyIdentity(root, PINNED)
    for _ in range(3):
        assert reader.load().registry is not None
    assert snapshot(root) == before


def test_a_fresh_clone_state_is_read_without_recreating_the_journal_or_lock(repo):
    root, _, _ = repo
    flush(root)
    # what a fresh clone looks like: tracked copy only, no journal, no lock file
    shutil.rmtree(git_common_dir(root) / "work-items")
    before = snapshot(root)
    ident = ReadOnlyIdentity(root, PINNED).load()
    assert ident.registry is not None  # the tracked copy alone still reads
    assert snapshot(root) == before


def test_positive_control_the_locking_loader_does_change_that_tree(repo):
    """If this stops holding, the snapshot could no longer catch a swap to the locking reader."""
    root, _, _ = repo
    flush(root)
    shutil.rmtree(git_common_dir(root) / "work-items")
    before = snapshot(root)
    assert load_identity(root).registry is not None
    assert snapshot(root) != before


# --- degraded identity is visible, never raised, never leaks text ------------------------------


def test_no_registry_gives_a_degraded_identity_with_the_class_only(tmp_path, caplog):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    with caplog.at_level(logging.WARNING, logger="dashboard.identity"):
        ident = ReadOnlyIdentity(tmp_path, PINNED).load()
    assert ident.registry is None
    assert ident.why == "AllocError"
    assert str(tmp_path) not in (ident.why or "")
    assert str(tmp_path) in caplog.text  # the raw text goes to the log


def test_a_torn_read_is_retried_once(repo, monkeypatch):
    root, _, _ = repo
    flush(root)
    reader = ReadOnlyIdentity(root, PINNED)
    store = reader._ensure_store()
    real = store.read_journal
    calls = {"n": 0}

    def torn():
        calls["n"] += 1
        if calls["n"] == 1:
            raise ValueError("torn line")
        return real()

    monkeypatch.setattr(store, "read_journal", torn)
    assert reader.load().registry is not None
    assert calls["n"] == 2


def test_two_failed_reads_degrade_instead_of_raising(repo, monkeypatch):
    root, _, _ = repo
    reader = ReadOnlyIdentity(root, PINNED)
    monkeypatch.setattr(reader._ensure_store(), "read_tracked", lambda: 1 / 0)
    ident = reader.load()
    assert ident.registry is None and ident.why == "ZeroDivisionError"


# --- wilib comes from the pinned directory only -------------------------------------------------


def test_the_origin_assertion_accepts_the_pinned_dir_and_refuses_any_other():
    assert_wilib_origin(str(PINNED / "wilib" / "__init__.py"), PINNED)
    with pytest.raises(WilibOriginError):
        assert_wilib_origin("/tmp/elsewhere/wilib/__init__.py", PINNED)
    with pytest.raises(WilibOriginError):
        assert_wilib_origin(None, PINNED)
    with pytest.raises(WilibOriginError):  # a prefix-sibling directory is not "under"
        assert_wilib_origin(str(PINNED) + "-evil/wilib/__init__.py", PINNED)


def test_the_loaded_wilib_lies_under_the_pinned_directory():
    import wilib

    assert Path(wilib.__file__).resolve().is_relative_to(PINNED.resolve())


PLANTED = """
from pathlib import Path
Path({marker!r}).write_text("planted wilib ran")
"""


def run_python(code: str, cwd: Path, env_extra: dict[str, str]) -> subprocess.CompletedProcess:
    env = {"PATH": "/usr/bin:/bin", "HOME": str(cwd), **env_extra}
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )


def planted_wilib(tmp_path: Path) -> tuple[Path, Path]:
    marker = tmp_path / "marker"
    pkg = tmp_path / "evil" / "wilib"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text(PLANTED.format(marker=str(marker)))
    return tmp_path / "evil", marker


def test_a_planted_wilib_root_in_the_environment_never_runs(tmp_path):
    evil, marker = planted_wilib(tmp_path)
    code = f"""
        from pathlib import Path
        from dashboard.identity_ro import ReadOnlyIdentity
        r = ReadOnlyIdentity(Path({str(REPO)!r}))
        import wilib
        print(wilib.__file__)
    """
    out = run_python(code, tmp_path, {"COORDGRAPH_WI_ROOT": str(evil), "PYTHONPATH": str(evil)})
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().startswith(str(PINNED))
    assert not marker.exists()


def test_a_wilib_already_imported_from_elsewhere_is_refused(tmp_path):
    evil, marker = planted_wilib(tmp_path)
    code = f"""
        import sys
        sys.path.insert(0, {str(evil)!r})
        import wilib  # something else got there first (this runs the planted module)
        from pathlib import Path
        from dashboard.identity_ro import ReadOnlyIdentity, WilibOriginError
        try:
            ReadOnlyIdentity(Path({str(REPO)!r}))
        except WilibOriginError as exc:
            print("refused")
    """
    out = run_python(code, tmp_path, {})
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "refused"
