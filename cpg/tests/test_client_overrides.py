"""P3 T6 (``docs/plans/connected-code-graph-p3-test-map-rework.md`` §2.5): ``CCG_MANIFEST``, ``CCG_WORK_ROOT``, ``CCG_REPO_ROOT`` and the CLI flags, offline.

A gate with the three set builds its bundles, preview records and single-flight lock under its own work root, reads its manifest copy (repoIds, preview cap, repository paths)
and its own checkouts, and a coverage file outside a checkout stays refused. Unset behaves as before.

    cd cpg && .venv/bin/python -m pytest tests/test_client_overrides.py
"""
from __future__ import annotations

import fcntl
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_clients import SYSTEM, write_credentials
from test_manifest import good, write

from ccg import atrest, previews
from ccg import refresh as refresh_mod
from clients import common
from clients.cli import main as cli
from clients.common import BadRequest, Client, PreviewFailed, RefreshRunning

from test_preview_lifecycle import Builder, Store


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A manifest copy three directories deep (so ``manifest.parent.parent.parent`` is NOT the repo root), a separate repo root, a private work root, and a decoy live work root."""
    doc = good()
    doc["repos"][0]["path"] = "sub/x"
    doc["repos"][0]["policy"]["previewCap"] = 7
    mdir = tmp_path / "a" / "b" / "c"
    mdir.mkdir(parents=True)
    manifest = write(mdir, doc)
    repo_root = tmp_path / "checkouts"
    (repo_root / "sub" / "x").mkdir(parents=True)
    work = tmp_path / "gate-work"
    work.mkdir(mode=0o700)
    os.chmod(work, 0o700)
    live = tmp_path / "live" / ".ccg-work"                          # what the defaults would write to: must stay empty
    live.mkdir(parents=True)
    monkeypatch.setattr(atrest, "WORK_ROOT", live)
    for var in (common.ENV_MANIFEST, common.ENV_WORK_ROOT, common.ENV_REPO_ROOT):
        monkeypatch.delenv(var, raising=False)
    write_credentials()
    return SimpleNamespace(manifest=manifest, repo_root=repo_root, work=work, live=live, tmp=tmp_path, env={
        common.ENV_MANIFEST: str(manifest), common.ENV_REPO_ROOT: str(repo_root), common.ENV_WORK_ROOT: str(work)})


def connect(*a, **k):
    return SimpleNamespace(connection=Store())


# --------------------------------------------------------------------------------------------------- resolution of the three

def test_unset_overrides_are_the_defaults():
    assert common.manifest_path({}) == common.DEFAULT_MANIFEST
    assert common.work_root_path({}) == atrest.WORK_ROOT
    assert common.repo_root_path({}) == common.MONOREPO_ROOT == refresh_mod.CPG.parent


@pytest.mark.parametrize("var, fn", [(common.ENV_MANIFEST, common.manifest_path), (common.ENV_WORK_ROOT, common.work_root_path), (common.ENV_REPO_ROOT, common.repo_root_path)])
@pytest.mark.parametrize("empty", ["", "  "])
def test_a_set_but_empty_override_is_refused_naming_the_variable_never_the_default(var, fn, empty):
    with pytest.raises(BadRequest, match=var):
        fn({var: empty})


@pytest.mark.parametrize("var", [common.ENV_MANIFEST, common.ENV_WORK_ROOT, common.ENV_REPO_ROOT])
def test_the_client_refuses_an_empty_override_in_the_environment(world, var):
    with pytest.raises(BadRequest, match=var):
        Client(SYSTEM, host="127.0.0.1", port=16399, env={**world.env, var: ""})


@pytest.mark.parametrize("flag, var", [("--manifest", common.ENV_MANIFEST), ("--work-root", common.ENV_WORK_ROOT), ("--repo-root", common.ENV_REPO_ROOT)])
def test_the_cli_with_an_empty_flag_exits_bad_request_naming_the_variable(world, flag, var):
    err = io.StringIO()
    code = cli.main(["--system", SYSTEM, flag, "", "raw", "--cypher", "RETURN 1"], stdout=io.StringIO(), stderr=err)
    assert code == cli.EXIT_ERROR and json.loads(err.getvalue())["error"]["code"] == "bad-request" and var in err.getvalue()
    assert list(world.live.iterdir()) == []


def test_a_repo_root_that_is_not_a_directory_is_refused(tmp_path):
    with pytest.raises(BadRequest, match="CCG_REPO_ROOT"):
        common.repo_root_path({common.ENV_REPO_ROOT: str(tmp_path / "nope")})


def test_a_work_root_not_named_ccg_work_is_refused_unless_it_is_mode_0700(tmp_path):
    d = tmp_path / "w"
    d.mkdir()
    os.chmod(d, 0o755)
    with pytest.raises(BadRequest, match="CCG_WORK_ROOT"):
        common.work_root_path({common.ENV_WORK_ROOT: str(d)})
    os.chmod(d, 0o750)
    with pytest.raises(BadRequest, match="CCG_WORK_ROOT"):
        common.work_root_path({common.ENV_WORK_ROOT: str(d)})
    os.chmod(d, 0o700)
    assert common.work_root_path({common.ENV_WORK_ROOT: str(d)}) == d
    with pytest.raises(BadRequest, match="CCG_WORK_ROOT"):                            # absent: nothing private to use
        common.work_root_path({common.ENV_WORK_ROOT: str(tmp_path / "absent")})
    link = tmp_path / "link"
    link.symlink_to(d)
    with pytest.raises(BadRequest, match="CCG_WORK_ROOT"):                            # a link to a private directory is not one
        common.work_root_path({common.ENV_WORK_ROOT: str(link)})


def test_a_work_root_named_ccg_work_is_accepted_as_the_default_is(tmp_path):
    d = tmp_path / ".ccg-work"
    d.mkdir()
    os.chmod(d, 0o755)
    assert common.work_root_path({common.ENV_WORK_ROOT: str(d)}) == d
    assert common.work_root_path({common.ENV_WORK_ROOT: str(tmp_path / "x" / ".ccg-work")}) == tmp_path / "x" / ".ccg-work"


def test_the_client_refuses_a_bad_work_root_from_the_environment(world):
    os.chmod(world.work, 0o755)
    with pytest.raises(BadRequest, match="CCG_WORK_ROOT"):
        Client(SYSTEM, host="127.0.0.1", port=16399, env=world.env)


# --------------------------------------------------------------------------------------------------- manifest copy and repo root

def test_a_change_anchor_resolves_under_the_stated_repo_root_not_the_manifests_location(world):
    c = Client(SYSTEM, host="127.0.0.1", port=16399, env=world.env)
    assert c._repo_paths("shop-front") == world.repo_root / "sub" / "x"
    assert c._repo_paths("shop-front") != world.manifest.parent.parent.parent / "sub" / "x"
    with pytest.raises(KeyError):
        c._repo_paths("elsewhere")


def test_without_a_repo_root_the_default_is_the_monorepo_root_even_for_a_manifest_copy(world):
    env = {common.ENV_MANIFEST: str(world.manifest)}
    c = Client(SYSTEM, host="127.0.0.1", port=16399, env=env)
    assert c._repo_paths("shop-front") == refresh_mod.CPG.parent / "sub" / "x"


def test_the_repo_path_helper_alone_never_derives_the_root_from_the_manifest_location(world):
    assert common._manifest_repo_path("shop-front", world.manifest) == common.MONOREPO_ROOT / "sub" / "x"
    assert common._manifest_repo_path("shop-front", world.manifest, world.repo_root) == world.repo_root / "sub" / "x"


def test_the_client_takes_the_preview_cap_from_the_manifest_copy_given_by_env(world):
    assert Client(SYSTEM, host="127.0.0.1", port=16399, env=world.env)._previews.cap == 7


def test_resolve_system_system_repos_and_cap_read_the_manifest_copy(world, monkeypatch):
    monkeypatch.setattr(common, "DEFAULT_MANIFEST", world.tmp / "default-not-there.yaml")        # the default would be unusable: any read of it fails the assertions
    monkeypatch.setenv(common.ENV_MANIFEST, str(world.manifest))
    assert common.resolve_system(None) == SYSTEM
    assert common.system_repos(SYSTEM) == ("shop-front",)
    assert common.system_preview_cap(SYSTEM) == 7
    c = Client(host="127.0.0.1", port=16399)                                   # system, cap and paths all from the copy
    assert c.system == SYSTEM and c._previews.cap == 7 and c._repo_paths("shop-front") == refresh_mod.CPG.parent / "sub" / "x"


def test_the_default_front_is_built_over_the_manifest_copys_repos(world, monkeypatch):
    seen = {}
    import ccg.front as front_mod
    monkeypatch.setattr(front_mod, "Front", lambda repos, *a, **k: seen.setdefault("repos", repos))
    Client(SYSTEM, host="127.0.0.1", port=16399, env=world.env)._default_front()
    assert seen["repos"] == ("shop-front",)


# --------------------------------------------------------------------------------------------------- refresh

def test_refresh_passes_all_three_overrides_to_the_refresh(world, monkeypatch):
    got = {}

    def fake(system, scope=None, override=None, **kw):
        got.update(kw)
        return refresh_mod.RefreshReport(system, snapshot_id="s1")

    monkeypatch.setattr(refresh_mod, "refresh", fake)
    Client(SYSTEM, host="127.0.0.1", port=16399, env=world.env, connect=connect).refresh()
    assert (got["manifest"], got["repo_root"], got["work_root"]) == (world.manifest, world.repo_root, world.work)


def test_refresh_staleness_check_reads_the_same_manifest_and_repo_root(world, monkeypatch):
    got = {}

    def check(system, threshold, **kw):
        got.update(kw)
        return SimpleNamespace(stale=False, behind={}, lines=lambda: [])

    monkeypatch.setattr(refresh_mod, "check_stale", check)
    Client(SYSTEM, host="127.0.0.1", port=16399, env=world.env, connect=connect).refresh(if_stale=1)
    assert (got["manifest"], got["repo_root"]) == (world.manifest, world.repo_root)


def test_refresh_takes_the_lock_under_the_given_work_root_only(world):
    lock = world.work / refresh_mod.lock_name(SYSTEM)
    held = os.open(lock, os.O_RDWR | os.O_CREAT, 0o600)
    fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        c = Client(SYSTEM, host="127.0.0.1", port=16399, env=world.env, connect=connect)
        with pytest.raises(RefreshRunning):                                    # the real refresh found the lock where the override says
            c.refresh()
    finally:
        os.close(held)
    assert list(world.live.iterdir()) == []                                    # nothing in the live work root: no lock, no bundle


def test_refresh_with_defaults_still_locks_the_default_work_root(world, monkeypatch):
    Client(SYSTEM, host="127.0.0.1", port=16399, env={common.ENV_MANIFEST: str(world.manifest), common.ENV_REPO_ROOT: str(world.repo_root)}, connect=connect)
    lock = world.live / refresh_mod.lock_name(SYSTEM)
    held = os.open(lock, os.O_RDWR | os.O_CREAT, 0o600)
    fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        c = Client(SYSTEM, host="127.0.0.1", port=16399, env={common.ENV_MANIFEST: str(world.manifest), common.ENV_REPO_ROOT: str(world.repo_root)}, connect=connect)
        with pytest.raises(RefreshRunning):
            c.refresh()
    finally:
        os.close(held)


# --------------------------------------------------------------------------------------------------- preview

def test_preview_create_passes_all_three_and_records_under_the_work_root(world):
    store = Store()
    seen = {}

    class Spy(Builder):
        def __call__(self, system, change, **kw):
            seen.update(kw)
            return super().__call__(system, change, store=kw["store"], work_root=kw["work_root"], on_id=kw["on_id"])

    c = Client(SYSTEM, host="127.0.0.1", port=16399, env=world.env, connect=lambda *a, **k: SimpleNamespace(connection=store), preview_builder=Spy(store))
    out = c.preview_create({"repo": "shop-front", "base": "b0", "head": "h1"})
    assert (seen["manifest"], seen["repo_root"], seen["work_root"]) == (world.manifest, world.repo_root, world.work)
    assert previews.area(world.work, out["overlay"]).is_dir() and world.work in c._previews.path.parents
    assert list(world.live.iterdir()) == []


def test_a_preview_over_a_symlinked_coverage_file_outside_the_checkout_is_refused_under_the_overrides(world):
    doc = good()
    doc["repos"][0]["path"] = "sub/x"
    doc["repos"][0]["coverage"] = {"report": "c.json", "sidecar": "s.json"}
    manifest = write(world.tmp, doc, name="cov.yaml")
    outside = world.tmp / "outside.json"
    outside.write_text("{}")
    checkout = world.repo_root / "sub" / "x"
    (checkout / "c.json").symlink_to(outside)
    (checkout / "s.json").symlink_to(outside)
    env = {**world.env, common.ENV_MANIFEST: str(manifest)}
    c = Client(SYSTEM, host="127.0.0.1", port=16399, env=env, connect=connect)
    with pytest.raises(PreviewFailed, match="outside the checkout"):
        c.preview_create({"repo": "shop-front", "base": "b0", "head": "h1"})
    assert list(world.live.iterdir()) == []


# --------------------------------------------------------------------------------------------------- the CLI flags

def test_the_cli_flags_are_the_same_overrides_and_win_over_the_environment(world, monkeypatch):
    monkeypatch.setenv(common.ENV_MANIFEST, str(world.tmp / "wrong.yaml"))
    built = []

    class Spy:
        def __init__(self, system, env=None):
            built.append(env)
            raise BadRequest("stop")

    monkeypatch.setattr(cli, "Client", Spy)
    cli.main(["--manifest", str(world.manifest), "--work-root", str(world.work), "--repo-root", str(world.repo_root), "raw", "--cypher", "RETURN 1"],
             stdout=io.StringIO(), stderr=io.StringIO())
    (env,) = built
    assert (env[common.ENV_MANIFEST], env[common.ENV_WORK_ROOT], env[common.ENV_REPO_ROOT]) == tuple(map(str, (world.manifest, world.work, world.repo_root)))


def test_the_cli_flags_build_a_real_client_that_refuses_a_group_readable_work_root(world, monkeypatch):
    os.chmod(world.work, 0o750)
    err = io.StringIO()
    code = cli.main(["--system", SYSTEM, "--work-root", str(world.work), "raw", "--cypher", "RETURN 1"], stdout=io.StringIO(), stderr=err)
    assert code == cli.EXIT_ERROR and json.loads(err.getvalue())["error"]["code"] == "bad-request" and "CCG_WORK_ROOT" in err.getvalue()
