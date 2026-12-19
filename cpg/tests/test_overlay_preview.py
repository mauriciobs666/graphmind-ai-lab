"""B3b: the preview build (``ccg.overlay.build_preview``): both sides of a change assembled in full, reusing a stored bundle only when its
``builtTree`` is the unit's tree at that side's commit, the head side loaded into ``ccg_<s>__ov_<id>`` with the stamp.

``docs/plans/connected-code-graph-p3.md`` §3.2. Three real git repositories in ``tmp_path``, real host-unit builds (shell, config, markdown),
a fake store. Nothing here touches a real store, credentials directory or this repository's git."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest
from loader_helpers import FakeStore
from test_refresh import ENV, FILES, SYSTEM, World, commit, git, make_target, uid

from ccg import ids, overlay, previews, sysname
from ccg import refresh as RF
from ccg import build as B
from ccg.change import ChangeError
from ccg.gitscratch import PatchDoesNotApply

REPOS = ("r1", "r2", "r3")
BUILT_AT = "2027-02-01T00:00:00Z"
RUN = "#!/bin/sh\necho hi\n"
RUN2 = "#!/bin/sh\necho changed\n"
APP = "name: app\nport: 8080\n"
APP2 = "name: app\nport: 8081\n"
NOTE = "# Note\n\nplain text\n"
NOTE2 = "# Note\n\nsecond text\n"


class ExpStore(FakeStore):
    def expire(self, key, seconds):
        self.calls.append(("expire", key, seconds))


class Spy:
    """A ``build`` stub that records ``(unitId, commit)`` and runs the real ``build_unit``; ``fail`` names units that fail."""

    def __init__(self, fail=None):
        self.seen, self.fail = [], dict(fail or {})

    def __call__(self, unit, repo, commit, system, ctx):
        self.seen.append((unit.unitId, commit))
        if unit.unitId in self.fail:
            return B.BundleResult(unit, commit, False, fail_reason=self.fail[unit.unitId])
        return B.build_unit(unit, repo, commit, system, ctx)

    def ids(self):
        return sorted(u for u, _ in self.seen)


@pytest.fixture
def world(tmp_path):
    return World(tmp_path, repos=REPOS)


def live_refresh(world):
    """The live store at C0: every repository's first commit built and swapped."""
    target, _ = make_target()
    RF.refresh(SYSTEM, **world.kw(target))
    return git(world.repo("r2"), "rev-parse", "HEAD")


def kw(world, **extra):
    return dict(store=ExpStore(), manifest=world.manifest, repo_root=world.root, work_root=world.work, keys_root=world.keys,
                audit_dir=world.audit, built_at=BUILT_AT, ttl_s=3600, **extra)


def two_commits(world, live=True):
    """r2: C1 edits ``bin/run.sh``; C2 edits ``conf/app.yaml``. Returns ``(c0, c1, c2)``; ``live`` first refreshes the live store at C0."""
    c0 = live_refresh(world) if live else git(world.repo("r2"), "rev-parse", "HEAD")
    c1 = commit(world.repo("r2"), {"bin/run.sh": RUN2}, "c1")
    c2 = commit(world.repo("r2"), {"conf/app.yaml": APP2}, "c2")
    return c0, c1, c2


def bundle_files(work):
    return sorted(p.name for p in (work / "bundles").rglob("*") if p.is_file())


def unit_row(rows, unit_id):
    return next(u for u in rows.nodes["Unit"] if u["unitId"] == unit_id)


# ---------------------------------------------------------------------------------------------- both sides coherent

def test_both_sides_are_built_at_their_own_commit_when_the_live_snapshot_is_at_neither(world):
    c0, c1, c2 = two_commits(world)
    spy = Spy()
    res = overlay.build_preview(SYSTEM, overlay.Change("r2", c1, head=c2), build=spy, **kw(world))
    run, app, note = uid("bin/run.sh", "shell", "r2"), uid("conf/app.yaml", "config", "r2"), uid("docs/note.md", "markdown", "r2")
    for side, run_at, app_at in ((res.base, c1, c0), (res.head, c1, c2)):
        assert unit_row(side.rows, run)["builtCommit"] == run_at
        assert unit_row(side.rows, app)["builtCommit"] == app_at
        assert unit_row(side.rows, note)["builtCommit"] == c0           # untouched since C0: the live bundle's tree is the side's tree
    assert sorted(spy.seen) == sorted([(run, c1), (app, c2)])           # nothing else was built: not the other repositories, not the untouched units
    assert res.changed_units == [app]
    assert len(res.base.rows.nodes["Unit"]) == len(res.head.rows.nodes["Unit"]) == 9
    assert {u["buildStatus"] for u in res.head.rows.nodes["Unit"]} == {"fresh"}


def test_the_head_side_reuses_what_the_base_side_built_and_a_repeat_builds_nothing(world):
    c0, c1, c2 = two_commits(world)
    first = Spy()
    a = overlay.build_preview(SYSTEM, overlay.Change("r2", c1, head=c2), build=first, **kw(world))
    assert len(first.seen) == 2 and a.base.built == [uid("bin/run.sh", "shell", "r2")] and a.head.built == [uid("conf/app.yaml", "config", "r2")]
    assert len(a.head.reused) == 8 and len(a.base.reused) == 8
    again = Spy()
    b = overlay.build_preview(SYSTEM, overlay.Change("r2", c1, head=c2), build=again, **kw(world))
    assert again.seen == [] and b.overlay_id == a.overlay_id


def test_a_bundle_whose_tree_is_not_the_sides_is_never_reused_even_for_the_newest_stored_one(world):
    c0, c1, c2 = two_commits(world)
    spy = Spy()
    overlay.build_preview(SYSTEM, overlay.Change("r2", c0, head=c1), build=spy, **kw(world))
    assert spy.seen == [(uid("bin/run.sh", "shell", "r2"), c1)]         # base C0 is the live one: reused; head C1 differs only in run.sh


def test_a_preview_never_writes_the_live_bundle_store_or_the_live_key(world):
    c0, c1, c2 = two_commits(world)
    before = bundle_files(world.work)
    store = ExpStore()
    overlay.build_preview(SYSTEM, overlay.Change("r2", c1, head=c2), **{**kw(world), "store": store})
    live = [c for c in store.calls if len(c) > 1 and c[1] == sysname.live_key(SYSTEM)]
    assert live == [] and not store.ops("rename")
    assert bundle_files(world.work) == before                           # the live store is read, never written: the preview builds into its own area
    assert any((world.work / "previews").rglob("*.jsonl")) or any((world.work / "previews").rglob("*"))


def test_the_other_repositories_are_built_at_their_local_heads_on_both_sides(world):
    live_refresh(world)
    h1, h3 = git(world.repo("r1"), "rev-parse", "HEAD"), git(world.repo("r3"), "rev-parse", "HEAD")
    c1 = commit(world.repo("r2"), {"bin/run.sh": RUN2}, "c1")
    c0 = git(world.repo("r2"), "rev-parse", "HEAD~1")
    h1b = commit(world.repo("r1"), {"bin/run.sh": "#!/bin/sh\necho moved\n"}, "r1 moved")      # live is behind r1's head too
    res = overlay.build_preview(SYSTEM, overlay.Change("r2", c0, head=c1), **kw(world))
    r1_run = uid("bin/run.sh", "shell", "r1")
    assert unit_row(res.base.rows, r1_run)["builtCommit"] == unit_row(res.head.rows, r1_run)["builtCommit"] == h1b
    assert h1b not in (h1, h3) and res.changed_units == [uid("bin/run.sh", "shell", "r2")]


# ---------------------------------------------------------------------------------------------- the patch

def raw_diff(repo, a, b):
    return subprocess.run(["git", "-C", str(repo), "diff", "--no-color", a, b], check=True, capture_output=True, env=ENV).stdout


def tree_files(repo):
    return sorted(str(p.relative_to(repo)) for p in Path(repo).rglob("*") if p.is_file())


def test_a_patch_head_is_a_scratch_commit_the_source_never_sees(world):
    c0, c1, c2 = two_commits(world)
    patch = raw_diff(world.repo("r2"), c1, c2)
    repo = world.repo("r2")
    before, head_ref = tree_files(repo), git(repo, "rev-parse", "HEAD")
    res = overlay.build_preview(SYSTEM, overlay.Change("r2", c1, patch=patch), **kw(world))
    app = uid("conf/app.yaml", "config", "r2")
    built = unit_row(res.head.rows, app)["builtCommit"]
    assert built not in (c0, c1, c2) and res.changed_units == [app]
    assert unit_row(res.head.rows, app)["builtTree"] == unit_row(overlay.build_preview(
        SYSTEM, overlay.Change("r2", c1, head=c2), **kw(world)).head.rows, app)["builtTree"]
    assert tree_files(repo) == before and git(repo, "rev-parse", "HEAD") == head_ref
    assert subprocess.run(["git", "-C", str(repo), "cat-file", "-e", built], env=ENV).returncode != 0      # the scratch commit is not in the source
    assert list((world.work / "previews").glob("*/scratch*")) == [] and not list((world.work / "previews").glob("tmp*"))


def test_a_patch_and_the_commit_it_equals_make_the_same_overlay_id(world):
    c0, c1, c2 = two_commits(world)
    a = overlay.build_preview(SYSTEM, overlay.Change("r2", c1, patch=raw_diff(world.repo("r2"), c1, c2)), **kw(world))
    b = overlay.build_preview(SYSTEM, overlay.Change("r2", c1, head=c2), **kw(world))
    assert a.overlay_id == b.overlay_id and a.key == sysname.overlay_key(SYSTEM, a.overlay_id)


def test_a_patch_that_does_not_apply_loads_nothing_and_leaves_no_scratch(world):
    c0, c1, c2 = two_commits(world)
    store = ExpStore()
    bad = raw_diff(world.repo("r2"), c0, c1).replace(b"echo hi", b"echo nope")
    with pytest.raises(PatchDoesNotApply):
        overlay.build_preview(SYSTEM, overlay.Change("r2", c0, patch=bad), **{**kw(world), "store": store})
    assert store.calls == []
    assert not list((world.work / "previews").glob("*/*scratch*")) and not list((world.work / "previews").glob("tmp*"))


# ---------------------------------------------------------------------------------------------- the overlay, its id and its stamp

def test_the_head_side_is_loaded_into_one_overlay_key_with_the_stamp_and_an_expiry(world):
    c0, c1, c2 = two_commits(world)
    store = ExpStore()
    res = overlay.build_preview(SYSTEM, overlay.Change("r2", c1, head=c2), **{**kw(world), "store": store})
    key = sysname.overlay_key(SYSTEM, res.overlay_id)
    assert res.key == key and res.load.build_key == key and len(res.overlay_id) == 32
    base_key = sysname.overlay_key(SYSTEM, previews.base_id(res.overlay_id))
    assert res.base_key == base_key and base_key != key
    assert {c[1] for c in store.calls if len(c) > 1 and isinstance(c[1], str)} == {key, base_key}       # the head graph and its base companion, nothing else
    assert sorted(store.ops("expire")) == sorted([("expire", key, 3600), ("expire", base_key, 3600)] * 2)
    assert [c for c in store.calls if c[0] == "expire"][-2:] == [("expire", base_key, 3600), ("expire", key, 3600)]      # both set again at the end, from one instant
    snap = store.queries()[-1][3]["props"]
    assert snap["overlayId"] == res.overlay_id and snap["overlayBuiltAt"] == BUILT_AT
    assert snap["overlayBaseSnapshotId"] == res.base.rows.snapshot["snapshotId"] != snap["snapshotId"]
    assert snap["overlayChangedUnits"] == [uid("conf/app.yaml", "config", "r2")] == res.changed_units
    assert snap["snapshotId"] == res.head.rows.snapshot["snapshotId"] and "overlay" not in res.base.rows.snapshot


def test_the_overlay_id_is_made_of_the_trees_of_both_sides(world):
    c0, c1, c2 = two_commits(world)
    t = lambda c: git(world.repo("r2"), "rev-parse", f"{c}^{{tree}}")                       # noqa: E731
    others = [git(world.repo(r), "rev-parse", "HEAD^{tree}") for r in ("r1", "r3")]
    res = overlay.build_preview(SYSTEM, overlay.Change("r2", c1, head=c2), **kw(world))
    want = ids.tuple_id(["overlay", SYSTEM, "r1", others[0], others[0], "r2", t(c1), t(c2), "r3", others[1], others[1]])
    assert res.overlay_id == want
    other = overlay.build_preview(SYSTEM, overlay.Change("r2", c0, head=c2), **kw(world))
    assert other.overlay_id != res.overlay_id


# ---------------------------------------------------------------------------------------------- failures and refusals

def test_a_unit_that_fails_to_build_in_the_preview_keeps_its_last_good_bundle_and_says_so(world):
    c0, c1, c2 = two_commits(world)
    app = uid("conf/app.yaml", "config", "r2")
    res = overlay.build_preview(SYSTEM, overlay.Change("r2", c1, head=c2), build=Spy({app: "extract:failed"}), **kw(world))
    row = unit_row(res.head.rows, app)
    assert row["buildStatus"] == "stale-kept" and row["builtCommit"] == c0 and row["failReason"] == "extract:failed"
    assert [u.unit_id for u in res.head.report.stale_kept] == [app]


def test_a_unit_that_fails_with_no_last_good_bundle_is_not_mapped(world):
    c0, c1, c2 = two_commits(world)
    added = commit(world.repo("r2"), {"bin/new.sh": "#!/bin/sh\necho new\n"}, "c3")
    new = uid("bin/new.sh", "shell", "r2")
    res = overlay.build_preview(SYSTEM, overlay.Change("r2", c2, head=added), build=Spy({new: "extract:failed"}), **kw(world))
    assert unit_row(res.head.rows, new)["buildStatus"] == "not-mapped"
    assert new not in {u["unitId"] for u in res.base.rows.nodes["Unit"]} and new in res.changed_units


def test_added_and_deleted_units_are_changed_units_and_each_side_has_its_own(world):
    c0, c1, c2 = two_commits(world)
    c3 = commit(world.repo("r2"), {"bin/new.sh": "#!/bin/sh\necho new\n", "docs/note.md": None}, "c3")
    res = overlay.build_preview(SYSTEM, overlay.Change("r2", c2, head=c3), **kw(world))
    new, note = uid("bin/new.sh", "shell", "r2"), uid("docs/note.md", "markdown", "r2")
    assert res.changed_units == sorted([new, note])
    assert note in {u["unitId"] for u in res.base.rows.nodes["Unit"]} - {u["unitId"] for u in res.head.rows.nodes["Unit"]}


def test_a_change_must_name_exactly_one_of_head_and_patch_a_repository_of_the_manifest_and_a_commit_of_it(world):
    c0, c1, c2 = two_commits(world)
    store = ExpStore()
    k = {**kw(world), "store": store}
    with pytest.raises(overlay.PreviewError):
        overlay.build_preview(SYSTEM, overlay.Change("r2", c1), **k)
    with pytest.raises(overlay.PreviewError):
        overlay.build_preview(SYSTEM, overlay.Change("r2", c1, head=c2, patch=b"x"), **k)
    with pytest.raises(overlay.PreviewError):
        overlay.build_preview(SYSTEM, overlay.Change("nope", c1, head=c2), **k)
    with pytest.raises(ChangeError):
        overlay.build_preview(SYSTEM, overlay.Change("r2", "0" * 40, head=c2), **k)
    with pytest.raises(ChangeError):
        overlay.build_preview(SYSTEM, overlay.Change("r2", "--upload-pack=x", head=c2), **k)
    with pytest.raises(overlay.PreviewError):
        overlay.build_preview("other", overlay.Change("r2", c1, head=c2), **k)
    assert store.calls == []


def test_a_load_failure_after_the_build_still_removes_the_scratch_directory(world):
    from loader_helpers import fail_at
    c0, c1, c2 = two_commits(world)
    store = ExpStore(fail_on=fail_at(30))
    with pytest.raises(Exception):
        overlay.build_preview(SYSTEM, overlay.Change("r2", c1, patch=raw_diff(world.repo("r2"), c1, c2)), **{**kw(world), "store": store})
    assert not list((world.work / "previews").glob("*/*scratch*")) and not list((world.work / "previews").glob("tmp*"))
    assert store.ops("delete")


# ---------------------------------------------------------------------------------------------- B6 B-1: the base side is persisted beside the head

def test_the_base_side_is_loaded_into_a_companion_overlay_key_so_the_engine_can_read_deleted_symbols(world):
    c0, c1, c2 = two_commits(world)
    store = ExpStore()
    res = overlay.build_preview(SYSTEM, overlay.Change("r2", c1, head=c2), **{**kw(world), "store": store})
    base_key = sysname.overlay_key(SYSTEM, previews.base_id(res.overlay_id))
    loads = [c for c in store.calls if len(c) > 1 and c[1] == base_key]
    assert loads, "nothing was written to the base companion key"
    base_snapshot = next(q for q in store.queries() if q[1] == base_key and q[3] and "props" in q[3])[3]["props"]
    assert base_snapshot["snapshotId"] == res.base.rows.snapshot["snapshotId"] != res.head.rows.snapshot["snapshotId"]
    assert base_snapshot["overlayId"] == previews.base_id(res.overlay_id)
    assert store.queries()[-1][3]["props"]["overlayId"] == res.overlay_id                  # the head is loaded last: a half-built preview has no head key


def test_a_head_load_failure_removes_the_base_companion_too(world):
    from loader_helpers import fail_at
    c0, c1, c2 = two_commits(world)
    probe = ExpStore()
    ok = overlay.build_preview(SYSTEM, overlay.Change("r2", c1, head=c2), **{**kw(world), "store": probe})
    base_queries = len([c for c in probe.calls if c[0] == "query" and c[1] == ok.base_key])
    store = ExpStore(fail_on=fail_at(base_queries + 2))                                  # the second query of the head's load
    with pytest.raises(Exception):
        overlay.build_preview(SYSTEM, overlay.Change("r2", c1, head=c2), **{**kw(world), "store": store})
    last_write = max(i for i, c in enumerate(store.calls) if c[0] == "query" and c[1] == ok.base_key)
    assert any(c[:2] == ("delete", ok.base_key) for c in store.calls[last_write + 1:]), "the base companion outlived the failed preview"


# ---------------------------------------------------------------------------------------------- the delta (D1)

def _cp(kind, key):
    return ids.contract_point_id(kind, key)


def plant(monkeypatch, *, base_provides=True, head_provides=False):
    """Wrap the real side builder: the base side gains a provider of ``POST /orders`` and the head side a consumer of it (and a provider when asked)."""
    real, calls = overlay._build_side, []
    point = {"cpId": _cp("http", "POST /orders"), "kind": "http", "key": "POST /orders", "keyNorm": "POST /orders"}

    def wrapped(*a, **k):
        side = real(*a, **k)
        calls.append(side)
        first = len(calls) == 1
        side.rows.nodes.setdefault("ContractPoint", []).append(dict(point))
        side.rows.nodes.setdefault("CallSite", []).append({"callSiteId": "site-x"})
        provides = base_provides if first else head_provides
        if provides:
            side.rows.edges.setdefault(("Symbol", "PROVIDES", "ContractPoint"), []).append({"s": "sym-x", "t": point["cpId"]})
        if not first:
            side.rows.edges.setdefault(("CallSite", "CONSUMES", "ContractPoint"), []).append({"s": "site-x", "t": point["cpId"], "p": {"status": "confirmed", "reason": "key-match"}})
        return side

    monkeypatch.setattr(overlay, "_build_side", wrapped)


def loaded(store, key):
    return [c for c in store.queries() if c[1] == key]



def test_a_preview_that_removes_a_contract_point_loads_it_into_the_head_overlay_only(world, monkeypatch):
    c0, c1, c2 = two_commits(world)
    plant(monkeypatch)
    store = ExpStore()
    res = overlay.build_preview(SYSTEM, overlay.Change("r2", c1, head=c2), **{**kw(world), "store": store})
    head, base = loaded(store, res.key), loaded(store, res.base_key)
    node = [c for c in head if c[2] == "UNWIND $rows AS r CREATE (n:RemovedPoint) SET n = r"]
    assert len(node) == 1 and [(r["kind"], r["key"]) for r in node[0][3]["rows"]] == [("http", "POST /orders")]
    edge = [c for c in head if "[e:WAS_CONSUMED_BY]" in c[2]]
    assert len(edge) == 1 and [(r["t"], r["p"]["access"]) for r in edge[0][3]["rows"]] == [("site-x", "CONSUMES")]
    assert not [c for c in base if "RemovedPoint" in c[2] or "WAS_CONSUMED_BY" in c[2]]      # the base companion holds none


def test_a_preview_that_removes_nothing_holds_no_delta_label_and_no_delta_edge(world, monkeypatch):
    c0, c1, c2 = two_commits(world)
    plant(monkeypatch, head_provides=True)                       # provided on both sides: nothing removed
    store = ExpStore()
    overlay.build_preview(SYSTEM, overlay.Change("r2", c1, head=c2), **{**kw(world), "store": store})
    assert not [c for c in store.queries() if "RemovedPoint" in c[2] or "WAS_CONSUMED_BY" in c[2]]


def test_a_preview_whose_base_had_no_provider_either_holds_no_delta(world, monkeypatch):
    c0, c1, c2 = two_commits(world)
    plant(monkeypatch, base_provides=False)                      # the consumer was dangling in base: pre-existing, not a removal
    store = ExpStore()
    overlay.build_preview(SYSTEM, overlay.Change("r2", c1, head=c2), **{**kw(world), "store": store})
    assert not [c for c in store.queries() if "RemovedPoint" in c[2]]


def test_the_in_memory_base_rows_stay_free_of_delta_rows(world, monkeypatch):
    c0, c1, c2 = two_commits(world)
    plant(monkeypatch)
    res = overlay.build_preview(SYSTEM, overlay.Change("r2", c1, head=c2), **kw(world))
    assert "RemovedPoint" in res.head.rows.nodes and "RemovedPoint" not in res.base.rows.nodes
