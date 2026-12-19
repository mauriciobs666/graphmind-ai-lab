"""The preview build (C-1001 P3 B3b): both sides of one change assembled in full, the head side loaded into ``ccg_<s>__ov_<id>``.

``docs/plans/connected-code-graph-p3.md`` §3.2 (With preview, Lifecycle, Stamp). A change is ``Change(repo_id, base, head=<commit>)`` or
``Change(repo_id, base, patch=<bytes>)``. The live snapshot is not an input: each side is assembled from its own commits, so the answer is coherent when the
live graph is at neither of them.

* **Sides.** The changed repository is at ``base`` on the base side and at ``head`` on the head side (a patch becomes a commit of a private bare copy,
  ``ccg.gitscratch``); every other repository is at its local ``HEAD`` on both. Units are discovered from each side's commits, never a work tree.
* **Reuse.** A stored bundle (the live store, then this preview's own area) is reused only when its header's ``builtTree`` equals the unit's tree at the side's
  commit; every other unit is built. The base side builds first, so the head side reuses what it built. A unit whose build fails keeps the last good
  *live* bundle, ``stale-kept`` (the side's report says so), else is ``not-mapped``. Known limit: a markdown or config unit is matched by its own tree, so
  one whose output depends on another unit's change is reused as built (as a scoped refresh carries it).
* **Where bundles go.** Never the live bundle store (a refresh's ``stale-kept`` fallback reads it): ``<work>/previews/<id>/.ccg-work``, which the preview's
  drop (B4) removes. The scratch repository lives under ``<work>/previews/tmp*`` and is removed in every case.
* **Overlay.** The head rows load through ``loader.load_overlay`` into ``overlay_key(system, id)`` with ``EXPIRE`` set once; ``id`` is
  ``tuple_id(["overlay", system, repoId, baseTree, headTree, ...])`` over every repository (sorted), so one change names one key and a rebuild replaces it.
  The base side is loaded too, into the companion key ``overlay_key(system, previews.base_id(id))`` (the engine reads only graph keys: a deleted symbol and its old-side callers are there, first, so a head key implies a base key); the rows also stay in memory (``PreviewResult.base``) for the delta of ``docs/plans/connected-code-graph-p3.md`` §3.4: ``ccg.delta.attach`` writes the removed
  contract points and their old consumers into the head rows (``RemovedPoint`` nodes), so the head overlay graph holds them and neither the base overlay nor a live load does. The ``:Snapshot`` node
  carries the stamp as flat properties: ``overlayId``, ``overlayBaseSnapshotId`` (the base side's snapshot id), ``overlayChangedUnits`` (unit ids whose
  built tree differs between the sides, or that exist on one side only) and ``overlayBuiltAt``.

The module opens no connection and never writes the live key; the store is the caller's (``ccg.store.loader.Store``).
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Mapping, Sequence

from ccg import atrest, delta, gitsafe, ids, sysname
from ccg.build import CODE_KINDS, BuildContext, BundleResult
from ccg.change import resolve_commit
from ccg.gitscratch import scratch_commit
from ccg.manifest import Manifest, load_manifest
from ccg.previews import base_id as _base_id
from ccg.pipeline import FRESH, NOT_MAPPED, STALE_KEPT, Steps, assemble, check_coverage_files
from ccg.refresh import CPG, DEFAULT_MANIFEST, DEFAULT_PACKS, NEVER_BUILT, RefreshReport, _code_of, _gate, _rfc3339, _stored_builds
from ccg.sandbox_audit import default_audit_dir
from ccg.staleness import local_head
from ccg.store import loader
from ccg.units import Unit, discover_units

DEFAULT_TTL_S = 24 * 3600


class PreviewError(ValueError):
    """The change cannot be previewed (a malformed change, an unknown repository, another system's manifest). Value-free."""


class PreviewCurrent(Exception):
    """Raised by an ``on_id`` hook: the preview of this id is already built and current, so nothing is built or loaded."""


@dataclass(frozen=True)
class Change:
    """``repo_id`` is the changed repository; ``base`` a revision of it; exactly one of ``head`` (a revision) and ``patch`` (diff bytes applied to ``base``)."""
    repo_id: str
    base: str
    head: str | None = None
    patch: bytes | None = None


@dataclass
class SideResult:
    """One side, assembled. ``built`` and ``reused`` are unit ids; ``commits`` maps each ``repoId`` to the commit this side was read at."""
    commits: dict[str, str]
    rows: object
    report: RefreshReport
    built: list[str] = field(default_factory=list)
    reused: list[str] = field(default_factory=list)
    seconds: float = 0.0


@dataclass
class PreviewResult:
    overlay_id: str
    key: str
    base_key: str
    base: SideResult
    head: SideResult
    changed_units: list[str]
    load: loader.LoadReport
    seconds: dict[str, float] = field(default_factory=dict)


def _tree(repo: Path, commit: str, root: str) -> str | None:
    rev = f"{commit}^{{tree}}" if root == "." else f"{commit}:{root}"
    try:
        out = gitsafe.git(repo, "rev-parse", "--verify", "--end-of-options", rev, max_output=4096).decode().strip()
    except (OSError, gitsafe.GitError, subprocess.CalledProcessError):
        return None
    return out or None


def overlay_id(system: str, repos: Sequence[str], base_trees: Mapping[str, str], head_trees: Mapping[str, str]) -> str:
    """The id of one change: ``tuple_id(["overlay", system, repoId, baseTree, headTree, ...])`` over ``repos`` in sorted order."""
    flat: list[str] = ["overlay", system]
    for rid in sorted(repos):
        flat += [rid, base_trees[rid], head_trees[rid]]
    return ids.tuple_id(flat)


def _previews_dir(work_root: Path) -> Path:
    d = work_root / "previews"
    os.makedirs(d, mode=0o700, exist_ok=True)
    return d


def _area(previews: Path, ov_id: str) -> Path:
    area = previews / ov_id / atrest.WORK_ROOT.name
    os.makedirs(area, mode=0o700, exist_ok=True)
    return area


def _discover(mf: Manifest, paths: Mapping[str, Path], commits: Mapping[str, str]) -> list[Unit]:
    """The units of every repository at ``commits``; ``paths`` are absolute, so ``Path('/') / path`` is the path itself."""
    shifted = replace(mf, repos=tuple(replace(r, path=str(paths[r.repo_id])) for r in mf.repos))
    return discover_units(Path("/"), shifted, commit=dict(commits))


def _reusable(system: str, unit: Unit, tree: str | None, roots: Sequence[Path], audit: Path):
    """``(build, records)`` of the newest stored bundle whose ``builtTree`` is ``tree``, else ``None``."""
    if tree is None:
        return None
    for root in roots:
        for build in _stored_builds(system, unit.unitId, root):
            records, _ = _gate(system, unit.unitId, build, root, audit)
            if records is not None and records[0].get("builtTree") == tree:
                return build, records
    return None


def _build_side(system: str, mf: Manifest, manifest_path: Path, paths: Mapping[str, Path], coverage_roots: Mapping[str, Path], commits: Mapping[str, str], *, live: Path, area: Path,
                keys_root, audit: Path, packs: Sequence[str], build, built_at: str, failed_at: str, steps: Steps, clock) -> SideResult:
    t0 = clock()
    units = _discover(mf, paths, commits)
    report = RefreshReport(system)
    report.heads = dict(commits)
    reuse: dict[str, tuple[str, list]] = {}
    for u in units:
        hit = _reusable(system, u, _tree(paths[u.repoId], commits[u.repoId], u.rootPath), (live, area), audit)
        if hit is not None:
            reuse[u.unitId] = hit
    rebuild = [u for u in units if u.unitId not in reuse]
    in_rebuild = {u.unitId for u in rebuild}
    kinds = {u.unitId: u.language for u in units}

    def carried_code() -> list:
        return [reuse[uid][1] for uid in sorted(reuse) if kinds[uid] in CODE_KINDS]

    def resolve(u: Unit, result: BundleResult | None):
        if u.unitId in reuse:
            build_id, records = reuse[u.unitId]
            return FRESH, records, build_id, None, None
        reason = None
        if result is not None and result.ok:
            records, reason = _gate(system, u.unitId, result.commit, area, audit)
            if records is not None:
                return FRESH, records, result.commit, None, None
        elif result is not None:
            reason = _code_of(result.fail_reason)
        for stored in _stored_builds(system, u.unitId, live):        # the last good LIVE bundle, as a refresh keeps one
            records, _ = _gate(system, u.unitId, stored, live, audit)
            if records is not None:
                return STALE_KEPT, records, stored, failed_at, reason or "extract:failed"
        return NOT_MAPPED, None, None, None, reason or NEVER_BUILT

    ctx = BuildContext(root=area, keys_root=keys_root, built_at=built_at, manifest=manifest_path)
    rows = assemble(report, mf, units, paths, commits, ctx, resolve, rebuild=rebuild, carried_code=carried_code, audit=audit, failed_at=failed_at,
                    packs=packs, build=build, steps=steps, coverage_roots=coverage_roots)
    return SideResult(dict(commits), rows, report, built=sorted(in_rebuild), reused=sorted(reuse), seconds=clock() - t0)


def _built_trees(rows) -> dict[str, str | None]:
    return {u["unitId"]: u.get("builtTree") for u in rows.nodes["Unit"]}


def changed_units(base_rows, head_rows) -> list[str]:
    """Unit ids whose built tree differs between the sides, or that exist on one side only; sorted."""
    a, b = _built_trees(base_rows), _built_trees(head_rows)
    return sorted(u for u in a.keys() | b.keys() if a.get(u, object()) != b.get(u, object()))


def build_preview(system: str, change: Change, *, store, manifest: str | Path = DEFAULT_MANIFEST, repo_root: str | Path | None = None,
                  work_root: str | Path | None = None, keys_root: str | Path | None = None, audit_dir: str | Path | None = None,
                  packs: Sequence[str] = DEFAULT_PACKS, build: Callable[..., BundleResult] | None = None, built_at: str | None = None,
                  ttl_s: int = DEFAULT_TTL_S, now: float | None = None, steps: Steps = Steps(),
                  clock: Callable[[], float] = time.monotonic, on_id: Callable[[str], None] | None = None) -> PreviewResult:
    """Assemble both sides of ``change``, load the head side into ``ccg_<system>__ov_<id>`` through ``store`` and return both sides' rows.

    Raises :class:`PreviewError` for a malformed change, ``ccg.change.ChangeError`` for a revision git does not know and
    ``ccg.gitscratch.ScratchError`` for a patch that does not apply; none of them has touched the store.

    ``on_id(overlay_id)`` is called as soon as the id is known, before any scratch area or store write exists: the caller records the preview there (it may raise
    :class:`PreviewCurrent` to stop with nothing built, or any error to refuse)."""
    system = sysname.check_system_name(system)
    manifest_path = Path(manifest)
    mf = load_manifest(manifest_path)
    if mf.system != system:
        raise PreviewError("the manifest's system is not the system being previewed")
    if (change.head is None) == (change.patch is None):
        raise PreviewError("a change names exactly one of head and patch")
    root = Path(repo_root) if repo_root is not None else CPG.parent
    paths = {r.repo_id: (root / r.path).absolute() for r in mf.repos}
    if change.repo_id not in paths:
        raise PreviewError("the changed repository is not in the manifest")
    check_coverage_files(mf, paths)                                  # before the scratch repository and any build: the files are read from the live checkouts
    work = Path(work_root) if work_root is not None else atrest.WORK_ROOT
    audit = Path(audit_dir) if audit_dir is not None else default_audit_dir()
    built_at = built_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    t0 = clock()
    source = paths[change.repo_id]
    base = resolve_commit(source, change.base)
    seconds: dict[str, float] = {}

    previews = _previews_dir(work)
    scratch_root = Path(tempfile.mkdtemp(prefix="tmp", dir=previews))
    try:
        if change.patch is not None:
            made = scratch_commit(source, base, change.patch, scratch_root / "scratch")
            head, head_tree, head_path = made.commit, made.tree, made.repo
        else:
            head = resolve_commit(source, change.head)
            head_tree, head_path = _tree(source, head, "."), source
        seconds["scratch"] = clock() - t0
        heads = {rid: local_head(p) for rid, p in paths.items() if rid != change.repo_id}
        base_commits, head_commits = {**heads, change.repo_id: base}, {**heads, change.repo_id: head}
        other_trees = {rid: _tree(paths[rid], c, ".") for rid, c in heads.items()}
        base_trees = {**other_trees, change.repo_id: _tree(source, base, ".")}
        head_trees = {**other_trees, change.repo_id: head_tree}
        ov_id = overlay_id(system, list(paths), base_trees, head_trees)
        if on_id is not None:
            on_id(ov_id)
        area = _area(previews, ov_id)
        common = dict(live=work, area=area, keys_root=keys_root, audit=audit, packs=packs, build=build, built_at=built_at,
                      failed_at=_rfc3339(now), steps=steps, clock=clock)
        base_side = _build_side(system, mf, manifest_path, paths, paths, base_commits, **common)
        seconds["base"] = base_side.seconds
        head_side = _build_side(system, mf, manifest_path, {**paths, change.repo_id: head_path}, paths, head_commits, **common)
        seconds["head"] = head_side.seconds
    finally:
        shutil.rmtree(scratch_root, ignore_errors=True)

    changed = changed_units(base_side.rows, head_side.rows)
    delta.attach(head_side.rows, base_side.rows)                     # the removed contract points and their old consumers: the head overlay graph only (§3.4)
    head_side.rows.snapshot.update({
        "overlayId": ov_id, "overlayBaseSnapshotId": base_side.rows.snapshot["snapshotId"], "overlayChangedUnits": changed, "overlayBuiltAt": built_at})
    t1 = clock()
    base_id = _base_id(ov_id)
    base_side.rows.snapshot.update({"overlayId": base_id, "overlayBuiltAt": built_at})
    base_report = loader.load_overlay(store, base_side.rows, system, base_id, ttl_s=ttl_s)          # first: a preview that has a head key has its base
    try:
        report = loader.load_overlay(store, head_side.rows, system, ov_id, ttl_s=ttl_s)
    except BaseException:
        store.delete(sysname.overlay_key(system, base_id))
        raise
    store.expire(sysname.overlay_key(system, base_id), ttl_s)          # one instant for both: the base key was loaded first and would otherwise expire minutes before the head
    store.expire(sysname.overlay_key(system, ov_id), ttl_s)
    base_side.report.load = base_report
    head_side.report.load = report
    seconds["load"] = clock() - t1
    seconds["total"] = clock() - t0
    return PreviewResult(ov_id, sysname.overlay_key(system, ov_id), sysname.overlay_key(system, base_id), base_side, head_side, changed, report, seconds)
