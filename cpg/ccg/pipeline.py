"""The shared build path (C-1001 P3 B2): units -> **build** -> **resolve** -> **link** -> **assemble** -> (**load**), extracted from ``refresh._run``.

``docs/plans/connected-code-graph-p3.md`` §3.2 (shared assembly). The refresh and the preview build (B3b) run the same stages in the same order and differ
only in what they inject: the units to rebuild and the bundles carried for the rest, the rule that picks a unit's bundle (:data:`Resolve`), what runs
between assembly and load (the refresh writes its unit-state records there; a preview writes nothing), and the store. This module opens no connection,
never swaps, never writes a unit-state record and never prunes: those are the caller's. It imports no ``extractors`` module (``build`` does) and no broker.

It fills the :class:`~ccg.refresh.RefreshReport` it is given (``units``, ``unknown_kind``, ``skipped_docs``, ``link_counts``, ``bind_key_mismatch``,
``unattested_units``, ``dropped``, ``snapshot_id``, ``load``) and reads each repository's ``coverage`` key (:func:`read_coverage`) and appends the stage names it runs through ``stage``, so a failure leaves the report as far as it got.
:class:`Steps` carries the collaborators a caller may replace (a test's spy): ``ccg.refresh`` passes its own module attributes at every call.
"""
from __future__ import annotations

import re
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable, ContextManager, Iterable, Mapping, Sequence

from ccg import atrest, rulepack
from ccg.assemble import NotMappedUnit, build_rows
from ccg.build import BuildContext, BundleResult, UnknownUnitKind, build_unit, build_units
from ccg.linker import Binder, link
from ccg.manifest import Manifest
from ccg.packrt import run_packs
from ccg.staleness import Staleness
from ccg.store.loader import load
from ccg.units import Unit
from importers import coveragepy

if TYPE_CHECKING:
    from ccg.refresh import RefreshReport

CPG = Path(__file__).resolve().parent.parent
FRESH, STALE_KEPT, NOT_MAPPED = "fresh", "stale-kept", "not-mapped"
BIND_KEY_CHECK = "bundle:bind-key-check"
_MISMATCH_LINE = re.compile(r"bind-key-mismatch ([0-9a-f]{32})")

#: ``(unit, its BundleResult or None) -> (status, records, builtCommit, failedAt, reason)``: the caller's rule for which bundle a unit contributes
#: (``records`` None: not mapped). Called once per unit, in unit order.
Resolve = Callable[[Unit, "BundleResult | None"], tuple]


class RefreshError(RuntimeError):
    """The refresh cannot produce a graph (a misconfiguration, or no unit left to load). Value-free. ``report`` is what was known."""

    def __init__(self, message: str, report: "RefreshReport | None" = None):
        super().__init__(message)
        self.report = report


class CoverageInputError(RefreshError):
    """A coverage input the manifest names is missing, not a file, outside its checkout or not a readable sidecar. The message names the repository and the
    repository-relative path (the manifest's own text), never a filesystem path; the client shows it to the caller."""


@dataclass
class UnitReport:
    unit_id: str
    repo_id: str
    root_path: str
    language: str
    status: str
    built_commit: str | None = None
    failed_at: str | None = None
    fail_reason: str | None = None
    staleness: Staleness | None = None
    fail_detail: str | None = None          # the build's exception class and record type: for the report only


def coverage_path(root: Path, rel: str, repo_id: str, report: "RefreshReport | None" = None) -> Path:
    """The resolved path of coverage file ``rel`` of repository ``repo_id``; refuse (value-free :class:`RefreshError`) one that leaves the checkout ``root``
    (a link or ``..``). The one escape check of every coverage entry."""
    root = Path(root).resolve()
    p = (root / rel).resolve()
    if root != p and root not in p.parents:
        raise CoverageInputError(f"coverage ({repo_id}): {rel!r} is outside the checkout", report)
    return p


def check_coverage_files(mf: Manifest, roots: Mapping[str, Path], report: "RefreshReport | None" = None) -> None:
    """Refuse, before anything is built, a coverage input that :func:`read_coverage` would refuse for a reason of the files themselves: every file of every entry
    must stay inside its checkout (:func:`coverage_path`, the one escape check), be a regular file, and the importer (``coveragepy.read_run``, the read the build makes) must accept the pair. ``roots`` maps each ``repoId``
    to the checkout the coverage is read from: the LIVE one (a preview's head side is a scratch repository that holds no coverage file). Raises
    :class:`CoverageInputError` naming the repository and the manifest's relative path."""
    for repo in mf.repos:
        for cov in repo.coverage:
            for rel in (cov.report, cov.sidecar):
                if not coverage_path(roots[repo.repo_id], rel, repo.repo_id, report).is_file():
                    raise CoverageInputError(f"coverage ({repo.repo_id}): {rel!r} is not a file in the checkout", report)
            try:                                                   # the importer's own refusals, now: read_run is pure (no store, no clock, no stale logic: that is the row builder's)
                coveragepy.read_run(coverage_path(roots[repo.repo_id], cov.report, repo.repo_id, report),
                                    coverage_path(roots[repo.repo_id], cov.sidecar, repo.repo_id, report), repo_id=repo.repo_id, fmt=cov.format)
            except coveragepy.CoverageError as exc:
                raise CoverageInputError(f"coverage ({repo.repo_id}): {exc}", report) from None


def read_coverage(mf: Manifest, checkouts: Mapping[str, Path], report: "RefreshReport | None" = None) -> list:
    """The runs the manifest's per-repository ``coverage`` entries name (one run per entry, in manifest order), read by the importer (P3 §3.3;
    ``importers.coveragepy``). A file that cannot be read, leaves its checkout through a link, or is refused by the importer stops the build with a
    value-free :class:`RefreshError` (a stated input that is wrong is not skipped)."""
    runs = []
    for repo in mf.repos:
        for cov in repo.coverage:
            root = checkouts[repo.repo_id]
            report_path, sidecar_path = (coverage_path(root, rel, repo.repo_id, report) for rel in (cov.report, cov.sidecar))
            try:
                runs.append(coveragepy.read_run(report_path, sidecar_path, repo_id=repo.repo_id, fmt=cov.format))
            except coveragepy.CoverageError as exc:
                raise RefreshError(f"coverage ({repo.repo_id}): {exc}", report) from None
    return runs


@dataclass(frozen=True)
class Steps:
    """The collaborators of the stages, replaceable as a unit (the defaults are this module's imports)."""
    build_units: Callable = build_units
    binder: Callable = Binder
    link: Callable = link
    build_rows: Callable = build_rows
    load: Callable = load


def assemble(report: "RefreshReport", mf: Manifest, units: Sequence[Unit], checkouts: Mapping[str, Path], commits: Mapping[str, str], ctx: BuildContext,
             resolve: Resolve, *, rebuild: Iterable[Unit] | None = None, carried_code: Callable[[], list] | None = None, audit: Path, failed_at: str,
             packs: Sequence[str], build: Callable[..., BundleResult] | None = None, stage: Callable[[str], ContextManager] = lambda name: nullcontext(),
             steps: Steps = Steps(), coverage_roots: Mapping[str, Path] | None = None):
    """Build ``rebuild`` (default: every unit), resolve every unit through ``resolve``, link and assemble; return the ``GraphRows``.

    ``units`` is the system's full unit list and ``checkouts`` maps each ``repoId`` to its repository path, ``commits`` each to the commit its units are
    built at. ``carried_code`` runs inside the ``build`` stage and returns the code bundles of the units not rebuilt (they join ``known_tools``). A unit
    that ``resolve`` leaves without records is not mapped. ``coverage_roots`` (default ``checkouts``) maps each ``repoId`` to the checkout the manifest's
    ``coverage`` files are read from: a preview passes the live checkouts, because a patched repository's ``checkouts`` entry is a bare scratch repository. Raises :class:`RefreshError` when no unit has records."""
    system = report.system
    unknown = [0]
    real = build or build_unit

    def one(unit, repo, commit, sys_name, bctx):
        try:
            return real(unit, repo, commit, sys_name, bctx)
        except UnknownUnitKind:                                    # a caller bug, recorded per unit (owner ruling): never aborts the refresh
            unknown[0] += 1
            return BundleResult(unit, commit, False, fail_reason="extract:failed", fail_detail="UnknownUnitKind")

    with stage("build"):
        carried = carried_code() if carried_code is not None else []
        built = steps.build_units(list(units if rebuild is None else rebuild), checkouts, commits, system, ctx, build=one, carried_code_bundles=carried,
                                  all_units=list(units))
    report.unknown_kind, report.skipped_docs = unknown[0], built.skipped_docs
    results = {r.unit.unitId: r for r in built.results}

    records_by_unit: dict[str, list[dict]] = {}
    unit_reports: dict[str, UnitReport] = {}
    not_mapped: list[NotMappedUnit] = []
    stale: dict[str, tuple[str, str]] = {}
    with stage("resolve"):
        for u in units:
            result = results.get(u.unitId)
            status, records, commit, when, reason = resolve(u, result)
            unit_reports[u.unitId] = UnitReport(u.unitId, u.repoId, u.rootPath, u.language, status, commit, when, reason,
                                                fail_detail=result.fail_detail if result is not None else None)
            if records is None:
                not_mapped.append(NotMappedUnit(u.unitId, u.repoId, u.rootPath, u.language, reason))
                continue
            records_by_unit[u.unitId] = records
            if status == STALE_KEPT:
                stale[u.unitId] = (when, reason)
        report.units = [unit_reports[u.unitId] for u in units]
    if not records_by_unit:
        raise RefreshError("no unit built and none has a last good bundle: nothing to load", report)

    bundles = [records_by_unit[u.unitId] for u in units if u.unitId in records_by_unit]
    loaded = [rulepack.load_pack(CPG / "packs" / name / "pack.yaml") for name in packs]
    with stage("link"):
        facts = run_packs(bundles, loaded)
        binder = steps.binder(facts, bundles, key=atrest.hmac_key(system, ctx.keys_root), repos={r.repo_id: r.path for r in mf.repos}, packs=loaded, units=units)
        links = steps.link(facts, bundles, packs=loaded, bindings=binder)
    report.link_counts = dict(links.counts)
    report.bind_key_mismatch = list(links.bind_key_mismatch)
    for line in report.bind_key_mismatch:                          # (0): the linker's value-free line becomes that unit's failReason
        m = _MISMATCH_LINE.fullmatch(line)
        ur = unit_reports.get(m[1]) if m else None
        if ur is not None and ur.status == FRESH:
            ur.status, ur.failed_at, ur.fail_reason = STALE_KEPT, failed_at, BIND_KEY_CHECK
            stale[ur.unit_id] = (failed_at, BIND_KEY_CHECK)

    with stage("assemble"):
        coverage = read_coverage(mf, checkouts if coverage_roots is None else coverage_roots, report)
        extra = {"coverage": coverage} if coverage else {}
        extra["repo_heads"] = dict(commits)
        rows = steps.build_rows(bundles, links, facts, system=system, packs=loaded, audit_dir=audit, stale=stale, not_mapped=not_mapped, **extra)
    report.unattested_units, report.dropped = list(rows.unattested_units), dict(rows.dropped)
    report.snapshot_id = rows.snapshot["snapshotId"]
    return rows


def assemble_and_load(report: "RefreshReport", mf: Manifest, units: Sequence[Unit], checkouts: Mapping[str, Path], commits: Mapping[str, str],
                      ctx: BuildContext, resolve: Resolve, store, *, before_load: Callable[[], None] | None = None, **kw):
    """:func:`assemble`, then ``before_load()`` (the caller's step between the two: the refresh writes its unit-state records here), then ``load``
    into ``store`` (build key, ``drop_stale``); the ``LoadReport`` is ``report.load``. Returns the ``GraphRows``. ``kw`` is :func:`assemble`'s."""
    steps = kw.get("steps", Steps())
    stage = kw.get("stage", lambda name: nullcontext())
    rows = assemble(report, mf, units, checkouts, commits, ctx, resolve, **kw)
    if before_load is not None:
        before_load()
    with stage("load"):
        report.load = steps.load(store, rows, report.system, drop_stale=True)
    return rows
