#!/usr/bin/env python3
"""build_witness.py -- the real refresh's build stage as the AC-8 real run's witness driver (CO-10, spec3 §8.1 (d)).

    build_witness.py --manifest <system.yaml> --repos-src <dir> --work <dir> [--keys <dir>] [--preview]

Copies each repository of the manifest from ``<repos-src>/<path>`` into ``<work>/repos/<path>`` as a committed git work tree, then runs the SAME code the
refresh runs for its build stage: ``discover_units`` at each repository's head and ``ccg.build.build_units``, whose Joern units go through the
offline runner and write one ``sandbox`` record each to ``$CCG_AUDIT_DIR``. It stops there (no link, assemble, load or swap: the store is not
reachable from the host, and the provisioned graph is the store's content). Prints one JSON line (units, ok, failed); exit 0 iff every unit built.
With ``--preview`` the same window also holds a REAL preview build: a second commit is made in the first repository (one source file gains one line) and
``ccg.overlay.build_preview`` (what ``Client.preview_create`` calls, with its default steps) builds both sides of that change, its Joern units through the same offline runner, into a recording
store (no store is reachable from the host). The result line gains a ``preview`` member (``assertions.pre_i`` judges it): the units each ``build_units`` call was handed, the interval, the
overlay, whether real credentials were forbidden. Exit 0 iff every unit built and, with ``--preview``, the preview built.
Runs as a HOST process, like the real refresh orchestration (spec3 §8.1: the runner needs the Docker daemon); its sandbox invocations are `--network none`.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))     # the cpg directory: `-I` ignores PYTHONPATH, and `ccg.overlay` imports `importers`
from ccg.build import BuildContext, build_units  # noqa: E402

GIT_ENV = {"GIT_AUTHOR_NAME": "ac8", "GIT_AUTHOR_EMAIL": "ac8@example.invalid", "GIT_COMMITTER_NAME": "ac8", "GIT_COMMITTER_EMAIL": "ac8@example.invalid",
           "GIT_AUTHOR_DATE": "2026-01-01T00:00:00Z", "GIT_COMMITTER_DATE": "2026-01-01T00:00:00Z", "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_SYSTEM": "/dev/null"}


def git(cwd: Path, *args: str) -> str:
    env = {"PATH": "/usr/bin:/bin", **GIT_ENV}
    return subprocess.run(["git", *args], cwd=cwd, env=env, capture_output=True, text=True, check=True).stdout.strip()


def stage_repo(src: Path, dest: Path) -> None:
    """Copy a fixture tree and commit it. Symlinks are copied as links (never dereferenced into host content) and a `.git` in the source is dropped."""
    shutil.copytree(src, dest, symlinks=True, ignore=shutil.ignore_patterns(".git"))
    git(dest, "init", "-q", "-b", "main")
    git(dest, "add", "-A")
    git(dest, "commit", "-q", "-m", "ac8 fixture")


def stage_change(repo: Path) -> tuple[str, str]:
    """Commit a second commit in ``repo`` that adds one line to its first tracked source file (``.py`` or ``.sh``, else its first tracked file); returns ``(base, head)``."""
    files = sorted(f for f in git(repo, "ls-files").splitlines() if f)
    if not files:
        raise ValueError(f"no tracked file in {repo.name} to change")
    pick = ([f for f in files if f.endswith((".py", ".sh"))] or files)[0]
    base = git(repo, "rev-parse", "HEAD")
    target = repo / pick
    data = target.read_bytes()
    target.write_bytes(data + (b"" if data.endswith(b"\n") or not data else b"\n") + b"# ac8 preview change\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "ac8 preview change")
    return base, git(repo, "rev-parse", "HEAD")


class RecordingStore:
    """The store a preview loads into under the witness: it keeps the keys written and answers what ``ccg.store.loader`` asks (the host cannot reach the harness's real store)."""

    def __init__(self):
        self.keys: set[str] = set()

    def timeout_max(self) -> int:
        return 10000

    def exists(self, key: str) -> bool:
        return key in self.keys

    def query(self, key, cypher, params=None, timeout=None):
        self.keys.add(key)
        n = len(params["rows"]) if params and "rows" in params else 0
        return SimpleNamespace(relationships_created=n if "CREATE (a)-[e:" in cypher else 0)

    def create_unique_constraint(self, key, label, prop):
        self._constraints = getattr(self, "_constraints", [])
        self._constraints.append((label, prop))

    def constraints(self, key, timeout=None):
        return [{"type": "UNIQUE", "label": l, "properties": [p], "entity": "NODE", "status": "OPERATIONAL"} for l, p in getattr(self, "_constraints", [])]

    def delete(self, key):
        self.keys.discard(key)

    def expire(self, key, seconds):
        pass


def _now() -> str:
    t = datetime.now(timezone.utc)
    return t.strftime("%Y-%m-%dT%H:%M:%S.") + f"{t.microsecond // 1000:03d}Z"


def preview_witness(manifest, root, work, keys, audit, change, *, build=None) -> dict:
    """Build a preview of ``change`` (``ccg.overlay.Change``) as the product does (``ccg.overlay.build_preview``) into a recording store, and report it: the units each ``build_units`` call
    was handed (``enteredBuildUnits``: one list per call, base side then head), the changed units, the overlay and its two keys, the interval, and whether real credentials were
    forbidden. A failure is reported (``ok`` false, ``error``), never raised. ``build`` replaces the per-unit build (tests); the default is the real one."""
    from ccg.manifest import load_manifest
    from ccg.overlay import build_preview
    from ccg.pipeline import Steps
    entered: list[list[str]] = []

    def recording(units, *args, **kwargs):
        entered.append([u.unitId for u in units])
        return build_units(units, *args, **kwargs)           # the function the refresh stage runs: this wrapper adds only the record

    store = RecordingStore()
    work_root = Path(work) / ".ccg-work"
    work_root.mkdir(mode=0o700, parents=True, exist_ok=True)
    work_root.chmod(0o700)
    doc = {"ok": False, "error": None, "overlay": None, "changed": [], "enteredBuildUnits": entered, "loaded": [], "start": _now(), "end": None,
           "credentialsForbidden": os.environ.get("CCG_FORBID_REAL_CREDENTIALS") == "1"}
    try:
        res = build_preview(load_manifest(manifest).system, change, store=store, manifest=manifest, repo_root=root, work_root=work_root, keys_root=keys, audit_dir=audit,
                            steps=Steps(build_units=recording), **({"build": build} if build is not None else {}))
        doc.update(ok=True, overlay=res.overlay_id, changed=list(res.changed_units), loaded=sorted(store.keys))
    except Exception as exc:  # noqa: BLE001 - reported to the verdict, which fails the run
        doc["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
    doc["end"] = _now()
    return doc


def refresh_stage(a) -> dict:
    """The refresh's build stage: stage each repository, discover the units at their heads and build them. Returns ``{units, ok, failed}``."""
    from ccg.manifest import load_manifest
    from ccg.staleness import local_head
    from ccg.units import discover_units

    mf = load_manifest(a.manifest)
    work = Path(a.work)
    root = work / "repos"
    for r in mf.repos:
        dest = root / r.path
        if not (dest / ".git").exists():
            stage_repo(Path(a.repos_src) / r.path, dest)
    repos = {r.repo_id: root / r.path for r in mf.repos}
    heads = {rid: local_head(p) for rid, p in repos.items()}
    units = discover_units(root, mf, commit=heads)
    bundles, keys = work / "bundles", Path(a.keys) if a.keys else work / "keys"
    for d in (bundles, keys):               # the bundle store and the HMAC key directory must exist and be private (atrest)
        d.mkdir(mode=0o700, parents=True, exist_ok=True)
        d.chmod(0o700)
    ctx = BuildContext(root=bundles, keys_root=keys, manifest=a.manifest)
    rep = build_units(units, repos, heads, mf.system, ctx)
    ok = [r.unit.unitId for r in rep.results if r.ok]
    bad = [{"unit": r.unit.unitId, "reason": r.fail_reason} for r in rep.results if not r.ok]
    return {"units": len(rep.results), "ok": len(ok), "failed": bad}


def preview_stage(a) -> dict:
    """The preview build: the first repository of the manifest gets its second commit and both sides are built (see :func:`preview_witness`)."""
    from ccg.manifest import load_manifest
    from ccg.overlay import Change
    mf = load_manifest(a.manifest)
    work = Path(a.work)
    root = work / "repos"
    first = mf.repos[0]
    try:
        base, head = stage_change(root / first.path)
    except (ValueError, subprocess.CalledProcessError) as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:200]}", "enteredBuildUnits": [], "overlay": None, "changed": [], "loaded": [], "start": _now(), "end": _now(),
                "credentialsForbidden": os.environ.get("CCG_FORBID_REAL_CREDENTIALS") == "1"}
    keys = Path(a.keys) if a.keys else work / "keys"
    audit = os.environ.get("CCG_AUDIT_DIR") or work / "audit"
    return preview_witness(a.manifest, root, work / "preview", keys, audit, Change(first.repo_id, base, head=head))


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--repos-src", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--keys")
    ap.add_argument("--preview", action="store_true", help="also build a real preview of a staged change inside the same window")
    a = ap.parse_args(argv)
    out = refresh_stage(a)
    good = not out["failed"] and out["ok"] > 0
    if a.preview:
        out["preview"] = preview_stage(a)
        good = good and out["preview"]["ok"] is True
    print(json.dumps(out))
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
