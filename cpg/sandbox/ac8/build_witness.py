#!/usr/bin/env python3
"""build_witness.py -- the real refresh's build stage as the AC-8 real run's witness driver (CO-10, spec3 §8.1 (d)).

    build_witness.py --manifest <system.yaml> --repos-src <dir> --work <dir> [--keys <dir>]

Copies each repository of the manifest from ``<repos-src>/<path>`` into ``<work>/repos/<path>`` as a committed git work tree, then runs the SAME code the
refresh runs for its build stage: ``discover_units`` at each repository's head and ``ccg.build.build_units``, whose Joern units go through the
offline runner and write one ``sandbox`` record each to ``$CCG_AUDIT_DIR``. It stops there (no link, assemble, load or swap: the store is not
reachable from the host, and the provisioned graph is the store's content). Prints one JSON line (units, ok, failed); exit 0 iff every unit built.
Runs as a HOST process, like the real refresh orchestration (spec3 §8.1: the runner needs the Docker daemon); its sandbox invocations are `--network none`.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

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


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--repos-src", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--keys")
    a = ap.parse_args(argv)
    from ccg.build import BuildContext, build_units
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
    print(json.dumps({"units": len(rep.results), "ok": len(ok), "failed": bad}))
    return 0 if not bad and ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
