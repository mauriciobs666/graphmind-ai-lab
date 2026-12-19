"""Validity of the frozen sample: it describes the code at the build commit; a change under the whole components invalidates it.

``git diff --quiet <build> <commit> -- <components>`` over the **whole components** (plan 2.2 (a)); on a hit the changed files are
named, so the affected functions can be re-injected (``inject.py``) or dropped and reported.
"""
from __future__ import annotations

import subprocess
from typing import Any

BUILD_COMMIT = "8d1767cc3e02d9c60aae8d3909cfc91d398f81b9"
COMPONENTS = ("llm-gateway", "model-bench", "falkor-chat/server")


def check(repo: str, commit: str = "HEAD", build: str = BUILD_COMMIT, components: tuple[str, ...] = COMPONENTS) -> dict[str, Any]:
    base = ["git", "--no-optional-locks", "-C", repo, "diff"]
    q = subprocess.run([*base, "--quiet", build, commit, "--", *components], capture_output=True, text=True)
    if q.returncode == 0:
        return {"valid": True, "build": build, "commit": commit, "changed": []}
    if q.returncode != 1:
        raise RuntimeError(f"git diff failed (rc {q.returncode}): {q.stderr.strip()}")
    names = subprocess.run([*base, "--name-only", build, commit, "--", *components], capture_output=True, text=True, check=True).stdout.split()
    return {"valid": False, "build": build, "commit": commit, "changed": sorted(names)}
