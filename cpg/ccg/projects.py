"""Which ccg system a directory belongs to: the one lookup every caller asks (GAL-F0080, ``docs/plans/dev-environment-switch.md`` §3.6).

One manifest is one system, and a system's repositories lie under one root. :func:`sources` is the only place that says which manifests exist: today the one default
manifest (``CCG_MANIFEST``/``CCG_REPO_ROOT`` when set, the clients' rule). When ccg serves a second repository, only :func:`sources` changes; its callers (the MCP server,
``ccg.store.ready``, ``dev-env`` and the ``teco``/``tico`` session hook) do not.

    <repo>/cpg/.venv/bin/python -I -m ccg.projects --for DIR | --all

``-I`` keeps Python from importing modules of the caller's working directory, which may be a foreign project.

* A line per system, fields separated by a TAB: ``system=<name>``, ``manifest=<absolute path>``, ``root=<absolute path>`` (new fields would go at the end).
* ``--for DIR`` prints the line of the system DIR belongs to and exits 0, or prints ``none`` and exits 3. ``--all`` prints every known system and exits 0.
* Exit 1: the lookup failed (an unusable manifest, a DIR that is no path); the reason is on stderr and stdout is empty. It never means "no project". Exit 2: wrong arguments.

DIR belongs to a system when it is, or lies in, one of the system's repository folders (``root`` joined with the repository's ``path``), both with links resolved; the
innermost folder wins. DIR need not exist. The default root is the checkout this module is in. So the lookup of the main checkout answers ``none`` for another checkout of
the repository (a git worktree beside it), whose code the graph is not built from; but a worktree's own copy of this module answers for that worktree, with the same system name
and so the same graph in the shared store: a refresh started from there would rebuild that graph from the worktree. Ask the main checkout's copy.
"""
from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ccg.manifest import ManifestError, load_manifest

CPG = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = CPG / "ccg" / "system.yaml"
DEFAULT_ROOT = CPG.parent
EXIT_FOUND, EXIT_ERROR, EXIT_NONE = 0, 1, 3


class ProjectsError(RuntimeError):
    """The lookup cannot answer. Never to be read as "this directory has no system"."""


@dataclass(frozen=True)
class Project:
    """A known system: ``manifest`` and ``root`` are what ``clients.common.Client`` and the CLI's ``--manifest``/``--repo-root`` take."""
    system: str
    manifest: Path
    root: Path
    folders: tuple[Path, ...]           # the repositories' folders, links resolved

    def line(self) -> str:
        return f"system={self.system}\tmanifest={self.manifest}\troot={self.root}"


def _path(env: Mapping[str, str], var: str, default: Path) -> Path:
    value = env.get(var)
    if value is None:
        return default
    if not value.strip():
        raise ProjectsError(f"{var} is set but empty; unset it to use the default")
    return Path(value).absolute()


def default_sources(env: Mapping[str, str] | None = None) -> tuple[tuple[Path, Path], ...]:
    env = os.environ if env is None else env
    manifest, root = _path(env, "CCG_MANIFEST", DEFAULT_MANIFEST), _path(env, "CCG_REPO_ROOT", DEFAULT_ROOT)
    if not root.is_dir():
        raise ProjectsError("CCG_REPO_ROOT is not an existing directory")
    return ((manifest, root),)


def sources(env: Mapping[str, str] | None = None) -> tuple[tuple[Path, Path], ...]:
    """The ``(manifest, root)`` of every system ccg serves."""
    return default_sources(env)


def _load(manifest: Path, root: Path) -> Project:
    try:
        mf = load_manifest(manifest)
    except (ManifestError, OSError, UnicodeDecodeError) as exc:
        raise ProjectsError(f"the manifest {manifest} is unusable ({type(exc).__name__})") from None
    project = Project(mf.system, manifest, root, tuple(Path(os.path.realpath(root / r.path)) for r in mf.repos))
    if not project.line().replace("\t", "").isprintable():
        raise ProjectsError(f"system {mf.system}: a control character in the path of its manifest or root")
    return project


def known(env: Mapping[str, str] | None = None) -> tuple[Project, ...]:
    """Every system ccg serves, in the order of :func:`sources`."""
    out = tuple(_load(manifest, root) for manifest, root in sources(env))
    names = [p.system for p in out]
    if twice := sorted({n for n in names if names.count(n) > 1}):
        raise ProjectsError(f"two manifests name the same system: {', '.join(twice)}")
    return out


def find(directory: Any, env: Mapping[str, str] | None = None) -> Project | None:
    """The system ``directory`` belongs to, or ``None`` (module docstring). A relative path is taken from the working directory."""
    if not isinstance(directory, (str, Path)) or not str(directory).strip() or "\0" in str(directory):
        raise ProjectsError("the directory is not a path")
    here = Path(os.path.realpath(directory))
    hits = {(len(folder.parts), p.system): p for p in known(env) for folder in p.folders if here.is_relative_to(folder)}
    if not hits:
        return None
    depth = max(d for d, _ in hits)
    inner = [p for (d, _), p in hits.items() if d == depth]
    if len(inner) > 1:
        raise ProjectsError(f"the directory belongs to more than one system: {', '.join(sorted(p.system for p in inner))}")
    return inner[0]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ccg.projects", description="Which ccg system a directory belongs to.", allow_abbrev=False)
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--for", dest="directory", metavar="DIR", help="print the system DIR belongs to, or 'none' (exit 3)")
    what.add_argument("--all", action="store_true", help="print every known system")
    args = parser.parse_args(argv)
    try:
        if args.all:
            found = known()
        else:
            project = find(args.directory)
            found = () if project is None else (project,)
    except ProjectsError as exc:
        print(f"ccg.projects: {exc}", file=sys.stderr)
        return EXIT_ERROR
    for project in found:
        print(project.line())
    if not args.all and not found:
        print("none")
        return EXIT_NONE
    return EXIT_FOUND


if __name__ == "__main__":
    sys.exit(main())
