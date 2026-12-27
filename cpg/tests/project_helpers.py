"""Fixture for the project lookup (``ccg.projects``): two systems with their own manifest and root, and a folder of neither (GAL-F0080 §5, AC-8 and AC-11).

``two_systems(tmp_path)`` builds them on disk; ``install(monkeypatch, world)`` makes the lookup know both, at the one place that names manifests (``projects.sources``)."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from test_manifest import good, write

from ccg import projects

ALPHA, BETA = "alpha", "beta-two"


def _system(base: Path, name: str, repo_path: str) -> tuple[Path, Path]:
    """(manifest, root): the manifest lives apart from the root, so neither can be derived from the other."""
    mdir, root = base / f"manifest-of-{name}", base / f"code-{name}"
    mdir.mkdir(parents=True)
    (root / repo_path / "src" / "deep").mkdir(parents=True)
    doc = good()
    doc["system"], doc["repos"][0]["path"] = name, repo_path
    return write(mdir, doc), root


def two_systems(tmp_path: Path) -> SimpleNamespace:
    first, second = _system(tmp_path, ALPHA, "."), _system(tmp_path, BETA, "app")
    neither = tmp_path / "neither"
    neither.mkdir()
    return SimpleNamespace(first=first, second=second, neither=neither, first_dir=first[1], second_dir=second[1] / "app", sources=(first, second))


def install(monkeypatch, world: SimpleNamespace) -> SimpleNamespace:
    monkeypatch.setattr(projects, "sources", lambda env=None: world.sources)
    return world
