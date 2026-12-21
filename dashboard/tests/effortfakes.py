"""Builders for the efforts tests (U2): a real scratch registry, documents, ledgers, graph rows.

The registry is the real one (`wilib` over a tmp git repo, read through `ReadOnlyIdentity`), so
slug, alias and legacy resolution are the shipped ones, not a stub. Documents and histories are
written literally; unit and item rows are the dicts the two graph reads return.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from dashboard.identity_ro import WILIB_REL, ReadOnlyIdentity, import_pinned_wilib

REPO = Path(__file__).resolve().parents[2]
import_pinned_wilib(REPO / WILIB_REL)

from wilib import alloc, legacy, project  # noqa: E402

COMPONENTS = ["a", "b", "cpg", "cobb", "repo"]
NAMESPACES = {"C-": ["cpg"], "K-": ["cobb", "a"]}
LEGACY_PATHS = {
    "docs/BACKLOG.md": "cpg",
    "docs/HISTORY.md": "cpg",
    "*/docs/BACKLOG.md": "$1",
    "*/kaizen/plan.md": "$1",
}


@dataclass
class Repo:
    root: Path
    ids: dict[str, str] = field(default_factory=dict)  # slug (or label) -> work-item ID

    def identity(self):
        """A fresh `Identity`, read the way the service reads it."""
        return ReadOnlyIdentity(self.root, REPO / WILIB_REL).load()

    def write(self, files: Mapping[str, str]) -> Repo:
        for rel, text in files.items():
            p = self.root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text, encoding="utf-8")
        return self

    def mint(self, spec: str, label: str, title: str | None = None) -> str:
        """Mint a legacy item (`cpg:C-1001`) as a feature."""
        self.ids[label] = legacy.mint(self.root, spec, "F", title=title or label)
        return self.ids[label]


def make_repo(
    tmp_path: Path,
    features: Mapping[str, str | None] | Iterable[str] = (),
    *,
    legacy_paths: Mapping[str, str] | None = None,
) -> Repo:
    """A tmp git repo with a work-item registry holding one feature per slug.

    `features` maps slug -> title (a plain list of slugs gets the slug as title)."""
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    project.init(tmp_path, "GAL", COMPONENTS)
    pj = tmp_path / ".work-items" / "project.json"
    data = json.loads(pj.read_text(encoding="utf-8"))
    data["legacy_namespaces"] = NAMESPACES
    data["legacy_paths"] = dict(LEGACY_PATHS if legacy_paths is None else legacy_paths)
    pj.write_text(json.dumps(data), encoding="utf-8")
    repo = Repo(tmp_path)
    if not features:
        return repo
    initiative = alloc.new(tmp_path, "I", title="initiative")
    items = features.items() if isinstance(features, Mapping) else ((s, s) for s in features)
    for slug, title in items:
        repo.ids[slug] = alloc.new(
            tmp_path, "F", parent=initiative, slug=slug, title=title, home="a"
        )
    return repo


def edoc(
    status: str = "active",
    *,
    item: str | None = None,
    aliases: str | None = None,
    tracks: str = "—",
    body: str = "text",
) -> str:
    """A family document: H1, the one-line header (`Item:`/`Aliases:`/`Tracks:` optional), body."""
    parts = [f"**Status:** {status}", "**Owner:** `analyst`", f"**Tracks:** {tracks}"]
    if item:
        parts.append(f"**Item:** `{item}`")
    if aliases:
        parts.append(f"**Aliases:** `{aliases}`")
    return "# Title\n\n> " + " · ".join(parts) + f"\n\n{body}\n"


def unit_row(path: str, status: str, *, needs: list[str] | None = None, ledger="active") -> dict:
    """One row of `efforts.Q_ALL_UNITS`."""
    return {"path": path, "ledgerStatus": ledger, "status": status, "needs": needs}


def item_row(ref: str, marker: str = "🟡 in-progress", path: str = "a/docs/BACKLOG.md") -> dict:
    """One row of `blocked.Q_ITEMS` (open items only), as the graph returns it."""
    return {
        "path": path,
        "ref": ref,
        "scope": "a",
        "marker": marker,
        "title": "t",
        "dependsOn": None,
    }


def history(*headings: str) -> str:
    return "# History\n\n" + "".join(f"## {h}\n\ntext\n\n" for h in headings)
