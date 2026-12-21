"""The efforts rules over the whole real corpus, against an expectation computed another way.

The independent side is `tests/live/measure_efforts.py` (regex over the files, a hand-read
registry JSONL, no `coordgraph` parser, no `dashboard.checks.efforts`). Two trees are used: the
real one, read-only, and a scratch copy of its documents and registry in which `cpg:C-1001` and
`cobb:K-030` are minted (the real `.work-items` is never written). Exact counts of the moving
tree are not pinned here (`tests/test_efforts_pinned.py` pins them on a frozen copy); these tests
assert equality with the independent pass and properties of the rules.
"""

from __future__ import annotations

import hashlib
import importlib.util
import shutil
import subprocess
from pathlib import Path
from typing import NamedTuple

import pytest
from effortfakes import LEGACY_PATHS  # noqa: F401  (import order: pins wilib first)

from dashboard.checks import efforts
from dashboard.checks.blocked import marker_word
from dashboard.identity_ro import WILIB_REL, ReadOnlyIdentity

REPO = Path(__file__).resolve().parents[2]
SCRIPT = Path(__file__).parent / "live" / "measure_efforts.py"


def load_independent():
    spec = importlib.util.spec_from_file_location("measure_efforts", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ind = load_independent()

pytestmark = pytest.mark.skipif(
    not (REPO / ".work-items" / "registry.jsonl").is_file(), reason="needs the real registry"
)


def _digest(root: Path) -> dict[str, str]:
    """sha256 of every file of the real work-item registry and of the git common directory's
    work-items journal."""
    common = subprocess.run(
        ["git", "rev-parse", "--git-common-dir"], cwd=root, capture_output=True, text=True
    ).stdout.strip()
    seen = {}
    for base in (root / ".work-items", (root / common).resolve()):
        for p in sorted(base.rglob("*")):
            if p.is_file() and "objects" not in p.parts and p.name not in {"index", "index.lock"}:
                seen[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    return seen


@pytest.fixture(scope="module", autouse=True)
def the_real_registry_and_journal_stay_untouched():
    before = {k: v for k, v in _digest(REPO).items() if "/work-items" in k or ".work-items" in k}
    yield
    after = {k: v for k, v in _digest(REPO).items() if "/work-items" in k or ".work-items" in k}
    assert after == before


# --- the rows the graph would return, from the files (no graph needed) ---------------------------


def graph_rows(root: Path) -> tuple[list[dict], list[dict]]:
    """(unit rows, open item rows) built with coordgraph's own parsers over `root`."""
    from coordgraph.parse.backlog import parse_backlog
    from coordgraph.parse.ledger import parse_ledger
    from coordgraph.scope import load_legacy_paths

    legacy = load_legacy_paths(root)
    items, units = [], []
    for rel in ind.backlog_paths(root):
        for i in parse_backlog(rel, (root / rel).read_bytes(), legacy).items:
            if i.open:
                items.append(
                    {
                        "path": rel,
                        "ref": i.ref,
                        "marker": i.status_marker,
                        "dependsOn": i.depends_on,
                    }
                )
    for rel in ind.disk_files(root):
        if rel.endswith("-coordination.md") and "/plans/" in f"/{rel}":
            doc = parse_ledger(rel, (root / rel).read_bytes())
            status = doc.header.doc_status if doc.header else ""
            units += [
                {
                    "path": rel,
                    "ledgerStatus": status or "",
                    "status": u.status_token,
                    "needs": u.needs,
                }
                for u in doc.units
            ]
    return units, items


@pytest.fixture(scope="module")
def real():
    identity = ReadOnlyIdentity(REPO, REPO / WILIB_REL).load()
    units, items = graph_rows(REPO)
    return REPO, identity, efforts.assess_efforts(REPO, identity, units, items), units, items


class Scratch(NamedTuple):
    root: Path
    identity: object
    assessments: list
    names: dict
    extra: dict
    minted: dict


@pytest.fixture(scope="module")
def scratch(tmp_path_factory):
    """A scratch root: a copy of the real documents, histories, backlogs and registry, with two
    legacy efforts minted. The real tree is only read."""
    from wilib import legacy, links

    root = tmp_path_factory.mktemp("efforts-corpus")
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    for rel in {
        *ind.doc_paths(REPO),
        *ind.history_paths(REPO),
        *ind.backlog_paths(REPO),
        *(
            p
            for p in ind.disk_files(REPO)
            if p.endswith("-coordination.md") and "/plans/" in f"/{p}"
        ),
    }:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / rel, root / rel)
    shutil.copytree(
        REPO / ".work-items", root / ".work-items", ignore=shutil.ignore_patterns("*.lock")
    )
    minted = {
        "cpg:C-1001": legacy.mint(root, "cpg:C-1001", "F", title="Connected code graph"),
        "cobb:K-030": legacy.mint(root, "cobb:K-030", "F", title="Agent KB strategy"),
    }
    # the plan's recipe: `wi set <ID> slug=...` after the mint
    links.set_attr(root, minted["cpg:C-1001"], "slug", "connected-code-graph")
    links.set_attr(root, minted["cobb:K-030"], "slug", "agent-knowledge-base-strategy")
    identity = ReadOnlyIdentity(root, REPO / WILIB_REL).load()
    names = {minted[k]: {k} for k in minted}
    extra = {
        minted["cpg:C-1001"]: {"slug": "connected-code-graph", "home": "cpg"},
        minted["cobb:K-030"]: {"slug": "agent-knowledge-base-strategy", "home": "repo"},
    }
    units, items = graph_rows(root)
    return Scratch(
        root, identity, efforts.assess_efforts(root, identity, units, items), names, extra, minted
    )


def _has_open(a, open_refs) -> bool:
    """An open item that is the effort's own ref or a story/AC under it (`<ref>-S01`)."""
    return any(
        r in a.effort.candidates or r.rsplit("-", 1)[0] in a.effort.candidates for r in open_refs
    )


def delivered(assessments):
    return {a.effort.id for a in assessments if a.stage == "Delivered"}


# --- 4b: the link rule over every document -------------------------------------------------------


def test_every_real_document_is_scanned_and_the_counts_per_effort_match_the_independent_pass(real):
    root, identity, assessments, *_ = real
    docs = efforts.scan_docs(root, identity)
    assert len(docs) == len(ind.doc_paths(root)) >= 900
    expected = ind.documents_per_effort(root, {})
    assert {a.effort.id for a in assessments} == set(expected)
    wrong = {
        a.effort.id: (sorted(a.docs), expected[a.effort.id])
        for a in assessments
        if set(a.docs) != set(expected[a.effort.id])
    }
    assert wrong == {}
    assert sum(1 for a in assessments if a.docs) >= 8, "most registered efforts own documents"


def test_with_two_legacy_efforts_minted_the_counts_still_match_the_independent_pass(scratch):
    root, _identity, assessments, names, extra, minted = scratch
    expected = ind.documents_per_effort(root, names, extra)
    assert set(minted.values()) <= set(expected)
    got = {a.effort.id: a for a in assessments}
    wrong = {k: (sorted(got[k].docs), v) for k, v in expected.items() if set(got[k].docs) != set(v)}
    assert wrong == {}
    # the header link finds far more of C-1001's documents than its slug alone would
    c1001 = got[minted["cpg:C-1001"]]
    by_slug = [p for p in ind.doc_paths(root) if ind.slug_family(p, c1001.effort.slug)]
    assert len(c1001.docs) > 100 and len(c1001.docs) > 10 * max(len(by_slug), 1)
    assert got[minted["cobb:K-030"]].docs


def test_a_document_is_listed_only_under_the_efforts_its_header_names_or_its_slug_family(scratch):
    root, identity, assessments, *_ = scratch
    docs = {d.path: d for d in efforts.scan_docs(root, identity)}
    for a in assessments:
        for path in a.docs:
            doc = docs[path]
            assert a.effort.uid in doc.efforts or (
                not doc.efforts and efforts.slug_matches(path, a.effort.slug)
            ), (a.effort.id, path)
    listed = {p for a in assessments for p in a.docs}
    # nothing is dropped: a document naming a registered effort is listed under it
    assert all(any(d.efforts) for p, d in docs.items() if d.efforts and p in listed)
    assert all(p in listed for p, d in docs.items() if d.efforts)


def test_the_two_dashboard_rounds_resolve_apart_on_the_real_tree(real):
    _root, _identity, assessments, *_ = real
    got = {a.effort.slug: a for a in assessments if a.effort.slug}
    first, second = got["dashboard"], got["dashboard-initiatives"]
    assert "docs/plans/dashboard-coordination.md" in first.docs
    assert "docs/plans/dashboard-coordination.md" not in second.docs
    assert "docs/plans/dashboard4-coordination.md" in second.docs
    assert (
        "docs/plans/dashboard4.md" in second.docs and "docs/plans/dashboard4.md" not in first.docs
    )


def test_a_plan_that_merely_ends_in_coordination_is_not_a_ledger_on_the_real_tree(real):
    root, _identity, assessments, *_ = real
    path = "docs/plans/cross-initiative-coordination.md"
    assert (root / path).is_file()
    f0003 = next(a for a in assessments if a.effort.slug == "cross-initiative-coordination")
    assert path in f0003.docs and path not in f0003.ledgers
    # the real dashboard ledgers still are ledgers
    assert (
        "docs/plans/dashboard-coordination.md"
        in next(a for a in assessments if a.effort.slug == "dashboard").ledgers
    )


def test_the_history_files_found_are_every_history_file_git_knows(real):
    """Compared with `git ls-files` (read-only), not with a regex of the same shapes: a history
    file in a place the code does not look fails here."""
    root, *_ = real
    listed = subprocess.run(
        [
            "git",
            "ls-files",
            "--cached",
            "--others",
            "--exclude-standard",
            "*HISTORY.md",
            "*history.md",
        ],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    expected = sorted(p for p in listed if p.rsplit("/", 1)[-1] in {"HISTORY.md", "history.md"})
    assert len(expected) >= 24
    assert "skills/work-items/docs/HISTORY.md" in expected
    assert efforts.history_files(root) == expected
    assert ind.history_paths(root) == expected


# --- 4: Delivered over every history heading and backlog item ------------------------------------


def test_the_delivered_set_equals_the_independent_expectation_on_the_real_tree(real):
    root, *_rest = real
    assessments = _rest[1]
    assert delivered(assessments) == ind.expected_delivered(root, {})
    assert delivered(assessments), "the real tree has delivered efforts (heading, nothing open)"


def test_the_delivered_set_equals_the_independent_expectation_with_legacy_efforts_minted(scratch):
    root, _identity, assessments, names, extra, minted = scratch
    assert delivered(assessments) == ind.expected_delivered(root, names, extra)
    got = {a.effort.id: a for a in assessments}
    # in progress, with a phase-delivery heading each: the open item keeps C-1001 visible
    assert got[minted["cpg:C-1001"]].delivery_heading is True
    assert got[minted["cpg:C-1001"]].stage != "Delivered"


def test_a_delivered_effort_has_no_open_item_and_no_live_unit(real):
    root, _identity, assessments, units, items = real
    open_refs = {i["ref"] for i in items if marker_word(i["marker"]) != "rejected"}
    live_paths = {
        u["path"]
        for u in units
        if u["status"] in efforts.LIVE_TOKENS and u["ledgerStatus"] != "archived"
    }
    for a in assessments:
        if a.stage == "Delivered":
            assert not (_has_open(a, open_refs)), a.effort.id
            assert not (set(a.ledgers) & live_paths), a.effort.id


def test_planting_a_delivery_heading_for_every_effort_never_hides_an_open_one(scratch):
    """The root `REVIEW.md` rule for a free-text heuristic: it may keep an item visible, never
    hide one. Every effort gets a heading; the ones with something open must stay open."""
    root, identity, before, names, extra, _minted = scratch
    history = root / "docs" / "HISTORY.md"
    original = history.read_text(encoding="utf-8")
    try:
        plant = "".join(
            f"\n## planted partial {e.id} delivered\n" for e in efforts.registered_efforts(identity)
        )
        history.write_text(original + plant, encoding="utf-8")
        units, items = graph_rows(root)
        after = efforts.assess_efforts(root, identity, units, items)
        expected = ind.expected_delivered(root, names, extra)
    finally:
        history.write_text(original, encoding="utf-8")
    open_refs = {i["ref"] for i in items if marker_word(i["marker"]) != "rejected"}
    live = {
        u["path"]
        for u in units
        if u["status"] in efforts.LIVE_TOKENS and u["ledgerStatus"] != "archived"
    }
    kept_open = [
        a.effort.id
        for a in after
        if (_has_open(a, open_refs) or set(a.ledgers) & live) and a.stage != "Delivered"
    ]
    assert kept_open, "the real tree has efforts with open items or live units"
    archived = {a.effort.id for a in after if a.stage == "Archived"}  # outranks Delivered
    assert delivered(after) == expected - archived
    assert delivered(after) > delivered(before), "the plant delivers the efforts with nothing open"
    for a in after:
        if _has_open(a, open_refs) or set(a.ledgers) & live:
            assert a.stage != "Delivered", a.effort.id
