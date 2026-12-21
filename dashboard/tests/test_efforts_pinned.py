"""The efforts rules over a frozen copy of the real corpus: exact figures that cannot drift.

`tests/fixtures/efforts_corpus.json.gz` holds what the rules read (document headers, history
headings, the registry, unit and open-item rows; made by `tests/live/snapshot_efforts_corpus.py`).
The tree is rebuilt in a scratch directory, and `cpg:C-1001` and `cobb:K-030` are minted in it
the way the plan's recipe does. The live tree is covered by `tests/test_efforts_corpus.py`.
"""

from __future__ import annotations

import gzip
import json
import subprocess
from collections import Counter
from pathlib import Path

import pytest
from effortfakes import REPO

from dashboard.checks import efforts
from dashboard.identity_ro import WILIB_REL, ReadOnlyIdentity

FIXTURE = Path(__file__).parent / "fixtures" / "efforts_corpus.json.gz"


@pytest.fixture(scope="module")
def frozen(tmp_path_factory):
    from wilib import legacy, links

    data = json.loads(gzip.open(FIXTURE, "rt", encoding="utf-8").read())
    root = tmp_path_factory.mktemp("frozen")
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    for rel, header in data["docs"].items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "# T\n\n" + (header + "\n\n" if header else "") + "body\n", encoding="utf-8"
        )
    for rel, headings in data["histories"].items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n\ntext\n\n".join(["# History", *headings]) + "\n", encoding="utf-8")
    wi = root / ".work-items"
    wi.mkdir()
    (wi / "registry.jsonl").write_text(data["registry"], encoding="utf-8")
    (wi / "project.json").write_text(data["project"], encoding="utf-8")
    ids = {
        "C-1001": legacy.mint(root, "cpg:C-1001", "F", title="Connected code graph"),
        "K-030": legacy.mint(root, "cobb:K-030", "F", title="Agent KB strategy"),
    }
    links.set_attr(root, ids["C-1001"], "slug", "connected-code-graph")
    links.set_attr(root, ids["K-030"], "slug", "agent-knowledge-base-strategy")
    identity = ReadOnlyIdentity(root, REPO / WILIB_REL).load()
    got = efforts.assess_efforts(root, identity, data["units"], data["items"])
    return {a.effort.id: a for a in got}, ids, data, root


def test_the_frozen_corpus_is_the_real_size(frozen):
    by_id, _ids, data, _root = frozen
    assert len(data["docs"]) == 990
    assert len(data["histories"]) == 23
    assert len(by_id) == 59  # 57 registered features and the two minted legacy ones


def test_documents_per_effort_are_the_pinned_counts(frozen):
    by_id, ids, _data, _root = frozen
    counts = {i: len(a.docs) for i, a in by_id.items() if a.docs}
    assert counts["GAL-F0056"] == 23
    assert counts["GAL-F0057"] == 5
    assert counts["GAL-F0046"] == 9
    assert counts["GAL-F0053"] == 10
    assert counts["GAL-F0002"] == 11
    assert counts[ids["C-1001"]] == 253  # by header; its slug alone would find about 5
    assert counts[ids["K-030"]] == 15
    assert sum(counts.values()) == 4 + 11 + 5 + 2 + 3 + 2 + 9 + 1 + 10 + 1 + 1 + 23 + 5 + 253 + 15


def test_the_stage_counts_are_the_pinned_ones(frozen):
    by_id, _ids, _data, _root = frozen
    assert dict(Counter(a.stage for a in by_id.values())) == {
        None: 44,
        "Requirements": 3,
        "Design": 1,
        "Building": 2,
        "Testing": 2,
        "Delivered": 4,
        "Archived": 3,
    }


def test_the_delivered_set_is_the_pinned_one(frozen):
    by_id, ids, _data, _root = frozen
    delivered = {i for i, a in by_id.items() if a.stage == "Delivered"}
    assert delivered == {"GAL-F0036", "GAL-F0039", "GAL-F0056", ids["K-030"]}


def test_c1001_has_delivery_headings_and_stays_open_because_its_item_is_open(frozen):
    by_id, ids, data, _root = frozen
    c1001 = by_id[ids["C-1001"]]
    assert c1001.delivery_heading is True
    assert (c1001.stage, c1001.state) == ("Testing", "open")
    assert any(i["ref"] == "cpg:C-1001" for i in data["items"])


def test_a_queued_unit_in_the_first_dashboard_ledger_reopens_it(frozen):
    by_id, _ids, data, root = frozen
    assert by_id["GAL-F0056"].stage == "Delivered"
    ledger = "docs/plans/dashboard-coordination.md"
    extra = {"path": ledger, "ledgerStatus": "active", "status": "queued", "needs": None}
    identity = ReadOnlyIdentity(root, REPO / WILIB_REL).load()
    got = {
        a.effort.id: a
        for a in efforts.assess_efforts(root, identity, [*data["units"], extra], data["items"])
    }
    # still Testing (a test plan exists); the stage that was Delivered is simply not reached
    assert (got["GAL-F0056"].stage, got["GAL-F0056"].state) == ("Testing", "open")
    assert got["GAL-F0036"].stage == "Delivered"  # nothing else moved
