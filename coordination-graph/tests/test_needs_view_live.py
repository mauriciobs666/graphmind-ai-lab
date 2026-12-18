"""Live test of `unit --needs` (GAL-F0036): the Cypher of `coordgraph.needs_view` on a real engine, through the
real sync path, on the EPHEMERAL container only. Asserts the states and reasons `test_needs_view.py` asserts offline.
Run with `-m live`; the shared `falkordb-dev` is never contacted.
"""
import os
import uuid
from pathlib import Path

import pytest

from coordgraph.cli import main
from tests.fixtures.live import SHARED_PORTS, falkordb_container  # noqa: F401  (session fixture)

pytestmark = pytest.mark.live

P = "a/docs/plans/p-coordination.md"
Q = "b/docs/plans/q-coordination.md"
O = "c/docs/plans/o-coordination.md"  # archived


def ledger(status: str, rows: str, item: str | None = None, item_col: bool = False) -> str:
    head = f"> **Status:** {status} · **Owner:** `teco` · **Tracks:** —" + (f" · **Item:** `{item}`" if item else "")
    cols = ("| Unit | Item | Owner | Status | Needs | Deliverable |\n|---|---|---|---|---|---|\n" if item_col
            else "| Unit | Owner | Status | Needs | Deliverable |\n|---|---|---|---|---|\n")
    return f"# L\n\n{head}\n\n{cols}{rows}"


P_ROWS = """\
| P1 | coder | **queued** | `q:Q1` | met |
| P2 | coder | **queued** | q:Q2 | unmet |
| P3 | coder | **queued** | q:Q9 | unknown unit |
| P4 | coder | **queued** | P5 | bare label |
| P5 | coder | **accepted** | none | target of P4 |
| P6 | coder | **queued** | o:O1 | archived accepted unit |
| P7 | coder | **queued** | o:O2 | archived unit, unknown status |
| P8 | coder | **queued** |  | no needs recorded |
| P9 | coder | **queued** | q:Q1, q:Q2 | one met, one unmet |
| P10 | coder | **queued** | q:D1 | repeated label: ambiguous |
"""
Q_ROWS = ("| Q1 | coder | **accepted** | none | done |\n| Q2 | coder | **queued** | none | later |\n"
          "| D1 mid | coder | **queued** | none | a |\n| D1 zulu | coder | **queued** | none | b |\n"
          "| D1 alpha | coder | **queued** | none | c |\n")
O_ROWS = "| O1 | coder | **accepted** | none | done |\n| O2 | coder | **blocked (waiting on K-9)** | none | x |\n"


def put(root: Path, rel: str, text: str) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


@pytest.fixture
def synced(falkordb_container, tmp_path, monkeypatch, capsys):  # noqa: F811
    c = falkordb_container
    assert c.host == "127.0.0.1" and c.port not in SHARED_PORTS and c.name.startswith("coordgraph-test-")
    put(tmp_path, P, ledger("active", P_ROWS))
    put(tmp_path, Q, ledger("active", Q_ROWS))
    put(tmp_path, O, ledger("archived", O_ROWS))
    for name, value in (("COORDGRAPH_REPO_ROOT", str(tmp_path)), ("COORDGRAPH_FALKORDB_HOST", c.host),
                        ("COORDGRAPH_FALKORDB_PORT", str(c.port)), ("COORDGRAPH_EPHEMERAL_PORT", str(c.port)),
                        ("COORDGRAPH_KEY", f"t-{uuid.uuid4().hex[:10]}"),
                        ("COORDGRAPH_STATE_DIR", str(tmp_path / ".state"))):
        monkeypatch.setenv(name, value)
    assert main(["bootstrap"]) == 0
    assert main(["sync", "--all"]) == 0
    capsys.readouterr()


def needs(capsys, unit: str, slug: str = "p") -> str:
    capsys.readouterr()
    assert main(["unit", slug, unit, "--needs"]) == 0
    return capsys.readouterr().out


def test_a_met_need_is_ready(synced, capsys):
    out = needs(capsys, "P1")
    assert "    needs: ready" in out and "      q:Q1\tmet" in out


def test_an_unmet_need_blocks_and_names_the_unit_and_its_status(synced, capsys):
    out = needs(capsys, "P2")
    assert "    needs: blocked" in out and "      q:Q2\tunmet\tq:Q2: queued" in out


def test_an_unknown_unit_is_unresolvable(synced, capsys):
    out = needs(capsys, "P3")
    assert "    needs: unresolvable" in out and "      q:Q9\tunresolvable\tno unit Q9" in out


def test_a_bare_label_is_looked_up_in_the_referring_ledger(synced, capsys):
    out = needs(capsys, "P4")
    assert "    needs: ready" in out and "      P5\tmet" in out


def test_a_need_on_an_accepted_unit_of_an_archived_ledger_is_met(synced, capsys):
    out = needs(capsys, "P6")
    assert "    needs: ready" in out and "      o:O1\tmet" in out


def test_a_need_on_an_archived_unit_with_an_unknown_status_reads_the_cell_from_the_file(synced, capsys):
    out = needs(capsys, "P7")
    assert "    needs: unresolvable" in out
    assert "status unknown" in out and "**blocked (waiting on K-9)**" in out and O in out


def test_a_unit_with_no_needs_recorded_is_not_recorded_never_ready(synced, capsys):
    out = needs(capsys, "P8")
    assert "    needs: not-recorded" in out and "needs not recorded" in out and "ready" not in out


def test_an_unmet_need_blocks_even_when_another_is_met(synced, capsys):
    out = needs(capsys, "P9")
    assert "    needs: blocked" in out and "      q:Q1\tmet" in out and "      q:Q2\tunmet" in out


def test_the_ledger_aggregate_counts_units_and_accepted_ones_on_the_engine(synced, tmp_path):
    from coordgraph import needs_view as nv
    from coordgraph import store

    put(tmp_path, "d/docs/plans/r-coordination.md",
        ledger("active", "| R1 | c | **accepted** | none | x |\n| R2 | c | **accepted** | none | x |\n"
                         "| R3 | c | **queued** | none | x |\n").replace("**Tracks:** —", "**Tracks:** — · **Item:** `GAL-F9001`"))
    assert main(["sync", "d/docs/plans/r-coordination.md"]) == 0
    graph = store.connect(os.environ["COORDGRAPH_FALKORDB_HOST"], int(os.environ["COORDGRAPH_FALKORDB_PORT"]),
                          os.environ["COORDGRAPH_KEY"], dict(os.environ))[1]
    reads = nv.NeedReads(graph)
    (row,) = reads.ledgers_carrying({"GAL-F9001"})
    assert (row.path, row.slug, row.doc_status, row.units, row.accepted, row.item_id) == (
        "d/docs/plans/r-coordination.md", "r", "active", 3, 2, "GAL-F9001")
    assert reads.ledgers_carrying({"GAL-F9999"}) == []


def test_an_ambiguous_need_lists_the_keys_in_table_order_not_sorted(synced, capsys):
    out = needs(capsys, "P10")
    assert "    needs: unresolvable" in out
    assert f"ambiguous: {Q}#D1 mid, {Q}#D1 zulu, {Q}#D1 alpha" in out  # table order: neither ascending nor descending


S = "a/docs/plans/s-coordination.md"
T = "b/docs/plans/t-coordination.md"
U = "c/docs/plans/u-coordination.md"


@pytest.fixture
def registry_synced(falkordb_container, tmp_path, monkeypatch, capsys):  # noqa: F811
    """Task-ID and feature-ID needs resolve through a scratch work-item registry (never the repo's)."""
    from wilib import alloc

    from tests.test_views_live import make_registry

    c = falkordb_container
    assert c.host == "127.0.0.1" and c.port not in SHARED_PORTS and c.name.startswith("coordgraph-test-")
    ids = make_registry(tmp_path)  # old/new: one feature before and after a move; task, task2 under it; i3
    ids["feat2"] = alloc.new(tmp_path, "F", parent=ids["i3"], title="unmet feature")
    ids["feat3"] = alloc.new(tmp_path, "F", parent=ids["i3"], title="carried by no ledger")
    needs_ = {"S1": ids["task"], "S2": ids["task2"], "S3": ids["new"], "S4": ids["feat2"], "S5": ids["feat3"]}
    put(tmp_path, S, ledger("active", "".join(f"| {u} | coder | **queued** | {n} | x |\n" for u, n in needs_.items())))
    put(tmp_path, T, ledger("active", f"| T1 | {ids['task']} | coder | **accepted** | none | x |\n"
                                      "| T2 | - | coder | **accepted** | none | x |\n",
                            item=ids["old"], item_col=True))
    put(tmp_path, U, ledger("active", f"| U1 | {ids['task2']} | coder | **queued** | none | x |\n",
                            item=ids["feat2"], item_col=True))
    for name, value in (("COORDGRAPH_REPO_ROOT", str(tmp_path)), ("COORDGRAPH_FALKORDB_HOST", c.host),
                        ("COORDGRAPH_FALKORDB_PORT", str(c.port)), ("COORDGRAPH_EPHEMERAL_PORT", str(c.port)),
                        ("COORDGRAPH_KEY", f"t-{uuid.uuid4().hex[:10]}"),
                        ("COORDGRAPH_STATE_DIR", str(tmp_path / ".state"))):
        monkeypatch.setenv(name, value)
    assert main(["bootstrap"]) == 0
    assert main(["sync", "--all"]) == 0
    capsys.readouterr()
    return ids


def test_a_task_id_need_on_an_accepted_unit_is_met_through_the_item_join(registry_synced, capsys):
    out = needs(capsys, "S1", "s")
    assert "    needs: ready" in out and f"      {registry_synced['task']}\tmet" in out


def test_a_task_id_need_on_a_queued_unit_is_unmet(registry_synced, capsys):
    out = needs(capsys, "S2", "s")
    assert "    needs: blocked" in out and f"      {registry_synced['task2']}\tunmet" in out


def test_a_feature_need_is_met_when_every_carrying_ledger_is_all_accepted_even_through_the_moved_id(
        registry_synced, capsys):
    out = needs(capsys, "S3", "s")  # the need names the NEW id; the ledger's Item: carries the OLD one
    assert registry_synced["new"] != registry_synced["old"]
    assert "    needs: ready" in out and f"      {registry_synced['new']}\tmet" in out


def test_a_feature_need_is_unmet_while_a_carrying_ledger_has_an_unaccepted_unit(registry_synced, capsys):
    out = needs(capsys, "S4", "s")
    assert "    needs: blocked" in out and f"not finished in {U}" in out


def test_a_feature_no_ledger_carries_is_unresolvable(registry_synced, capsys):
    out = needs(capsys, "S5", "s")
    assert "    needs: unresolvable" in out and "no ledger carries" in out
