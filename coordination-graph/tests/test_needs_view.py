"""`unit --needs`: a unit's `Needs` cell reported as met / unmet / unresolvable (GAL-F0036; plan3 3.4, AC-3, AC-4).

Offline: a fake `ro_query` graph answers each statement of `coordgraph.needs_view` by its constant; the
resolution rules themselves are `identity`'s and are tested in `test_identity.py`.
"""
import subprocess
import sys
import textwrap

from coordgraph import needs_view as nv
from coordgraph import views
from coordgraph.cli import build_parser, main
from tests.test_identity import KAIZEN, identity, new
from tests.test_views import FakeGraph, unit_row

X = "a/docs/plans/x-coordination.md"
Y = "b/docs/plans/y-coordination.md"


def need_unit(key, path, slug, unit_key, status, item_id=None, text=None):
    return {"key": key, "ledgerPath": path, "slug": slug, "unitKey": unit_key,
            "unitLabel": unit_key.split()[0], "status": status, "itemId": item_id, "statusText": text}


def needs_row(key, needs, error=None, component="a", slug="x"):
    return {"key": key, "needs": needs, "needsError": error, "component": component, "slug": slug}


def hit(key, path=X, status="queued"):
    return views.UnitHit(path, "active", 1, key, key.split("#")[1], "U", status)


def graph(needs_rows, **answers):
    return FakeGraph({nv.Q_UNIT_NEEDS: needs_rows, **answers})


def status_of(g, key, idn=None, read_cell=None):
    out = nv.needs_for(g, idn or identity(*KAIZEN), [hit(key)], read_cell=read_cell)
    return out[key]


class TestStates:
    def test_a_need_on_an_accepted_unit_of_another_ledger_is_met_and_the_unit_ready(self):
        g = graph([needs_row(f"{X}#U2", ["y:U1"])],
                  **{nv.Q_NEED_UNITS_SLUG: [need_unit(f"{Y}#U1", Y, "y", "U1", "accepted")]})
        s = status_of(g, f"{X}#U2")
        assert s.status.state == "ready" and s.tokens == ("y:U1",)
        assert [r.state for r in s.status.results] == ["met"]

    def test_a_need_on_a_queued_unit_is_unmet_and_blocks_naming_the_unit(self):
        g = graph([needs_row(f"{X}#U2", ["y:U1"])],
                  **{nv.Q_NEED_UNITS_SLUG: [need_unit(f"{Y}#U1", Y, "y", "U1", "queued")]})
        s = status_of(g, f"{X}#U2")
        assert s.status.state == "blocked"
        assert [r.state for r in s.status.results] == ["unmet"]
        assert s.status.reasons == ("y:U1: y:U1: queued",)

    def test_a_need_on_an_unknown_unit_is_unresolvable_and_never_met(self):
        g = graph([needs_row(f"{X}#U2", ["y:U9"])])
        s = status_of(g, f"{X}#U2")
        assert s.status.state == "unresolvable"
        assert "no unit U9" in s.status.reasons[0]

    def test_a_local_label_is_looked_up_in_the_referring_ledger_by_path(self):
        g = graph([needs_row(f"{X}#U2", ["U1"])],
                  **{nv.Q_NEED_UNITS_PATH: [need_unit(f"{X}#U1", X, "x", "U1", "accepted")]})
        assert status_of(g, f"{X}#U2").status.state == "ready"
        (call,) = g.ran(nv.Q_NEED_UNITS_PATH)
        assert call["path"] == X  # the referrer's own path, not a slug

    def test_a_reference_to_a_unit_in_another_ledger_without_its_slug_is_unresolvable(self):
        g = graph([needs_row(f"{X}#U2", ["U7"])])  # U7 exists only in y; a bare label anchors on x
        assert status_of(g, f"{X}#U2").status.state == "unresolvable"

    def test_a_task_id_need_joins_on_every_candidate_and_met_when_the_unit_is_accepted(self):
        idn = identity(*KAIZEN, new("GAL-F0002", "F"), new("GAL-F0002-T01", "T", parent="GAL-F0002"))
        g = graph([needs_row(f"{X}#U2", ["GAL-F0002-T01"])],
                  **{nv.Q_NEED_UNITS_ITEM: [need_unit(f"{Y}#U1", Y, "y", "U1", "accepted", "GAL-F0002-T01")]})
        assert status_of(g, f"{X}#U2", idn).status.state == "ready"
        (call,) = g.ran(nv.Q_NEED_UNITS_ITEM)
        assert "GAL-F0002-T01" in call["candidates"]

    def test_a_feature_need_is_unmet_while_a_carrying_ledger_has_an_unaccepted_unit(self):
        idn = identity(*KAIZEN, new("GAL-F0002", "F"))
        led = {"path": Y, "slug": "y", "docStatus": "active", "units": 2, "accepted": 1,
               "component": "b", "itemId": "GAL-F0002"}
        g = graph([needs_row(f"{X}#U2", ["GAL-F0002"])], **{nv.Q_NEED_LEDGERS: [led]})
        s = status_of(g, f"{X}#U2", idn)
        assert s.status.state == "blocked"
        assert nv.Q_NEED_LEDGERS in [c for c, _ in g.calls]

    def test_an_unmet_need_outranks_an_unresolvable_one(self):
        g = graph([needs_row(f"{X}#U2", ["y:U9", "y:U1"])],
                  **{nv.Q_NEED_UNITS_SLUG: lambda p: [need_unit(f"{Y}#U1", Y, "y", "U1", "queued")]
                     if p["unit"] == "U1" else []})
        assert status_of(g, f"{X}#U2").status.state == "blocked"


class TestEveryCandidateIsAsked:
    """A rename after `wi move` must still join: the read gets the old id, the new id and the uid."""

    def moved(self, type_):
        from tests.test_identity import move

        return identity(*KAIZEN, new("GAL-I04", "I"), new("GAL-I02-F0001", type_, parent="GAL-I02"),
                        move("GAL-I02-F0001", "GAL-I02-F0001", "GAL-I04-F0001", parent="GAL-I04"))

    def test_a_task_need_reads_every_candidate(self):
        g = graph([needs_row(f"{X}#U2", ["GAL-I04-F0001"])])
        status_of(g, f"{X}#U2", self.moved("T"))
        (call,) = g.ran(nv.Q_NEED_UNITS_ITEM)
        assert {"GAL-I02-F0001", "GAL-I04-F0001"} <= set(call["candidates"])

    def test_a_feature_need_reads_every_candidate(self):
        g = graph([needs_row(f"{X}#U2", ["GAL-I04-F0001"])])
        status_of(g, f"{X}#U2", self.moved("F"))
        (call,) = g.ran(nv.Q_NEED_LEDGERS)
        assert {"GAL-I02-F0001", "GAL-I04-F0001"} <= set(call["candidates"])

    def test_every_unit_found_gets_its_own_needs_status(self):
        g = graph([needs_row(f"{X}#U1", []), needs_row(f"{X}#U2", None)])
        out = nv.needs_for(g, identity(), [hit(f"{X}#U1"), hit(f"{X}#U2")])
        assert {k: v.status.state for k, v in out.items()} == {f"{X}#U1": "ready", f"{X}#U2": "not-recorded"}


class TestNotRecorded:
    def test_a_unit_without_a_needs_cell_is_not_recorded_never_ready(self):
        s = status_of(graph([needs_row(f"{X}#U2", None)]), f"{X}#U2")
        assert s.status.state == "not-recorded" and s.tokens == ()

    def test_none_is_an_empty_list_and_the_unit_is_ready(self):
        s = status_of(graph([needs_row(f"{X}#U2", [])]), f"{X}#U2")
        assert s.status.state == "ready" and s.status.results == ()

    def test_a_malformed_cell_carries_the_parser_error_in_the_reason(self):
        err = "empty token in Needs"
        s = status_of(graph([needs_row(f"{X}#U2", None, err)]), f"{X}#U2")
        assert s.status.state == "not-recorded"
        assert err in s.status.reasons[0]

    def test_a_unit_the_graph_keeps_no_needs_row_for_is_not_recorded(self):
        s = status_of(graph([]), f"{X}#U2")  # e.g. archived: no needs mirrored
        assert s.status.state == "not-recorded"


class TestArchivedUnitCell:
    def test_an_unknown_status_in_an_archived_ledger_reads_the_cell_from_the_file(self):
        row = need_unit(f"{Y}#U1", Y, "y", "U1", "unknown")
        g = graph([needs_row(f"{X}#U2", ["y:U1"])], **{nv.Q_NEED_UNITS_SLUG: [row]})
        seen = []
        s = status_of(g, f"{X}#U2", read_cell=lambda u: seen.append(u.key) or "**blocked (K-9)**")
        assert s.status.state == "unresolvable"
        assert "**blocked (K-9)**" in s.status.reasons[0] and seen == [f"{Y}#U1"]

    def test_the_file_reader_returns_the_status_cell_of_the_unit_or_none(self, tmp_path):
        (tmp_path / "a/docs/plans").mkdir(parents=True)
        (tmp_path / X).write_text("# x\n\n> **Status:** archived · **Owner:** `t` · **Tracks:** —\n\n"
                                  "| Unit | Status |\n|---|---|\n| U1 | **blocked (K-9)** |\n")
        read = nv.file_cell_reader(tmp_path)
        row = nv.UnitRow(f"{X}#U1", X, "x", "U1", "U1", "unknown")
        assert read(row) == "**blocked (K-9)**"
        assert read(nv.UnitRow(f"{X}#U8", X, "x", "U8", "U8", "unknown")) is None
        assert read(nv.UnitRow("gone/x.md#U1", "gone/x.md", "x", "U1", "U1", "unknown")) is None


class TestFileReaderContainment:
    """The ledger path comes from a graph row: it must never read outside the repo root."""

    LEDGER = ("# x\n\n> **Status:** archived · **Owner:** `t` · **Tracks:** —\n\n"
              "| Unit | Status |\n|---|---|\n| U1 | **secret cell** |\n")

    def row(self, path):
        return nv.UnitRow(f"{path}#U1", path, "x", "U1", "U1", "unknown")

    def test_a_dot_dot_path_that_leaves_the_root_reads_as_unreadable(self, tmp_path):
        root = tmp_path / "repo"
        root.mkdir()
        (tmp_path / "outside.md").write_text(self.LEDGER)
        assert nv.file_cell_reader(root)(self.row("../outside.md")) is None

    def test_an_absolute_path_reads_as_unreadable(self, tmp_path):
        root = tmp_path / "repo"
        root.mkdir()
        (tmp_path / "outside.md").write_text(self.LEDGER)
        assert nv.file_cell_reader(root)(self.row(str(tmp_path / "outside.md"))) is None

    def test_a_symlink_pointing_outside_reads_as_unreadable(self, tmp_path):
        root = tmp_path / "repo"
        root.mkdir()
        (tmp_path / "outside.md").write_text(self.LEDGER)
        (root / "link.md").symlink_to(tmp_path / "outside.md")
        assert nv.file_cell_reader(root)(self.row("link.md")) is None

    def test_a_file_inside_the_root_is_still_read_even_through_an_inner_dot_dot(self, tmp_path):
        (tmp_path / "d").mkdir()
        (tmp_path / "l.md").write_text(self.LEDGER)
        assert nv.file_cell_reader(tmp_path)(self.row("d/../l.md")) == "**secret cell**"


class TestStatementOrder:
    """`ambiguous: <keys>` lists rows in the engine's order unless the statement fixes it."""

    def test_every_unit_read_orders_by_table_then_row(self):
        for q in (nv.Q_NEED_UNITS_ITEM, nv.Q_NEED_UNITS_SLUG, nv.Q_NEED_UNITS_PATH):
            assert q.rstrip().endswith("ORDER BY u.ledgerPath, u.tableIdx, u.rowIdx"), q

    def test_the_ledger_read_orders_by_path(self):
        assert nv.Q_NEED_LEDGERS.rstrip().endswith("ORDER BY path")


class TestQueries:
    def test_the_needs_read_is_keyed_by_the_hits_and_skipped_for_none(self):
        g = graph([])
        assert nv.needs_for(g, identity(), []) == {}
        assert g.calls == []
        nv.needs_for(g, identity(), [hit(f"{X}#U1"), hit(f"{X}#U2")])
        (call,) = g.ran(nv.Q_UNIT_NEEDS)
        assert sorted(call["keys"]) == [f"{X}#U1", f"{X}#U2"]

    def test_the_referring_ledger_scope_is_its_component_so_a_bare_legacy_need_is_qualified(self):
        from tests.test_identity import MINTED_K065

        idn = identity(*KAIZEN, MINTED_K065)  # falkor-chat:K-065 is minted; cpg:K-065 is not
        g = graph([needs_row(f"{X}#U2", ["K-065"], component="falkor-chat")],
                  **{nv.Q_NEED_UNITS_ITEM: [need_unit(f"{Y}#U1", Y, "y", "U1", "accepted", "GAL-I02-K0042")]})
        assert status_of(g, f"{X}#U2", idn).status.state == "ready"
        other = graph([needs_row(f"{X}#U2", ["K-065"], component="cpg")])
        assert status_of(other, f"{X}#U2", idn).status.state == "unresolvable"


class TestRender:
    def lookup(self, g, key=f"{X}#U2"):
        return views.UnitLookup([hit(key)]), nv.needs_for(g, identity(*KAIZEN), [hit(key)])

    def test_a_blocked_unit_lists_each_token_with_its_state_and_reason(self):
        g = graph([needs_row(f"{X}#U2", ["y:U1", "y:U9"])],
                  **{nv.Q_NEED_UNITS_SLUG: lambda p: [need_unit(f"{Y}#U1", Y, "y", "U1", "queued")]
                     if p["unit"] == "U1" else []})
        lookup, needs = self.lookup(g)
        out = views.render_unit("x", "U2", lookup, set(), needs)
        assert "    needs: blocked" in out
        assert "      y:U1\tunmet\ty:U1: queued" in out
        assert "      y:U9\tunresolvable\tno unit U9" in out

    def test_a_ready_unit_says_ready_and_lists_met_tokens(self):
        g = graph([needs_row(f"{X}#U2", ["y:U1"])],
                  **{nv.Q_NEED_UNITS_SLUG: [need_unit(f"{Y}#U1", Y, "y", "U1", "accepted")]})
        out = views.render_unit("x", "U2", *self.lookup(g)[:1], set(), self.lookup(g)[1])
        assert "    needs: ready" in out and "      y:U1\tmet" in out

    def test_not_recorded_says_what_is_missing(self):
        g = graph([needs_row(f"{X}#U2", None, "empty token")])
        lookup, needs = self.lookup(g)
        out = views.render_unit("x", "U2", lookup, set(), needs)
        assert "    needs: not-recorded" in out and "needs not recorded: empty token" in out

    def test_without_the_flag_the_output_is_exactly_what_it_was(self):
        h = hit(f"{X}#U2")
        assert views.render_unit("x", "U2", views.UnitLookup([h]), set()) == \
            views.render_unit("x", "U2", views.UnitLookup([h]), set(), None)
        assert "needs" not in views.render_unit("x", "U2", views.UnitLookup([h]), set())


class TestCommand:
    def test_the_flag_parses_and_defaults_off(self):
        p = build_parser()
        assert p.parse_args(["unit", "x", "U2", "--needs"]).needs is True
        assert p.parse_args(["unit", "x", "U2"]).needs is False

    def test_the_command_asks_for_needs_only_with_the_flag(self, monkeypatch, tmp_path, capsys):
        from coordgraph import commands_store, drift

        g = FakeGraph({views.Q_UNIT_SLUG: [unit_row(f"{X}#U2", "U2")], nv.Q_UNIT_NEEDS: [
            needs_row(f"{X}#U2", [])]})
        monkeypatch.setattr(commands_store, "_target", lambda args: (None, "k", tmp_path, None, g))
        monkeypatch.setattr(views, "_header", lambda cfg, root, graph, idn: ("HEADER", set()))
        monkeypatch.setattr(drift, "check", lambda *a, **k: None)
        assert main(["unit", "x", "U2"]) == 0
        assert "needs:" not in capsys.readouterr().out and not g.ran(nv.Q_UNIT_NEEDS)
        assert main(["unit", "x", "U2", "--needs"]) == 0
        assert "    needs: ready" in capsys.readouterr().out

    def test_a_failing_needs_read_is_one_line_and_exit_1(self, monkeypatch, tmp_path, capsys):
        from coordgraph import commands_store

        class Broken(FakeGraph):
            def ro_query(self, q, params=None):
                if q == nv.Q_UNIT_NEEDS:
                    raise RuntimeError("engine down")
                return super().ro_query(q, params)

        g = Broken({views.Q_UNIT_SLUG: [unit_row(f"{X}#U2", "U2")]})
        monkeypatch.setattr(commands_store, "_target", lambda args: (None, "k", tmp_path, None, g))
        assert main(["unit", "x", "U2", "--needs"]) == 1
        cap = capsys.readouterr()
        assert cap.out == "" and cap.err.startswith("unit: engine down")

    def test_importing_needs_view_through_the_cli_is_lazy_and_sync_never_loads_it(self):
        code = textwrap.dedent("""
            import sys
            import coordgraph.cli, coordgraph.views, coordgraph.sync, coordgraph.commands_store
            print([m for m in sys.modules if m in ("coordgraph.needs_view", "coordgraph.identity")])
        """)
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                             env={"PYTHONPATH": ".", "PATH": ""}, check=True)
        assert out.stdout.strip() == "[]"
