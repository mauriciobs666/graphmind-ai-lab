"""C-1001 P3 step A5, the walk half: ``READS``/``WRITES`` rows and the doubt rules (``docs/plans/connected-code-graph-p3.md`` §3.1, ``-graph.md`` §6.2).

Worlds are in readable invented names over ``tests/engine_walk_helpers.G``. ``F(name)`` is a function with call sites; ``Access`` edges go from a call site to a
contract point of kind ``data_entity`` (or ``env_var``). A literal access is ``confirmed``; a site whose query text or name is unreadable sits on the
``data:unresolved`` / ``env:unresolved`` point, ``possible``/``runtime-built`` (``ccg/assemble/rows.py``)."""
from __future__ import annotations

import pytest
from engine_walk_helpers import G, MemoryReader

from ccg.engine import bfs, config
from ccg.engine import state as S

POSSIBLE = ("possible", "runtime-built")
DATA, ENV = "data_entity", "env_var"


class World:
    """A graph with the named data points (``label:A``...) and functions that read or write them. A function has one call site per access."""

    def __init__(self, flow=True):
        self.g = G(flow=flow)
        self.n = 0
        for name in ("A", "B", "C"):
            self.g.cp(f"cp{name}", f"label:{name}", kind=DATA)
        self.g.cp("cpU", "data:unresolved", kind=DATA)
        self.g.cp("envX", "env:X", kind=ENV)
        self.g.cp("envY", "env:Y", kind=ENV)
        self.g.cp("envU", "env:unresolved", kind=ENV)

    def fn(self, name, *accesses):
        """``accesses``: ``("reads"|"writes", cp id[, "possible"])``; one call site each. Returns the function's id."""
        self.g.sym(name, path=f"svc/{name}.py")
        for access in accesses:
            verb, cp, *rest = access
            self.n += 1
            cs = self.g.site(f"cs{self.n}_{name}", name, line=3 + self.n, callee=f"q{self.n}", path=f"svc/{name}.py")
            status, reason = POSSIBLE if rest else ("confirmed", "key-match")
            (self.g.reads if verb == "reads" else self.g.writes)(cs, cp, status, reason)
        return name

    def site_of(self, name, i=1):
        return sorted(c["callSiteId"] for c in self.g.rows.nodes["CallSite"] if c["callSiteId"].endswith("_" + name))[i - 1]

    def reader(self):
        return MemoryReader(self.g)

    def impact(self, anchor, **kw):
        return self.listing(anchor, "impact", **kw)

    def depends(self, anchor, **kw):
        return self.listing(anchor, "depends-on", **kw)

    def listing(self, anchor, column, anchor_cp=None, **kw):
        w = bfs.walk(self.reader(), anchor, column=column, anchor_cp=anchor_cp, **kw)
        return w, {i.id: i for i in w.items()}


def brief(items):
    return {k: (i.status, i.reason, i.distance) for k, i in items.items()}


def edges(item):
    return [(s["edge"]["type"], s["edge"]["dir"]) if s["edge"] else None for s in item.chain]


# ---------------------------------------------------------------------------------------------
# B1's four assertions (proposal §5.1), on the shared-state rows.
# ---------------------------------------------------------------------------------------------

@pytest.fixture
def abc():
    w = World()
    w.fn("W", ("writes", "cpA"))
    w.fn("W2", ("writes", "cpA"))
    w.fn("R", ("reads", "cpA"))
    return w


def test_a_changed_writer_lists_its_reader_and_no_other_writer(abc):
    _, items = abc.impact(("Symbol", "W"))
    assert brief(items) == {"R": ("confirmed", None, 1)}
    assert edges(items["R"]) == [None, ("HAS_CALL", "->"), ("WRITES", "->"), ("READS", "<-"), ("HAS_CALL", "<-")]
    assert [s["node"][0] for s in items["R"].chain] == ["Symbol", "CallSite", "ContractPoint", "CallSite", "Symbol"]


def test_the_root_cause_question_from_the_reader_lists_the_writers(abc):
    _, items = abc.depends(("Symbol", "R"))
    assert brief(items) == {"W": ("confirmed", None, 1), "W2": ("confirmed", None, 1)}
    assert edges(items["W"]) == [None, ("HAS_CALL", "->"), ("READS", "->"), ("WRITES", "<-"), ("HAS_CALL", "<-")]


def test_renaming_the_entity_lists_its_reader_and_its_writers(abc):
    _, items = abc.impact(("ContractPoint", "cpA"), anchor_cp=(DATA, "label:A"))
    assert brief(items) == {"R": ("confirmed", None, 1), "W": ("confirmed", None, 1), "W2": ("confirmed", None, 1)}


def test_a_point_anchor_without_its_kind_walks_no_unresolved_root():
    w = World()
    w.fn("R", ("reads", "cpA"))
    w.fn("RD", ("reads", "cpU", "possible"))
    _, items = w.impact(("ContractPoint", "cpA"))
    assert set(items) == {"R"}


# ---------------------------------------------------------------------------------------------
# Doubt: no query site disappears.
# ---------------------------------------------------------------------------------------------

def test_a_literal_writer_lists_an_unresolved_reader_possible_and_chained_from_the_unresolved_point():
    w = World()
    w.fn("WL", ("writes", "cpA"))
    w.fn("RD", ("reads", "cpU", "possible"))
    _, items = w.impact(("Symbol", "WL"))
    assert brief(items) == {"RD": ("possible", "runtime-built", 1)}
    assert items["RD"].chain[0]["node"] == ("ContractPoint", "cpU")
    assert edges(items["RD"]) == [None, ("READS", "<-"), ("HAS_CALL", "<-")]


def test_an_unresolved_writer_lists_the_readers_of_every_point_possible():
    w = World()
    w.fn("WD", ("writes", "cpU", "possible"))
    w.fn("RL", ("reads", "cpA"))
    w.fn("RB", ("reads", "cpB"))
    _, items = w.impact(("Symbol", "WD"))
    assert brief(items) == {"RL": ("possible", "runtime-built", 1), "RB": ("possible", "runtime-built", 1)}
    assert items["RL"].chain[0]["node"][0] == "ContractPoint" and items["RL"].chain[0]["node"][1] in ("cpA",)


def test_depends_on_mirrors_the_unresolved_reader_reaching_every_writer():
    w = World()
    w.fn("RD", ("reads", "cpU", "possible"))
    w.fn("WL", ("writes", "cpA"))
    w.fn("WB", ("writes", "cpB"))
    _, items = w.depends(("Symbol", "RD"))
    assert brief(items) == {"WL": ("possible", "runtime-built", 1), "WB": ("possible", "runtime-built", 1)}


def test_depends_on_mirrors_a_literal_reader_reaching_the_unresolved_writers():
    w = World()
    w.fn("RL", ("reads", "cpA"))
    w.fn("WL", ("writes", "cpA"))
    w.fn("WD", ("writes", "cpU", "possible"))
    _, items = w.depends(("Symbol", "RL"))
    assert brief(items) == {"WL": ("confirmed", None, 1), "WD": ("possible", "runtime-built", 1)}
    assert items["WD"].chain[0]["node"] == ("ContractPoint", "cpU")


def planted_chain_world():
    """A literal writer WA of label A with a literal reader RA, an unknown-verb unresolved site U (on both the reads and the writes of the unresolved point) that
    also writes literal label C, a reader RC of C, and a literal reader RB of the unrelated label B."""
    w = World()
    w.fn("WA", ("writes", "cpA"))
    w.fn("RA", ("reads", "cpA"))
    w.g.sym("U", path="svc/U.py")
    cs = w.g.site("cs_U", "U", line=4, callee="run", path="svc/U.py")
    w.g.reads(cs, "cpU", *POSSIBLE)
    w.g.writes(cs, "cpU", *POSSIBLE)
    w.g.writes(cs, "cpC")
    w.fn("RC", ("reads", "cpC"))
    w.fn("RB", ("reads", "cpB"))
    return w


@pytest.mark.parametrize("anchor, anchor_cp", [(("Symbol", "WA"), None), (("ContractPoint", "cpA"), (DATA, "label:A"))])
def test_the_site_and_the_reader_of_what_it_writes_are_listed_and_the_unrelated_reader_is_not(anchor, anchor_cp):
    w = planted_chain_world()
    _, items = w.impact(anchor, anchor_cp=anchor_cp)
    assert "RB" not in items
    assert items["U"].status == "possible" and items["U"].reason == "runtime-built"
    assert items["RC"].status == "possible" and items["RC"].distance == 2
    assert items["RA"].status == "confirmed"


def test_a_chain_never_passes_through_the_unresolved_point_twice_in_impact():
    w = planted_chain_world()
    wk, items = w.impact(("Symbol", "WA"))
    assert all([s["node"] for s in i.chain].count(("ContractPoint", "cpU")) <= 1 for i in items.values())
    assert "RB" not in items                       # U writes into the unresolved point, which would list every reader


def test_a_chain_never_reads_from_the_unresolved_point_twice_in_depends_on():
    w = World()
    w.fn("R0", ("reads", "cpU", "possible"))
    w.g.sym("V", path="svc/V.py")
    cs = w.g.site("cs_V", "V", line=4, callee="run", path="svc/V.py")
    w.g.writes(cs, "cpA")
    w.g.reads(cs, "cpU", *POSSIBLE)
    w.fn("WZ", ("writes", "cpC"))
    wk, items = w.depends(("Symbol", "R0"))
    assert "V" in items                            # reached as the writer of A once through the unresolved reader
    cpu_hops = lambda i: [s["node"] for s in i.chain].count(("ContractPoint", "cpU"))
    assert all(cpu_hops(i) <= 1 for i in items.values())


def test_the_mark_is_part_of_the_state_so_a_site_reached_another_way_is_expanded_in_full():
    w = World()
    w.g.sym("F", path="svc/F.py")
    cs = w.g.site("cs_F", "F", line=4, callee="run", path="svc/F.py")
    w.g.reads(cs, "cpA")                           # literal: reached unmarked from label A
    w.g.reads(cs, "cpU", *POSSIBLE)                # and unreadable: reached marked from the unresolved root
    wk, items = w.impact(("ContractPoint", "cpA"), anchor_cp=(DATA, "label:A"))
    keys = [k for k in wk.visited if k[:2] == ("CallSite", "cs_F")]
    assert sorted(S.is_marked(k[3]) for k in keys) == [False, True]
    assert items["F"].status == "confirmed"        # the best chain is the unmarked one


def test_calls_and_readable_data_hops_continue_after_an_unresolved_site():
    w = World(flow=False)
    w.g.sym("Caller", path="svc/Caller.py")
    w.fn("RD", ("reads", "cpU", "possible"))
    w.g.site("cs_call", "Caller", line=9, callee="RD", path="svc/Caller.py")
    w.g.calls("cs_call", "RD")
    w.fn("WL", ("writes", "cpA"))
    _, items = w.impact(("Symbol", "WL"), bound=3)
    assert items["Caller"].status == "possible" and items["Caller"].distance == 2


# ---------------------------------------------------------------------------------------------
# A8 stage 2a: a data hop that continues through a site that reads one name and writes another is flow-dependent.
# ---------------------------------------------------------------------------------------------

FLOW_DEPENDENT = ("possible", "flow-dependent")


def join_world(flow=True):
    """``W`` writes A, ``J`` has ONE call site that reads A and writes B (one query that matches A and creates B), ``RB`` reads B, ``RA`` reads A, ``Split`` has two
    sites (one reads A, one writes B), ``Caller`` calls ``RB`` through a resolved call."""
    w = World(flow=flow)
    w.fn("W", ("writes", "cpA"))
    w.fn("RA", ("reads", "cpA"))
    w.fn("RB", ("reads", "cpB"))
    w.g.sym("J", path="svc/J.py")
    cs = w.g.site("cs_J", "J", line=4, callee="run", path="svc/J.py")
    w.g.reads(cs, "cpA")
    w.g.writes(cs, "cpB")
    w.g.sym("Split", path="svc/Split.py")
    w.g.reads(w.g.site("cs_S1", "Split", line=4, callee="q", path="svc/Split.py"), "cpA")
    w.g.writes(w.g.site("cs_S2", "Split", line=6, callee="q", path="svc/Split.py"), "cpB")
    w.g.sym("Caller", path="svc/Caller.py")
    w.g.site("cs_call", "Caller", line=3, callee="RB", path="svc/Caller.py")
    w.g.calls("cs_call", "RB")
    return w


@pytest.mark.parametrize("anchor, anchor_cp", [(("Symbol", "W"), None), (("ContractPoint", "cpA"), (DATA, "label:A"))])
def test_a_reader_of_what_a_site_reads_and_another_name_it_writes_is_flow_dependent_not_confirmed(anchor, anchor_cp):
    _, items = join_world().impact(anchor, anchor_cp=anchor_cp)
    assert items["J"].status == "confirmed" and items["J"].distance == 1           # the site reads A: a first hop stays confirmed
    assert (items["RB"].status, items["RB"].reason, items["RB"].distance) == (*FLOW_DEPENDENT, 2)
    assert edges(items["RB"])[-4:] == [("READS", "<-"), ("WRITES", "->"), ("READS", "<-"), ("HAS_CALL", "<-")]
    wrote = [s for s in items["RB"].chain if s["edge"] and s["edge"]["type"] == "WRITES"][-1]      # the site's own write (with a Symbol anchor, W's write comes first)
    assert wrote["edge"]["status"] == "possible" and wrote["edge"]["reason"] == "flow-dependent"


def test_two_sites_of_one_function_do_not_join_a_read_to_a_write():
    _, items = join_world().impact(("Symbol", "W"))
    assert "Split" in items and items["Split"].status == "confirmed" and items["Split"].distance == 1
    assert items["RB"].reason == "flow-dependent"          # reached through J only: Split's second site is not a continuation


def test_a_chain_through_the_flow_dependent_hop_keeps_the_first_possible_reason_on_to_its_callers():
    _, items = join_world(flow=False).impact(("Symbol", "W"), bound=3)       # the call into a flag-false reader is its own possible hop, a later one
    assert (items["Caller"].status, items["Caller"].reason, items["Caller"].distance) == (*FLOW_DEPENDENT, 3)


def test_a_writer_reached_without_a_read_is_still_confirmed():
    w = join_world()
    _, items = w.impact(("Symbol", "J"))               # a changed function reaches what its own sites write: no read before it
    assert (items["RB"].status, items["RB"].reason, items["RB"].distance) == ("confirmed", None, 1)
    _, items = w.impact(("ContractPoint", "cpB"), anchor_cp=(DATA, "label:B"))
    assert items["RB"].status == "confirmed" and items["J"].status == "confirmed"


def test_a_resolved_call_hop_and_a_read_with_no_write_after_it_stay_confirmed():
    w = World()
    w.g.sym("F", path="svc/F.py")
    w.g.sym("C1", path="svc/C1.py")
    w.g.site("cs_C1", "C1", line=3, callee="F", path="svc/C1.py")
    w.g.calls("cs_C1", "F")
    w.g.reads("cs_C1", "cpA")                                  # C1's call site also reads A: a read with no write after it
    _, items = w.impact(("Symbol", "F"))
    assert brief(items) == {"C1": ("confirmed", None, 1)}
    _, items = w.impact(("ContractPoint", "cpA"), anchor_cp=(DATA, "label:A"))
    assert brief(items) == {"C1": ("confirmed", None, 1)}


def test_a_generic_helper_shared_by_unrelated_callers_joins_nothing():
    """The lift puts a constant query's names on the caller's site; the helper's own site is the unreadable one, so two callers of one helper never join."""
    w = World()
    w.fn("C1", ("reads", "cpA"))
    w.fn("C2", ("writes", "cpB"))
    w.fn("RB", ("reads", "cpB"))
    w.fn("H", ("reads", "cpU", "possible"), ("writes", "cpU", "possible"))
    _, items = w.impact(("ContractPoint", "cpA"), anchor_cp=(DATA, "label:A"))
    assert items["C1"].status == "confirmed" and items["C1"].reason is None
    assert "C2" not in items and "RB" not in items
    assert items["H"].reason == "runtime-built"


def _symbol_anchored_world(via_link):
    """``F`` is the changed function; ``C`` has ONE site that reaches ``F`` (a resolved call, or a ``Link`` for ``F`` as provider) and also writes B; ``RB`` reads B."""
    w = World()
    w.fn("RB", ("reads", "cpB"))
    w.g.sym("F", path="svc/F.py")
    w.g.sym("C", path="svc/C.py")
    w.g.site("cs_C", "C", line=3, callee="F", path="svc/C.py")
    if via_link:
        w.g.link("L1", provider="F")
        w.g.via("cs_C", "L1")
    else:
        w.g.calls("cs_C", "F")
    w.g.writes("cs_C", "cpB")
    return w


@pytest.mark.parametrize("via_link, arrival", [(False, [("CALLS", "<-")]), (True, [("TO", "<-"), ("VIA", "<-")])])
def test_documented_limit_a_symbol_anchored_call_then_write_site_is_still_confirmed_at_distance_2(via_link, arrival):
    """A8 F1, a DOCUMENTED LIMIT, not a verdict: the flow-dependent demotion covers the READS-then-WRITES join only (``_JOIN_ROWS``). A site reached by ``CALLS <-`` or
    ``VIA <-`` that also writes a name keeps its write hop ``confirmed``; widening that is a new walk version (1.6), not made here."""
    _, items = _symbol_anchored_world(via_link).impact(("Symbol", "F"))
    assert (items["RB"].status, items["RB"].reason, items["RB"].distance) == ("confirmed", None, 2)
    assert edges(items["RB"])[1:] == [*arrival, ("WRITES", "->"), ("READS", "<-"), ("HAS_CALL", "<-")]
    assert all(s["edge"]["status"] == "confirmed" for s in items["RB"].chain if s["edge"])


def test_the_join_rule_needs_the_default_table_a_table_given_explicitly_has_no_doubt_rules():
    """M4 guard: the demotion sits behind ``doubt`` (the default table), so a table passed to ``walk`` that holds the same data rows does not pick it up."""
    _, items = join_world().impact(("Symbol", "W"), table=bfs.DEFAULT_ROWS)
    assert (items["RB"].status, items["RB"].reason) == ("confirmed", None)


def test_a_confirmed_link_hop_stays_confirmed():
    w = World()
    w.g.sym("Provider", path="svc/P.py")
    w.g.sym("Consumer", path="svc/C.py")
    w.g.site("cs_c", "Consumer", line=3, callee="get", path="svc/C.py")
    w.g.link("L1", provider="Provider")
    w.g.via("cs_c", "L1")
    _, items = w.impact(("Symbol", "Provider"))
    assert brief(items) == {"Consumer": ("confirmed", None, 1)}


# ---------------------------------------------------------------------------------------------
# Environment values.
# ---------------------------------------------------------------------------------------------

def env_world():
    w = World()
    w.g.entry("e_x", key_path="environment.X", path="compose.yaml")
    w.g.entry("e_y", key_path="environment.Y", path="compose.yaml")
    w.g.writes("e_x", "envX", label="ConfigEntry")
    w.g.writes("e_y", "envY", label="ConfigEntry")
    w.fn("RX", ("reads", "envX"))
    w.fn("RY", ("reads", "envY"))
    w.fn("RU", ("reads", "envU", "possible"))
    return w


def test_a_changed_env_entry_lists_its_reader_and_the_unresolved_reader():
    w = env_world()
    _, items = w.impact(("ConfigEntry", "e_x"))
    assert brief(items) == {"RX": ("confirmed", None, 1), "RU": ("possible", "runtime-built", 1)}


def test_an_env_answer_for_the_name_lists_its_writer_reader_and_the_unresolved_reader():
    w = env_world()
    _, items = w.impact(("ContractPoint", "envX"), anchor_cp=(ENV, "env:X"))
    assert brief(items) == {"RX": ("confirmed", None, 1), "e_x": ("confirmed", None, 1), "RU": ("possible", "runtime-built", 1)}
    assert items["e_x"].kind == "config"


def test_the_reader_of_a_name_reaches_its_entry_and_the_unresolved_reader_reaches_every_entry():
    w = env_world()
    _, mine = w.depends(("Symbol", "RX"))
    assert brief(mine) == {"e_x": ("confirmed", None, 1)}
    _, unresolved = w.depends(("Symbol", "RU"))
    assert brief(unresolved) == {"e_x": ("possible", "runtime-built", 1), "e_y": ("possible", "runtime-built", 1)}


# ---------------------------------------------------------------------------------------------
# The definition: algorithm 1.5.
# ---------------------------------------------------------------------------------------------

def test_the_shipped_walk_is_algorithm_1_5_and_1_3_is_still_the_p1_definition():
    assert bfs.algorithm_version() == "1.5"
    assert bfs.fingerprint(bfs.definition()) == "6565aad1cef8a314a5407e604509fb5f"
    assert bfs.algorithm_version(bfs.definition(bfs.SHIPPED_ROWS, mention_bound=config.MENTION_BOUND)) == "1.3"


def test_the_unresolved_rules_are_part_of_the_definition():
    d = bfs.definition()
    assert "doubt" in d and d["doubt"] == bfs.DOUBT_RULE
    assert {r["id"] for r in d["rows"]} >= {"writer_sites", "reads_in:value", "reads_in:contract", "writes_in:CallSite:contract", "reads_out", "writes_in:CallSite:dep"}
