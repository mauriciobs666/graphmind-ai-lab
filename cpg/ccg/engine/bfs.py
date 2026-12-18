"""The answer engine's walk (C-1001 P1-22): a level-synchronous BFS with a state per frontier entry, driven by a row table that is data.

Contract: ``docs/plans/connected-code-graph-p1-answers.md`` P1-22; the row table of ``docs/plans/connected-code-graph-graph.md`` §6.2 and ``-p0-graph.md`` §3
(states, visited set, cost); ``-answer-spec2.md`` §1.2 (the version is the fingerprint of the walk definition), §3.3 (wiring items), §3.5 (``TO_UNIT``), §4
(depth bound, ``unexplored``), §5; ``-p1-graph.md`` §5 (the reads). The walk reads only through ``ccg.engine.reader.Reader.read(<name>, {"ids": [...]})`` (and
the typed ``bound_of_link``); the reader sorts and bounds, the walk interprets: ``count(x)`` of ``name_in``/``name_out`` decides ``name-match`` versus
``resolution-unverified`` here and nowhere else.

**The table is the walk.** :data:`ROWS` is a tuple of :class:`Row` records; :func:`walk` interprets it and has no edge type, direction, state or increment of its own.
A row added to the code without a table entry cannot exist; a row added to the table changes :func:`definition`, whose fingerprint no longer equals a pinned
:data:`ALGORITHM_VERSIONS` literal, so :func:`algorithm_version` raises (``-answer-spec2.md`` §1.2). The fingerprint cannot see a code change to the cost order,
the ``unexplored`` rule or an adapter that leaves the identifier strings alone; the pinned walk tests hold those.

**Cost** of a chain is ``(possible hops, distance, length, own-possible hops)`` compared in that order, then the predecessor's stable key. **The bounded result is
everything reachable within the bound** (``-answer-spec2.md`` §4.1): at each state the walk keeps every *arrival* that no other arrival dominates (``a`` dominates
``b`` when it has no more possible hops and no greater distance; an equal pair is dominated, so a cycle ends), expands the state once per kept arrival, and shows the
lexicographic minimum of the kept arrivals as ``best``. An :class:`Entry` holds its predecessor's entry object, so every item's chain recomputes to the item's own cost.
The visited set is seeded with the anchor and keyed ``(label, id, state kind, state path)``; with the level guard it stops every cycle (``DATA`` self-edge and
cycles, cond-to-cond ``CONTROLLED_BY``, recursion; F-12, C1).

**Distance** counts inter-function hops (call, link, shared state, config) and steps inside a function count 0 (graph note §6.2). The bound
(``config.DEFAULT_DEPTH_BOUND``) never cuts an increment-0 row; an increment-1 row from an arrival already at the bound is not followed, its stored edges are kept on
that arrival, and :attr:`Walk.unexplored` counts the distinct stored edges of the final kept arrivals (``-answer-spec2.md`` §4.2). **The mention bound** (``config.MENTION_BOUND``,
``config.MENTION_REASONS``; ``docs/plans/connected-code-graph-p1-noise-fix.md`` §4) cuts the same way a hop of any increment whose edge reason is in the mention class and whose arrival would be
past distance 1: a name in prose is a sound first hop and no premise for a second. It is the one rule keyed on a reason, in either column, and part of the shipped definition (``mentionBound``, ``mentionReasons``).

**A config entry reaches only the sites it binds** (``-p1-graph.md`` G7, §5): ``BOUND_BY <-`` enters the ``Link`` in a ``site(siteId)`` state and ``VIA <-`` from it lists
that site's ``CallSite`` only. A ``Link`` is never an anchor (:class:`WalkError`).

**The flow fallback** (P1-23, ``ccg.engine.flow``): a row's ``gate`` names whose unit's ``Unit.flowAvailable`` it needs and its ``labelled`` bit makes a hop on it ``possible``
(``flow-unavailable:<lang>`` when its own edge is confirmed). A hop's cost carries two bits: its status (counts toward the possible hops) and its own edge's status (the
tie-break term after length), which differ exactly on a labelled row. A point's unit is its owner's, joined before a gated row is asked.

Not built here (named, never half-built):
  * the answer builder. Item grouping, distance and the reverse question are ``ccg.engine.group`` (P1-23c); the ``Hop``/``Item`` documents, the ``Link`` evidence (``lifted_of``, ``bound_out``; ``candidate_counts`` reads ``candidate_count``, ``None`` for
    "N unknown", which the builder refuses), ``staleness`` and the stamp are ``ccg.engine.answer_build`` (P1-39b) and ``ccg.engine.staleness`` (P1-39a); the ``site`` hop schema landed in P1-23a.
  * **Rows of graph note §6.2 not walked in P1** (the plan's "as written" is narrowed to these four, each on purpose): depends-on ``BOUND_BY ->`` (a ``Link`` is left only by
    ``TO ->``/``TO_UNIT ->``, spec2 §3.3 V5), depends-on ``CONSUMES ->`` (no item kind carries it), ``VIA ->`` in ``arg(i)`` state (needs ``paramMap``, not stored,
    ``-p1-graph.md`` G12), and from a ``Param``, ``<-`` then ``CALLS <-`` (P5's RCA). Also not walked: ``DEFINED_BY`` (P3 A5 walks ``READS``/``WRITES``, :data:`DATA_ROWS`), ``LAUNCHES``, ``RAN``,
    ``DEPENDS_ON``/``FROM_DEP`` (no P1 hop; ``-answer-spec2.md`` §3), ``MOUNTED_BY``.
  * **The ``arg(i)`` summary is context-insensitive** (accepted for P1, plan P1-22 (4)): a function reached through a ``Ret`` lists every caller of it as a resolved
    ``CALLS <-`` hop, not only the call site the change entered by. Pinned by ``test_a_changed_argument_enters_the_callee_and_its_ret_summary_reaches_the_other_callers``
    (``tests/test_engine_bfs_rows.py``). A flag that flips true needs a call-string row first (a table change and a version bump).
"""
from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ccg import ids as _ids
from ccg.engine import config
from ccg.engine import flow
from ccg.engine import state as S
from ccg.engine.reader import GraphDataError, Reader
from ccg.engine.state import Key, Node, State

IMPACT, DEPENDS_ON = "impact", "depends-on"
COLUMNS = (IMPACT, DEPENDS_ON)

#: the identifier strings of the parts of the definition that are code (``-answer-spec2.md`` §1.2); changing the behaviour behind one means changing the string
COST_ORDER = "possible,distance,length,own-possible,stable-key"
FLOW_FALLBACK = "unit-flag-gates,function-state,labelled-exit-rows"
UNEXPLORED_RULE = "distinct-stored-edges,state-at-bound,increment-1,once"
#: the doubt rules of the data rows (C-1001 P3 A5, ``docs/plans/connected-code-graph-p3.md`` §3.1): a data point reached by a write (impact) or a read (depends-on) also roots the
#: unresolved point of its kind (``unresolved-root``); the unresolved point reached the same way roots every other point of the kind (``every-point``; its first hop is ``possible``); a
#: chain that has passed through the unresolved point never reaches it again (``one-per-chain``). The seeds are walk code, not rows, so this identifier is part of the definition.
DOUBT_RULE = "unresolved-root,every-point,one-per-chain"
#: A8 stage 2a (``docs/plans/connected-code-graph-p3-a8-diagnosis.md``, ``-p3-ml.md`` §4): python flow is unavailable, so a call site that reads one name and writes another does not show the
#: data goes from the one to the other. In impact, the ``WRITES ->`` leaving a call site the walk reached by a ``READS <-`` is ``possible``/:data:`FLOW_DEPENDENT`; a chain takes its weakest hop.
#: (The twin, a ``READS ->`` leaving a site reached by a ``WRITES <-``, is a state the depends-on rows never make: that arrival is in ``end``.) Part of the default definition (``flowDependent``).
FLOW_DEPENDENT = "flow-dependent"
FLOW_DEPENDENT_RULE = "reads-then-writes-at-one-site"
_JOIN_ROWS = {"writes_out:CallSite": "READS"}      # row id -> the type of the edge the walk must have arrived by for the row's hop to be flow-dependent
#: contract kind -> the keyNorm of its unresolved point (``ccg.assemble.rows``). A name still unreadable is a keyless access: the point holds every such site.
UNRESOLVED = {"data_entity": "data:unresolved", "env_var": "env:unresolved"}
UNRESOLVED_NAMES = frozenset(UNRESOLVED.values())

_OWNER = {"CallSite": "HAS_CALL", "Param": "HAS_PARAM", "Ret": "HAS_RETURN", "Cond": "HAS_COND"}
_OWNER_EDGES = frozenset(_OWNER.values())
_LABELS = ("Symbol", "CallSite", "Param", "Ret", "Cond", "Link", "ContractPoint", "ConfigEntry", "Unit")


class WalkError(RuntimeError):
    """The level guard fired, a request is malformed, or no version maps to the walk definition. Names no value read from the graph."""


# ---------------------------------------------------------------------------------------------
# The row table.
# ---------------------------------------------------------------------------------------------

#: the ``where`` tokens the walk branches on (a table field no code reads is not in the table): ``match-path`` (``DATA``: the state's path must overlap the edge's
#: ``fromPath``), ``arg-path`` (only a state whose path names an argument enters), ``site-match`` (a ``Link`` in ``site`` state lists only the ``CallSite`` whose id is the
#: state's path), ``callee-state`` (only a state whose path is ``callee``: a function reached as a callee by a candidate walk's added rows, ``ccg.engine.flow``)
WHERE_TOKENS = ("match-path", "arg-path", "site-match", "callee-state")
#: the to-state tokens: a literal kind, ``path:to`` (the edge's ``toPath``), ``path:arg`` (the entering path, unchanged), ``path:param`` (the index-matched parameter path, none
#: when the parameter is not the one the path names), ``site`` (the ``siteId`` the step carries), ``flow:r`` (the call site reached: ``path r`` when its unit's flag is true,
#: ``value`` when false, a unit with no ``path`` state; ``-answer-spec2.md`` §5), ``end:callee`` (state kind ``end`` with the path ``callee``: the hop state stays ``end``)
TO_TOKENS = ("value", "contract", "end", "end:callee", "key", "function", "flow:r", "path:to", "path:arg", "path:param", "site")
#: reads an adapter issues beyond its row's own: part of the definition (``-answer-spec2.md`` §1.2)
EXTRA_READS = {"consumes_in": ("on_in", "via_in")}


@dataclass(frozen=True)
class Row:
    """One row of the walk definition: from a node of ``src`` in one of ``kinds`` along ``edge`` in ``dir``.

    ``read`` is the reader name (or ``bound_of_link``), ``adapter`` names the code that maps its columns to steps, ``to`` one of :data:`TO_TOKENS`, ``inc`` the
    distance increment, ``where`` one of :data:`WHERE_TOKENS` or empty, ``gate`` one of :data:`ccg.engine.flow.GATES` (whose unit's flag the row needs) and ``labelled``
    whether a hop on it is ``possible``, ``flow-unavailable:<lang>`` when its own edge is confirmed (``-answer-spec2.md`` §5), and ``item`` the item kind (``symbol``) an arrival
    by this row makes beyond the closed rules of :data:`_ITEM_RULES`: the two callee-arrival rows of :data:`V_BOTH_ROWS` carry one (``-p1-ml.md`` §3.5); no row of :data:`ROWS` has one.
    """
    id: str
    column: str
    src: str
    kinds: tuple[str, ...]
    read: str
    adapter: str
    edge: str
    dir: str
    to: str
    inc: int
    where: str = ""
    gate: str = ""
    labelled: bool = False
    item: str = ""

    def record(self) -> dict[str, Any]:
        return {"id": self.id, "column": self.column, "src": self.src, "kinds": list(self.kinds), "read": self.read, "adapter": self.adapter, "edge": self.edge,
                "dir": self.dir, "to": self.to, "inc": self.inc, "where": self.where, "gate": self.gate, "labelled": self.labelled, "item": self.item}


def _build_rows() -> tuple[Row, ...]:
    def R(id, column, src, kinds, read, adapter, edge, dir, dst, to, inc, where="", gate="", labelled=False):   # ``dst`` documents the arriving label; the walk never reads it
        return Row(id, column, src, kinds, read, adapter, edge, dir, to, inc, where, gate, labelled)

    VP = ("value", "path")
    impact = [
        R("calls_in", IMPACT, "Symbol", ("value",), "calls_in", "calls_in", "CALLS", "<-", "CallSite", "flow:r", 1),
        R("name_in", IMPACT, "Symbol", ("value",), "name_in", "name_in", "CALLS_NAME", "<-", "CallSite", "flow:r", 1),
        # the labelled rows leaving ``function`` (``-answer-spec2.md`` §5, both columns): the callers of a function the walk reaches only at call level
        R("calls_in:fn", IMPACT, "Symbol", ("function",), "calls_in", "calls_in", "CALLS", "<-", "CallSite", "flow:r", 1, labelled=True),
        R("name_in:fn", IMPACT, "Symbol", ("function",), "name_in", "name_in", "CALLS_NAME", "<-", "CallSite", "flow:r", 1, labelled=True),
        R("to_in:fn", IMPACT, "Symbol", ("function",), "to_in", "link_in", "TO", "<-", "Link", "value", 0, labelled=True),
        R("to_in:value", IMPACT, "Symbol", ("value",), "to_in", "link_in", "TO", "<-", "Link", "value", 0),
        R("to_in:contract", IMPACT, "Symbol", ("contract",), "to_in", "link_in", "TO", "<-", "Link", "contract", 0),
        R("provides_out", IMPACT, "Symbol", ("key",), "provides_out", "provides_out", "PROVIDES", "->", "ContractPoint", "contract", 0),
        # the arg(i)/Ret rows: a changed argument enters the callee, the index-matched parameter carries it on; the Ret summary is calls_in from a Ret-reached function
        R("arg_calls_out", IMPACT, "CallSite", ("path",), "calls_out", "calls_out", "CALLS", "->", "Symbol", "path:arg", 1, "arg-path", "both:true"),
        R("arg_name_out", IMPACT, "CallSite", ("path",), "name_out", "name_out", "CALLS_NAME", "->", "Symbol", "path:arg", 1, "arg-path", "both:true"),
        R("arg_has_param", IMPACT, "Symbol", ("path",), "has_out:Param", "has_out", "HAS_PARAM", "->", "Param", "path:param", 0, gate="src:true"),
    ]
    for label in ("CallSite", "Param", "Ret", "Cond"):
        # a flag-true unit's function ends the walk (the precise rows decide what else changes), a flag-false unit's is a function reached at call level: ``function``
        impact.append(R(f"owner:{label}", IMPACT, label, VP, f"owner_of:{label}", "owner_of", _OWNER[label], "<-", "Symbol", "value" if label == "Ret" else "end", 0,
                        gate="" if label == "Ret" else "dst:true"))
        if label != "Ret":
            impact.append(R(f"owner:{label}:fn", IMPACT, label, VP, f"owner_of:{label}", "owner_of", _OWNER[label], "<-", "Symbol", "function", 0, gate="dst:false"))
    impact.append(R("owner:CallSite:contract", IMPACT, "CallSite", ("contract",), "owner_of:CallSite", "owner_of", "HAS_CALL", "<-", "Symbol", "end", 0))
    impact += [
        R("data_in:Param", IMPACT, "Param", VP, "data_in:Param", "data_in", "DATA", "<-", "*", "path:to", 0, "match-path", "src:true"),
        R("data_in:CallSite", IMPACT, "CallSite", VP, "data_in:CallSite", "data_in", "DATA", "<-", "*", "path:to", 0, "match-path", "src:true"),
        R("controlled_in", IMPACT, "Cond", VP, "controlled_in", "controlled_in", "CONTROLLED_BY", "<-", "*", "value", 0, gate="src:true"),
        R("via_in:value", IMPACT, "Link", ("value",), "via_in", "via_in", "VIA", "<-", "CallSite", "flow:r", 1),
        R("via_in:contract", IMPACT, "Link", ("contract",), "via_in", "via_in", "VIA", "<-", "CallSite", "contract", 1),
        R("provides_in", IMPACT, "ContractPoint", ("contract",), "provides_in", "provides_in", "PROVIDES", "<-", "Symbol", "contract", 0),
        R("on_in", IMPACT, "ContractPoint", ("contract",), "on_in", "link_in", "ON", "<-", "Link", "contract", 0),
        R("consumes_in", IMPACT, "ContractPoint", ("contract",), "consumes_in", "consumes_in", "CONSUMES", "<-", "CallSite", "contract", 1),
        # a config entry reaches only the sites it binds (-p1-graph.md G7, §5): the Link is entered in a ``site`` state carrying the bound siteId
        R("bound_in", IMPACT, "ConfigEntry", ("value",), "bound_in", "bound_in", "BOUND_BY", "<-", "Link", "site", 1),
        R("via_in:site", IMPACT, "Link", ("site",), "via_in", "via_in", "VIA", "<-", "CallSite", "flow:r", 1, "site-match"),
        R("wiring", IMPACT, "Link", ("value", "contract"), "bound_of_link", "bound_of_link", "BOUND_BY", "->", "ConfigEntry", "end", 1),   # never from a Link a config entry entered: that Link is in ``site`` state
    ]
    depends = [
        R("has_out:CallSite", DEPENDS_ON, "Symbol", ("value",), "has_out:CallSite", "has_out", "HAS_CALL", "->", "CallSite", "value", 0),
        R("has_out:Param", DEPENDS_ON, "Symbol", ("value",), "has_out:Param", "has_out", "HAS_PARAM", "->", "Param", "value", 0),
        R("has_out:Ret", DEPENDS_ON, "Symbol", ("value",), "has_out:Ret", "has_out", "HAS_RETURN", "->", "Ret", "value", 0),
        R("has_out:Cond", DEPENDS_ON, "Symbol", ("value",), "has_out:Cond", "has_out", "HAS_COND", "->", "Cond", "value", 0),
        # a callee in a flag-false unit is a function reached at call level (``function``): the one row leaving it is ``has_out:CallSite:fn``
        R("calls_out", DEPENDS_ON, "CallSite", ("value",), "calls_out", "calls_out", "CALLS", "->", "Symbol", "value", 1, gate="dst:true"),
        R("calls_out:fn", DEPENDS_ON, "CallSite", ("value",), "calls_out", "calls_out", "CALLS", "->", "Symbol", "function", 1, gate="dst:false"),
        R("name_out", DEPENDS_ON, "CallSite", ("value",), "name_out", "name_out", "CALLS_NAME", "->", "Symbol", "value", 1, gate="dst:true"),
        R("name_out:fn", DEPENDS_ON, "CallSite", ("value",), "name_out", "name_out", "CALLS_NAME", "->", "Symbol", "function", 1, gate="dst:false"),
        R("has_out:CallSite:fn", DEPENDS_ON, "Symbol", ("function",), "has_out:CallSite", "has_out", "HAS_CALL", "->", "CallSite", "value", 0, labelled=True),
        R("via_out", DEPENDS_ON, "CallSite", ("value",), "via_out", "via_out", "VIA", "->", "Link", "value", 1),
        R("to_out", DEPENDS_ON, "Link", ("value",), "to_out", "to_out", "TO", "->", "Symbol", "value", 0),
        R("to_unit_out", DEPENDS_ON, "Link", ("value",), "to_unit_out", "to_unit_out", "TO_UNIT", "->", "Unit", "end", 0),
    ]
    for label in ("CallSite", "Ret", "Cond"):
        depends.append(R(f"data_out:{label}", DEPENDS_ON, label, ("value",), f"data_out:{label}", "data_out", "DATA", "->", "*", "value", 0, gate="src:true"))
    for label in ("CallSite", "Ret", "Cond", "Param"):
        depends.append(R(f"controlled_out:{label}", DEPENDS_ON, label, ("value",), f"controlled_out:{label}", "controlled_out", "CONTROLLED_BY", "->", "Cond", "value", 0, gate="src:true"))
    return tuple(impact + depends)


def _build_data_rows() -> tuple[Row, ...]:
    """The ``READS``/``WRITES`` rows of graph note §6.2 (P3 A5). Shared state is one hop of distance 1, counted on the reading side in impact (the writer's own hop is 0) and on the
    writing side in depends-on; a writer reaches readers, never other writers; after the first shared-state hop the walk continues in ``value``."""
    def R(id, column, src, kinds, read, adapter, edge, dir, dst, to, inc):
        return Row(id, column, src, kinds, read, adapter, edge, dir, to, inc)

    return (
        # impact: a changed function reaches the points its call sites write, a changed value at a call site (or a config entry's value) the points it writes; a point reached by a
        # write lists its readers (and not its other writers); the anchor point lists both
        R("writer_sites", IMPACT, "Symbol", ("value",), "writer_sites", "has_writer", "HAS_CALL", "->", "CallSite", "value", 0),
        R("writes_out:CallSite", IMPACT, "CallSite", ("value", "path"), "writes_out:CallSite", "cp_out", "WRITES", "->", "ContractPoint", "value", 0),
        R("writes_out:ConfigEntry", IMPACT, "ConfigEntry", ("value",), "writes_out:ConfigEntry", "cp_out", "WRITES", "->", "ContractPoint", "value", 0),
        R("reads_in:value", IMPACT, "ContractPoint", ("value",), "reads_in", "site_in", "READS", "<-", "CallSite", "value", 1),
        R("reads_in:contract", IMPACT, "ContractPoint", ("contract",), "reads_in", "site_in", "READS", "<-", "CallSite", "value", 1),
        R("writes_in:CallSite:contract", IMPACT, "ContractPoint", ("contract",), "writes_in:CallSite", "site_in", "WRITES", "<-", "CallSite", "contract", 1),
        R("writes_in:ConfigEntry:contract", IMPACT, "ContractPoint", ("contract",), "writes_in:ConfigEntry", "entry_in", "WRITES", "<-", "ConfigEntry", "end", 1),
        # depends-on: a function's call sites read points; a point reached by a read lists its writers (the function holding the site, or the config entry)
        R("reads_out", DEPENDS_ON, "CallSite", ("value",), "reads_out", "cp_out", "READS", "->", "ContractPoint", "value", 0),
        R("writes_in:CallSite:dep", DEPENDS_ON, "ContractPoint", ("value",), "writes_in:CallSite", "site_in", "WRITES", "<-", "CallSite", "end", 1),
        R("writes_in:ConfigEntry:dep", DEPENDS_ON, "ContractPoint", ("value",), "writes_in:ConfigEntry", "entry_in", "WRITES", "<-", "ConfigEntry", "end", 1),
        R("owner:CallSite:dep", DEPENDS_ON, "CallSite", ("end",), "owner_of:CallSite", "owner_of", "HAS_CALL", "<-", "Symbol", "end", 0),
    )


#: the caller-only row table (published ``algorithm.version`` 1.1; the as-built candidate of ``flow.candidate_table``)
ROWS: tuple[Row, ...] = _build_rows()

#: the rows V-both adds (``-answer-spec2.md`` §5's callee run, ``-p1-ml.md`` §3.5): from a function the walk reached only at call level (``function``, distance ``d``), its callees as
#: well as its callers, to the depth bound. ``HAS_CALL ->`` (increment 0) to its call sites (state ``end``), then ``CALLS ->``/``CALLS_NAME ->`` (increment 1) to the callee, an impact item;
#: from a callee so reached the same pair again, so a callee at call depth ``k`` has distance ``d + k``. A callee is in state kind ``end`` with the path ``callee`` (the answer's hop
#: state stays ``end``; ``function`` is not reused), so a callee's own callers are never walked and an ordinary flag-true ``end`` function never expands callees. The callee chain is not
#: flag-gated. Every added hop is labelled; the callee arrival's item kind is the row's own (``Row.item``).
V_BOTH_ROWS: tuple[Row, ...] = (
    Row("has_out:CallSite:fn:both", IMPACT, "Symbol", ("function",), "has_out:CallSite", "has_out", "HAS_CALL", "->", "end", 0, labelled=True),
    Row("has_out:CallSite:callee:both", IMPACT, "Symbol", ("end",), "has_out:CallSite", "has_out", "HAS_CALL", "->", "end", 0, "callee-state", labelled=True),
    Row("calls_out:both", IMPACT, "CallSite", ("end",), "calls_out", "calls_out", "CALLS", "->", "end:callee", 1, labelled=True, item="symbol"),
    Row("name_out:both", IMPACT, "CallSite", ("end",), "name_out", "name_out", "CALLS_NAME", "->", "end:callee", 1, labelled=True, item="symbol"),
)

#: the V-both table (``algorithm.version`` 1.2 as an explicit ``table``; the default walk adds the mention bound and is 1.3): the table P1 ships, the default of :func:`walk` and :func:`definition`
SHIPPED_ROWS: tuple[Row, ...] = ROWS + V_BOTH_ROWS

#: the data rows (P3 A5), and the table the default walk reads: the V-both table plus the data rows, with the mention bound and the doubt rules and the ``flow-dependent`` demotion (``algorithm.version`` 1.5)
DATA_ROWS: tuple[Row, ...] = _build_data_rows()
DEFAULT_ROWS: tuple[Row, ...] = SHIPPED_ROWS + DATA_ROWS


#: the default of ``mention_bound`` (a sentinel, not a bound): the shipped table (``table=None``) takes ``config.MENTION_BOUND``, an explicit table takes none
_SHIPPED_MENTION = object()


def _mention_bound(table: Sequence[Row] | None, mention_bound: Any) -> int | None:
    if mention_bound is _SHIPPED_MENTION:
        return config.MENTION_BOUND if table is None else None
    return mention_bound


def definition(table: Sequence[Row] | None = None, *, bound: int | None = None, mention_bound: Any = _SHIPPED_MENTION, doubt: bool | None = None) -> dict[str, Any]:
    """The walk definition record (``-answer-spec2.md`` §1.2): the table plus one identifier per part that is code, the depth bound (index D3) and, when the walk has one,
    the mention bound and class (``mentionBound``, ``mentionReasons``: ``config.MENTION_BOUND`` and the sorted ``config.MENTION_REASONS`` for the shipped table, none for an explicit one, so ``definition(ROWS)`` is ``1.1`` and
    ``definition(SHIPPED_ROWS)`` is ``1.2``). The default table is :data:`DEFAULT_ROWS` and carries the doubt rules (``doubt``, :data:`DOUBT_RULE`, and ``flowDependent``, :data:`FLOW_DEPENDENT_RULE`; ``1.5``); ``definition(SHIPPED_ROWS,
    mention_bound=config.MENTION_BOUND)`` is the P1 definition ``1.3``. ``doubt`` defaults to whether the table is the default one."""
    rows = DEFAULT_ROWS if table is None else tuple(table)
    mb = _mention_bound(table, mention_bound)
    with_doubt = table is None if doubt is None else doubt
    return {**{"id": "bfs-v1", "rows": [r.record() for r in rows], "items": {c: sorted([*k, v] for k, v in (_item_rules(c) if with_doubt else _ITEM_RULES[c]).items()) for c in COLUMNS},
            "extraReads": {k: list(v) for k, v in sorted(EXTRA_READS.items())}, "costOrder": COST_ORDER, "flowFallback": FLOW_FALLBACK, "unexplored": UNEXPLORED_RULE,
            "depthBound": config.DEFAULT_DEPTH_BOUND if bound is None else bound}, **({} if mb is None else {"mentionBound": mb, "mentionReasons": sorted(config.MENTION_REASONS)}),
            **({"doubt": DOUBT_RULE, "flowDependent": FLOW_DEPENDENT_RULE} if with_doubt else {})}


def fingerprint(record: Mapping[str, Any]) -> str:
    """``ccg.ids.tuple_id`` over the record's canonical JSON."""
    return _ids.tuple_id(["walkDefinition", json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=True)])


#: ``recipe.algorithm.version`` -> the pinned fingerprint of the definition that version names. ``1.1`` is ``definition(ROWS)`` (caller-only), ``1.2`` is ``definition(SHIPPED_ROWS)`` (V-both, P1-23d), ``1.3`` is ``definition(SHIPPED_ROWS, mention_bound=config.MENTION_BOUND)`` (V-both plus the mention bound, ``docs/plans/connected-code-graph-p1-noise-fix.md``), ``1.4`` is the data rows and the doubt rules (P3 A5) before the ``flow-dependent`` demotion (published by P3 runs 1 and 2; its definition is no longer reproducible, the pin is its record), ``1.5`` is ``definition()`` (1.4 plus the demotion, P3 A8 stage 2a). P1-22 pinned ``1.1`` first; P1-23 re-pinned it (the
#: flag gates, the ``function`` state and its labelled rows, ``flow:r``, ``Row.item``; the V-both-only item rules left the shipped record) because no answer carrying ``1.1`` has been emitted on ``main``: the
#: builder (P1-39b, ``ccg.engine.answer_build``) is the first thing that emits it: from its first commit on ``main`` ``1.1`` is published and a change is ``1.2`` (``-answer-spec2.md`` §1.2).
ALGORITHM_VERSIONS: dict[str, str] = {"1.1": "5cf047c14e43da44d0363707d3036080", "1.2": "39e7ab0280ea38fcba30754caa2595b0",
                                    "1.3": "67939d6475b8f414b0489e17a053e0a5", "1.4": "ac6c270c095dc745bc80c0b9c870d394",
                                    "1.5": "6565aad1cef8a314a5407e604509fb5f"}


def algorithm_version(record: Mapping[str, Any] | None = None) -> str:
    """The version whose pinned fingerprint is ``record``'s (the shipped definition when omitted); raises :class:`WalkError` when none maps to it."""
    fp = fingerprint(definition() if record is None else record)
    for version in sorted(ALGORITHM_VERSIONS):
        if ALGORITHM_VERSIONS[version] == fp:
            return version
    raise WalkError("no algorithm version maps to this walk definition")


# ---------------------------------------------------------------------------------------------
# Steps: what an adapter makes of the rows of one read.
# ---------------------------------------------------------------------------------------------

@dataclass
class Step:
    src: str                       # the id asked for (column 0 of every expansion row)
    label: str                     # the arriving node's label
    id: str
    status: str = "confirmed"
    reason: str | None = None
    to_path: str | None = None     # DATA: the edge's toPath
    from_path: str | None = None   # DATA: the edge's fromPath
    facts: dict[str, Any] = field(default_factory=dict)
    src_facts: dict[str, Any] = field(default_factory=dict)
    param: tuple[int, str | None] | None = None   # has_out:Param: (index, name)
    site: str | None = None        # bound_in: the siteId the entry binds


def _bad(name: str) -> GraphDataError:
    return GraphDataError(f"query {name!r} returned a malformed row")


def _s(name: str, v: Any, *, none: bool = False) -> Any:
    if v is None and none:
        return None
    if not isinstance(v, str) or not v:
        raise _bad(name)
    return v


def _path(name: str, v: Any) -> str:
    """An access path: a string, empty only as the ``toPath`` of a ``Cond`` use (``-bundle-spec3.md`` §5.1); an absent one reads as empty (a ``DATA`` edge always has both)."""
    if v is None:
        return ""
    if not isinstance(v, str):
        raise _bad(name)
    return v


def _i(name: str, v: Any, *, none: bool = False) -> Any:
    if v is None and none:
        return None
    if isinstance(v, bool) or not isinstance(v, int):
        raise _bad(name)
    return v


def _status(name: str, status: Any, reason: Any) -> tuple[str, str | None]:
    if status not in ("confirmed", "possible"):
        raise _bad(name)
    if reason is not None and not isinstance(reason, str):
        raise _bad(name)
    if status == "possible" and not reason:
        raise _bad(name)  # a possible hop always says why (FR-8)
    return status, reason


def _rows(reader: Reader, name: str, ids: list[str], arity: int) -> list[tuple]:
    out = []
    for row in reader.read(name, {"ids": ids}):
        if len(row) != arity:
            raise _bad(name)
        out.append(row)
    return out


def _facts(**kw: Any) -> dict[str, Any]:
    return {k: v for k, v in kw.items() if v is not None}


def _site_facts(n: str, r: tuple) -> dict[str, Any]:
    return _facts(repo=_s(n, r[2], none=True), unit=_s(n, r[3], none=True), path=_s(n, r[4], none=True), line=_i(n, r[5], none=True), name=_s(n, r[6], none=True))


def _sym_facts(n: str, r: tuple) -> dict[str, Any]:
    """``symbolId, repoId, unitId, qname, path, lineStart`` from index 1."""
    return _facts(repo=_s(n, r[2], none=True), unit=_s(n, r[3], none=True), name=_s(n, r[4], none=True), path=_s(n, r[5], none=True), line=_i(n, r[6], none=True))


def _link_facts(n: str, kind: Any, status: Any, reason: Any, matcher: Any) -> dict[str, Any]:
    st, rs = _status(n, status, reason)
    return _facts(kind=_s(n, kind, none=True), status=st, reason=rs, matcher=_s(n, matcher, none=True))


Adapter = Callable[[Reader, Row, list[str], Mapping[Node, dict]], list[Step]]


def _calls_in(reader, row, ids, facts):
    n = row.read
    out = []
    for r in _rows(reader, n, ids, 9):
        st, rs = _status(n, r[7], r[8])
        out.append(Step(_s(n, r[0]), "CallSite", _s(n, r[1]), st, rs, facts=_site_facts(n, r)))
    return out


def _candidate_reason(n: str, count: Any) -> str:
    """The one place the ``name_in``/``name_out`` ``count(x)`` column is read (``-p1-graph.md`` §5): ``count(x) > 0`` means the site is resolved elsewhere."""
    c = _i(n, count)
    if c < 0:
        raise _bad(n)
    return "resolution-unverified" if c > 0 else "name-match"


def _name_in(reader, row, ids, facts):
    n = row.read
    return [Step(_s(n, r[0]), "CallSite", _s(n, r[1]), "possible", _candidate_reason(n, r[7]), facts=_site_facts(n, r)) for r in _rows(reader, n, ids, 8)]


def _calls_out(reader, row, ids, facts):
    n = row.read
    out = []
    for r in _rows(reader, n, ids, 9):
        st, rs = _status(n, r[7], r[8])
        out.append(Step(_s(n, r[0]), "Symbol", _s(n, r[1]), st, rs, facts=_sym_facts(n, r)))
    return out


def _name_out(reader, row, ids, facts):
    n = row.read
    return [Step(_s(n, r[0]), "Symbol", _s(n, r[1]), "possible", _candidate_reason(n, r[7]), facts=_sym_facts(n, r)) for r in _rows(reader, n, ids, 8)]


def _data(reader, row, ids, facts):
    n = row.read
    out = []
    for r in _rows(reader, n, ids, 8):
        st, rs = _status(n, r[6], r[7])
        label = _s(n, r[1])
        if label not in _LABELS:
            raise _bad(n)
        out.append(Step(_s(n, r[0]), label, _s(n, r[2]), st, rs, to_path=_path(n, r[5]), from_path=_path(n, r[4]), facts=_facts(line=_i(n, r[3], none=True))))
    return out


def _controlled_in(reader, row, ids, facts):
    n = row.read
    out = []
    for r in _rows(reader, n, ids, 4):
        label = _s(n, r[1])
        if label not in _LABELS:
            raise _bad(n)
        out.append(Step(_s(n, r[0]), label, _s(n, r[2]), facts=_facts(line=_i(n, r[3], none=True))))
    return out


def _controlled_out(reader, row, ids, facts):
    n = row.read
    return [Step(_s(n, r[0]), "Cond", _s(n, r[1]), facts=_facts(line=_i(n, r[2], none=True), code=r[3] if isinstance(r[3], str) else None))
            for r in _rows(reader, n, ids, 4)]


def _link_in(reader, row, ids, facts):
    n = row.read
    out = []
    for r in _rows(reader, n, ids, 6):
        lf = _link_facts(n, r[2], r[3], r[4], r[5])
        out.append(Step(_s(n, r[0]), "Link", _s(n, r[1]), lf["status"], lf.get("reason"), facts=lf))
    return out


def _via_in(reader, row, ids, facts):
    n = row.read
    out = []
    for r in _rows(reader, n, ids, 10):
        st, rs = _status(n, r[7], r[8])
        out.append(Step(_s(n, r[0]), "CallSite", _s(n, r[1]), st, rs, facts={**_site_facts(n, r), **_facts(consumerKey=_s(n, r[9], none=True))}))
    return out


def _consumes_in(reader, row, ids, facts):
    """``CONSUMES <-`` from a contract point, minus the consumers some ``Link`` on that point already reaches by ``VIA`` (those arrive through the ``Link``, which
    carries the evidence); what is left is a consumer no provider matched: found, and reported ``unmatched`` (``-p0-graph.md`` §3.2)."""
    n = row.read
    steps = []
    for r in _rows(reader, n, ids, 9):
        st, rs = _status(n, r[7], r[8])
        steps.append(Step(_s(n, r[0]), "CallSite", _s(n, r[1]), st, rs, facts=_site_facts(n, r)))
    if not steps:
        return steps
    links: dict[str, set[str]] = {}
    for r in _rows(reader, "on_in", ids, 6):
        links.setdefault(_s("on_in", r[0]), set()).add(_s("on_in", r[1]))
    lids = sorted({lid for ls in links.values() for lid in ls})
    matched: set[tuple[str, str]] = set()
    if lids:
        by_link = {}
        for r in _rows(reader, "via_in", lids, 10):
            by_link.setdefault(_s("via_in", r[0]), set()).add(_s("via_in", r[1]))
        matched = {(cp, site) for cp, ls in links.items() for lid in ls for site in by_link.get(lid, ())}
    return [s for s in steps if (s.src, s.id) not in matched]


def _provides_in(reader, row, ids, facts):
    n = row.read
    out = []
    for r in _rows(reader, n, ids, 9):
        st, rs = _status(n, r[7], r[8])
        out.append(Step(_s(n, r[0]), "Symbol", _s(n, r[1]), st, rs, facts=_sym_facts(n, r)))
    return out


def _provides_out(reader, row, ids, facts):
    n = row.read
    out = []
    for r in _rows(reader, n, ids, 6):
        st, rs = _status(n, r[4], r[5])
        out.append(Step(_s(n, r[0]), "ContractPoint", _s(n, r[1]), st, rs, facts=_facts(kind=_s(n, r[2], none=True), name=_s(n, r[3], none=True))))
    return out


def _bound_in(reader, row, ids, facts):
    n = row.read
    out = []
    for r in _rows(reader, n, ids, 7):
        lf = _link_facts(n, r[2], r[3], r[4], None)
        out.append(Step(_s(n, r[0]), "Link", _s(n, r[1]), lf["status"], lf.get("reason"), facts=lf, site=_s(n, r[5])))   # a row with no siteId is malformed
    return out


def _owner_of(reader, row, ids, facts):
    """The owner join (``-p1-graph.md`` §5): the enclosing ``Symbol`` of a point; a point carries no ``repo``/``unit``/``path`` of its own, so the row also
    returns those as the point's facts."""
    n = row.read
    out = []
    for r in _rows(reader, n, ids, 9):
        lend, owned = _i(n, r[7], none=True), r[8]
        if owned is not None and not (isinstance(owned, tuple) and all(isinstance(x, int) and not isinstance(x, bool) for x in owned)):
            raise _bad(n)
        sym = _facts(repo=_s(n, r[2], none=True), unit=_s(n, r[3], none=True), name=_s(n, r[4], none=True), path=_s(n, r[5], none=True),
                     line=_i(n, r[6], none=True), lineEnd=lend, ownedRegions=owned)
        out.append(Step(_s(n, r[0]), "Symbol", _s(n, r[1]), facts=sym, src_facts=_facts(repo=sym.get("repo"), unit=sym.get("unit"), path=sym.get("path"))))
    return out


def _has_out(reader, row, ids, facts):
    n = row.read
    label = n.split(":", 1)[1]
    arity = {"CallSite": 4, "Param": 5, "Ret": 3, "Cond": 4}[label]
    out = []
    for r in _rows(reader, n, ids, arity):
        f = _facts(line=_i(n, r[2], none=True))
        param = None
        if label == "CallSite":
            f.update(_facts(name=_s(n, r[3], none=True)))
        elif label == "Cond":
            f.update(_facts(code=r[3] if isinstance(r[3], str) else None))
        elif label == "Param":
            param = (_i(n, r[3]), _s(n, r[4], none=True))
            f.update(_facts(index=param[0], name=param[1]))
        out.append(Step(_s(n, r[0]), label, _s(n, r[1]), facts=f, param=param))
    return out


def _via_out(reader, row, ids, facts):
    n = row.read
    out = []
    for r in _rows(reader, n, ids, 9):
        lf = _link_facts(n, r[2], r[3], r[4], r[5])
        st, rs = _status(n, r[6], r[7])
        out.append(Step(_s(n, r[0]), "Link", _s(n, r[1]), st, rs, facts={**lf, **_facts(consumerKey=_s(n, r[8], none=True))}))
    return out


def _to_out(reader, row, ids, facts):
    """``TO ->``: the hop's status and reason are the ``Link``'s (``-answer-spec2.md`` §3.3), read from the ``Link`` the walk is standing on."""
    n = row.read
    out = []
    for r in _rows(reader, n, ids, 7):
        lf = facts.get(("Link", _s(n, r[0])), {})
        st, rs = _status(n, lf.get("status"), lf.get("reason"))
        out.append(Step(_s(n, r[0]), "Symbol", _s(n, r[1]), st, rs, facts=_sym_facts(n, r)))
    return out


def _to_unit_out(reader, row, ids, facts):
    """``TO_UNIT ->`` reaches the never-built unit: ``possible``/``target-not-mapped`` whatever the link says (``-answer-spec2.md`` §3.5, the registry row)."""
    n = row.read
    return [Step(_s(n, r[0]), "Unit", _s(n, r[1]), "possible", "target-not-mapped",
                 facts=_facts(repo=_s(n, r[2], none=True), unit=_s(n, r[1]), rootPath=r[3] if isinstance(r[3], str) else None,
                              buildStatus=_s(n, r[4], none=True))) for r in _rows(reader, n, ids, 5)]


def _bound_of_link(reader, row, ids, facts):
    """Wiring items (``-answer-spec2.md`` §3.3): each ``configEntry``-origin ``BOUND_BY`` target of the link, once, with the ``Bound`` of the entry's lowest
    ``(siteId, ord)`` edge (the typed read's first-row pick); the hop's status and reason are the ``Link``'s."""
    out = []
    for t in reader.bound_of_link(ids):
        lf = facts.get(("Link", t.link_id), {})
        st, rs = _status("bound_of_link", lf.get("status"), lf.get("reason"))
        bound = _facts(ord=t.ord, port=t.port, portOrigin=t.port_origin, packId=t.pack_id)
        out.append(Step(t.link_id, "ConfigEntry", t.entry_id, st, rs, facts=_facts(repo=t.repo_id, unit=t.unit_id, path=t.path, line=t.line, keyPath=t.key_path,
                                                                                    bound=bound)))
    return out


def _has_writer(reader, row, ids, facts):
    """``writer_sites``: the call sites of a function that write a point (P3 A5): ``(function, site, line, calleeName)``."""
    n = row.read
    return [Step(_s(n, r[0]), "CallSite", _s(n, r[1]), facts=_facts(line=_i(n, r[2], none=True), name=_s(n, r[3], none=True))) for r in _rows(reader, n, ids, 4)]


def _entry_in(reader, row, ids, facts):
    """``writes_in:ConfigEntry``: ``(point, entry, repo, unit, path, line, keyPath, status, reason)``; a config entry that sets an environment value (P3 A5)."""
    n = row.read
    out = []
    for r in _rows(reader, n, ids, 9):
        st, rs = _status(n, r[7], r[8])
        out.append(Step(_s(n, r[0]), "ConfigEntry", _s(n, r[1]), st, rs,
                        facts=_facts(repo=_s(n, r[2], none=True), unit=_s(n, r[3], none=True), path=_s(n, r[4], none=True), line=_i(n, r[5], none=True), keyPath=_s(n, r[6], none=True))))
    return out


ADAPTERS: dict[str, Adapter] = {
    "calls_in": _calls_in, "name_in": _name_in, "calls_out": _calls_out, "name_out": _name_out, "data_in": _data, "data_out": _data,
    "controlled_in": _controlled_in, "controlled_out": _controlled_out, "link_in": _link_in, "via_in": _via_in, "consumes_in": _consumes_in,
    "provides_in": _provides_in, "provides_out": _provides_out, "bound_in": _bound_in, "owner_of": _owner_of, "has_out": _has_out, "via_out": _via_out,
    "to_out": _to_out, "to_unit_out": _to_unit_out, "bound_of_link": _bound_of_link,
    # P3 A5: the data rows read a site as ``calls_in`` does (its columns are the same), a point as ``provides_out`` does
    "site_in": _calls_in, "cp_out": _provides_out, "has_writer": _has_writer, "entry_in": _entry_in,
}


# ---------------------------------------------------------------------------------------------
# Link evidence the builder reads (not a row of the walk).
# ---------------------------------------------------------------------------------------------

def candidate_counts(reader: Reader, pairs: Sequence[tuple[str, str]]) -> dict[tuple[str, str], int | None]:
    """``N`` of each ``(siteId, linkId)`` ``VIA`` hop: the links of the site's owner that carry the same ``consumerKey``, itself included (``-p1-graph.md`` §5).

    The assembler writes ``consumerKey`` only when it is not null, so an ``unknown-key``/``shell-dynamic`` ``VIA`` edge has none. The linker gives each such site an edge to
    every provider of its own kind, so a keyless edge counts **its own site's** keyless links (the providers that consumer may call), never the owner's other sites'.
    **A pair the read still returns no row for is ``None``, "N unknown", never ``0`` or ``1``** (``docs/reviews/connected-code-graph-p1-21.md`` Pass 2 G1): the read joins the site's
    owner, so a site with no owner returns nothing, and ``1`` would claim "no other candidate" where the answer is "not known". The schema's ``candidateCount`` is ``>= 1`` on every
    ``VIA`` hop, so the builder (``ccg.engine.answer_build``) raises a ``BuildError`` for a ``None``, never defaults it.
    """
    wanted = list(dict.fromkeys(tuple(p) for p in pairs))
    out: dict[tuple[str, str], int | None] = dict.fromkeys(wanted)
    if not wanted:
        return out
    for r in reader.read("candidate_count", {"pairs": [list(p) for p in wanted]}):
        if len(r) != 3:
            raise _bad("candidate_count")
        site, link, n = _s("candidate_count", r[0]), _s("candidate_count", r[1]), _i("candidate_count", r[2])
        if (site, link) not in out or n < 1:       # the count includes the pair's own link, so a row says at least 1
            raise _bad("candidate_count")
        out[(site, link)] = n
    return out


# ---------------------------------------------------------------------------------------------
# The walk.
# ---------------------------------------------------------------------------------------------

Cost = tuple[int, int, int, int]  # (possible hops, distance, length, own-possible hops)


@dataclass(frozen=True)
class Edge:
    type: str
    dir: str  # "<-" against the stored direction, "->" along it
    status: str
    reason: str | None = None
    item: str = ""    # the item kind the row that made this edge adds (never part of the answer's hop)

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"type": self.type, "dir": self.dir, "status": self.status}
        if self.reason:
            out["reason"] = self.reason
        return out

    def sort_key(self) -> tuple:
        return (self.type, self.dir, self.status, self.reason or "")


@dataclass(eq=False)
class Entry:
    """One arrival at a state: the chain's cost, the predecessor's *entry* (captured when the arrival is made, so a chain recomputes to its own cost whatever arrives
    at the predecessor's state later), the edge it arrived by, and the stored edges the bound cut when this arrival was expanded."""
    cost: Cost
    pred: "Entry | None"
    edge: Edge | None
    key: Key
    cuts: frozenset = frozenset()
    doubt: bool = False    # a root seeded for "every point" (P3 A5): its first hop is ``possible``/``runtime-built`` whatever the stored edge says

    @property
    def pred_key(self) -> Key | None:
        return None if self.pred is None else self.pred.key


def _dominates(a: Entry, b: Entry) -> bool:
    """``a`` dominates ``b`` when it has no more possible hops and no greater distance; an equal pair is dominated, so a cycle ends (``-answer-spec2.md`` §4.1)."""
    return a.cost[0] <= b.cost[0] and a.cost[1] <= b.cost[1]


def _chain(entry: Entry) -> list[dict]:
    steps: list[dict] = []
    cur: Entry | None = entry
    while cur is not None:
        steps.append({"node": (cur.key[0], cur.key[1]), "state": (cur.key[2], S.unmark(cur.key[3])), "edge": cur.edge.as_dict() if cur.edge else None})
        cur = cur.pred
    steps.reverse()
    return steps


@dataclass
class Item:
    """One reached thing the column lists: ``symbol`` (impact: a function that holds a reached point; depends-on: a callee or provider), ``config`` (a wiring
    entry) or ``unit`` (a never-built unit). ``chain`` is the best path, anchor first."""
    kind: str
    id: str
    distance: int
    possible_hops: int
    length: int
    chain: list[dict]

    @property
    def status(self) -> str:
        return "possible" if self.possible_hops else "confirmed"

    @property
    def hops(self) -> int:
        return len(self.chain) - 1

    @property
    def via_data(self) -> bool:
        return any(s["edge"] and s["edge"]["type"] == "DATA" for s in self.chain)

    @property
    def reason(self) -> str | None:
        """The reason of the first (nearest the anchor) possible hop; ``None`` for a confirmed item."""
        return next((s["edge"].get("reason") for s in self.chain if s["edge"] and s["edge"]["status"] == "possible"), None)


#: the arriving (label, edge type, direction, state kind) that makes an item, per column; ``*`` matches any state. A candidate walk's added rows add item kinds of their own
#: (``Row.item``).
_ITEM_RULES: dict[str, dict[tuple[str, str, str, str], str]] = {
    IMPACT: {("Symbol", e, "<-", "*"): "symbol" for e in _OWNER_EDGES} | {("ConfigEntry", "BOUND_BY", "->", "*"): "config"},
    DEPENDS_ON: {("Symbol", "CALLS", "->", "*"): "symbol", ("Symbol", "CALLS_NAME", "->", "*"): "symbol", ("Symbol", "TO", "->", "*"): "symbol", ("Unit", "TO_UNIT", "->", "*"): "unit"},
}


#: the item rules the data rows add (P3 A5): a writer config entry is an item (impact from an environment name; depends-on from its reader), and the function holding the writing call site
#: a reader reached (depends-on)
_DATA_ITEM_RULES: dict[str, dict[tuple[str, str, str, str], str]] = {
    IMPACT: {("ConfigEntry", "WRITES", "<-", "*"): "config"},
    DEPENDS_ON: {("Symbol", "HAS_CALL", "<-", "*"): "symbol", ("ConfigEntry", "WRITES", "<-", "*"): "config"},
}


def _item_rules(column: str) -> dict[tuple[str, str, str, str], str]:
    return {**_ITEM_RULES[column], **_DATA_ITEM_RULES[column]}


@dataclass
class Walk:
    """The result. ``arrivals`` holds, per state, every arrival no other arrival dominates (``-answer-spec2.md`` §4.1); ``best`` the lexicographic minimum of them,
    for display. ``cut`` is the union of the cut edges of the final kept arrivals: a dominated arrival's cuts are gone with it."""
    anchor: Key
    column: str
    bound: int
    table: tuple[Row, ...]
    levels: int
    frontier_sizes: list[int]
    visited: set[Key]
    arrivals: dict[Key, list[Entry]]
    best: dict[Key, Entry]
    cut: frozenset[tuple[str, str, str]]
    facts: dict[Node, dict[str, Any]]
    units: dict[str, flow.UnitInfo]   # the flag and language of every unit the walk's gates read
    mention_bound: int | None = None  # the bound the walk applied to a mention hop, none when it applied none
    doubt: bool = False               # whether the walk applied the doubt rules (P3 A5), true for the default table

    @property
    def unexplored(self) -> int:
        """``|E_cut|``: the distinct stored edges the bound cut (``-answer-spec2.md`` §4.2)."""
        return len(self.cut)

    def version(self) -> str:
        """The ``algorithm.version`` of the definition this walk ran, or :class:`WalkError` when no version maps to it."""
        return algorithm_version(definition(self.table, bound=self.bound, mention_bound=self.mention_bound, doubt=self.doubt))

    def flow_langs(self, reader: Reader, facts: Mapping[Node, Mapping[str, Any]]) -> frozenset[str]:
        """The ``Unit.language`` values of the flag-false units hosting a visited code node, the anchor included (``-answer-spec2.md`` §5.1).

        Code nodes are ``Symbol`` and the points (:data:`_POINTS`); ``Link``, ``ConfigEntry``, ``ContractPoint`` and ``Unit`` nodes do not count. ``facts`` (required)
        names each node's unit: the walk's own ``facts`` hold no unit for the anchor unless a gated row left it, so the caller passes the walk's facts merged with the anchor's (the builder's). Fails closed (:class:`GraphDataError`): a
        visited code node with no unit, a unit with no ``Unit`` row, and, for a flag-false unit only, a unit with no language. Units the walk's gates already read are not read again."""
        nodes = sorted({(k[0], k[1]) for k in self.visited if k[0] == "Symbol" or k[0] in _POINTS})
        unit_of = {n: facts.get(n, {}).get("unit") for n in nodes}
        units = flow.Units(reader)
        units.info.update(self.units)
        units.ensure(unit_of.values())
        langs: set[str] = set()
        for n in nodes:
            info = units.get(unit_of[n])
            if not info.flag:
                if info.lang is None:
                    raise GraphDataError("a flag-false unit hosting a visited node has no language, so the flow notice cannot name it")
                langs.add(info.lang)
        return frozenset(langs)

    def chain(self, key: Key) -> list[dict]:
        """The chain of the state's best arrival (its own predecessors, not whatever the predecessors' states hold now)."""
        return _chain(self.best[key])

    def items(self) -> list[Item]:
        """One item per reached thing of the column: listed when some chain within the bound reaches it, on the best such chain; the anchor is never an item, however a
        cycle re-enters it."""
        rules = _item_rules(self.column)
        picked: dict[tuple[str, str], tuple[tuple, Entry, str]] = {}
        for k in sorted(self.arrivals):
            if k[:2] == self.anchor[:2]:
                continue
            for e in self.arrivals[k]:
                kind = (rules.get((k[0], e.edge.type, e.edge.dir, k[2])) or rules.get((k[0], e.edge.type, e.edge.dir, "*")) or e.edge.item or None) if e.edge is not None else None
                if kind is None:
                    continue
                ident = (kind, k[1])
                rank = (e.cost, k, _stable(e.pred_key), e.edge.sort_key())
                if ident not in picked or rank < picked[ident][0]:
                    picked[ident] = (rank, e, kind)
        return [Item(kind, e.key[1], e.cost[1], e.cost[0], e.cost[2], _chain(e)) for _, e, kind in (picked[i] for i in sorted(picked))]


def _stable(key: Key | None) -> str:
    return "" if key is None else json.dumps(key)


def _default_state(label: str) -> State:
    return S.CONTRACT if label == "ContractPoint" else S.VALUE


def _check_request(anchor: Any, state: State, column: Any, bound: Any, level_guard: Any) -> None:
    if not (isinstance(anchor, tuple) and len(anchor) == 2 and anchor[0] in _LABELS and isinstance(anchor[1], str) and anchor[1]):
        raise WalkError("the anchor is a (label, id) pair of a known label")
    if anchor[0] == "Link":
        raise WalkError("a Link is never an anchor (no P1 anchor resolves to one); anchor at its provider, its contract point or a config entry")
    if not (isinstance(state, tuple) and len(state) == 2 and state[0] in S.KINDS and isinstance(state[1], str)):
        raise WalkError("the start state is a (kind, path) pair of a known kind")
    if column not in COLUMNS:
        raise WalkError("the column is impact or depends-on")
    for name, v in (("bound", bound), ("level_guard", level_guard)):
        if isinstance(v, bool) or not isinstance(v, int) or v < 1:
            raise WalkError(f"{name} is a positive integer")


def _edge_id(row: Row, src_id: str, to_id: str) -> tuple[str, str, str]:
    """A stored edge by its type and its two endpoint ids, in the stored direction (dependent first): the compound ``CALLS_NAME`` by its ``CallSite`` and
    ``Symbol`` ends (``-answer-spec2.md`` §4.2)."""
    return (row.edge, to_id, src_id) if row.dir == "<-" else (row.edge, src_id, to_id)


def _to_state(row: Row, step: Step, k: Key, dst: flow.UnitInfo | None) -> State | None:
    t = row.to
    if t == "flow:r":
        return S.path_state("r") if dst is not None and dst.flag else S.VALUE
    if t == "path:to":
        return S.path_state(step.to_path or "")
    if t == "path:arg":
        return S.path_state(k[3])
    if t == "path:param":
        if step.param is None:
            raise WalkError("a param-match row reads a Param")
        p = S.param_path(k[3], step.param[0], step.param[1])
        return None if p is None else S.path_state(p)
    if t == "site":
        return S.site_state(step.site or "")
    if t == "end:callee":
        return ("end", "callee")
    if t in ("value", "contract", "end", "key", "function"):
        return (t, "")
    raise WalkError("unknown to-state token")


def _merge(facts: dict[Node, dict[str, Any]], node: Node, new: Mapping[str, Any]) -> None:
    cur = facts.setdefault(node, {})
    for k, v in new.items():
        cur.setdefault(k, v)


_POINTS = ("CallSite", "Param", "Ret", "Cond")


def _owner_join(reader: Reader, facts: dict[Node, dict[str, Any]], visited: Iterable[Key]) -> None:
    """A point carries no ``repo``/``unit``/``path`` of its own: those are its owner's, read by the owner join for every reached point that lacks them (the walk joins
    the sources of a flag-gated row early, since the gate needs the point's unit; the rest at the end)."""
    visited = list(visited)
    for label in _POINTS:
        need = sorted({k[1] for k in visited if k[0] == label and "unit" not in facts.get((label, k[1]), {})})
        if not need:
            continue
        for r in _owner_of(reader, Row("owner", IMPACT, label, (), f"owner_of:{label}", "owner_of", _OWNER[label], "<-", "Symbol", "end", 0), need, facts):
            _merge(facts, (label, r.src), r.src_facts)


@dataclass
class _Move:
    """``possible`` is the hop's status (it counts toward the chain's possible hops; true on a labelled row), ``own_possible`` its own edge's (the tie-break after
    distance and length); they differ exactly on a labelled row whose own edge is confirmed (``-answer-spec2.md`` §5)."""
    frm: Entry
    row: Row
    step: Step
    to_state: State
    edge: Edge
    possible: bool
    own_possible: bool


def _group_rows(table: Sequence[Row], column: str) -> dict[tuple[str, str], list[Row]]:
    by_group: dict[tuple[str, str], list[Row]] = {}
    for row in table:
        if row.where not in ("", *WHERE_TOKENS):
            raise WalkError("a row names a where-token the walk does not branch on")
        if row.to not in TO_TOKENS:
            raise WalkError("a row names a to-state token the walk does not know")
        if row.column == column:
            for kind in row.kinds:
                by_group.setdefault((row.src, kind), []).append(row)
    return by_group


class _Memo:
    """One expansion's reads: a row pair that shares a read (``owner:X``/``owner:X:fn``, ``calls_out``/``calls_out:fn``) and the early owner join ask the reader once."""

    def __init__(self, reader: Reader):
        self._reader, self._seen = reader, {}

    def read(self, name: str, params: Mapping[str, Any] | None = None) -> list[tuple]:
        key = (name, json.dumps(params, sort_keys=True, default=list))
        if key not in self._seen:
            self._seen[key] = self._reader.read(name, params)
        return self._seen[key]

    def __getattr__(self, name: str):
        return getattr(self._reader, name)


def _unit_id(facts: Mapping[Node, dict[str, Any]], label: str, ident: str) -> str | None:
    return facts.get((label, ident), {}).get("unit")


def _expand(reader: Reader, by_group: Mapping[tuple[str, str], Sequence[Row]], entries: Sequence[Entry], facts: dict[Node, dict[str, Any]],
            units: flow.Units | None = None, doubt: bool = False) -> list[_Move]:
    """Every (arrival, row, step) the rows allow from ``entries``, before the bound: the row semantics, shared with the oracle of ``tests/slice``.

    A row with a ``gate`` is asked only of the sources whose unit's flag opens it, and followed only to the steps whose arriving unit's does (``ccg.engine.flow``); a
    point's unit is its owner's, joined before the row is asked. A ``labelled`` row's hops are ``possible`` (``flow.labelled_edge``).
    """
    units = flow.Units(reader) if units is None else units
    reader = _Memo(reader)
    out: list[_Move] = []
    groups: dict[tuple[str, str], list[Entry]] = {}
    for e in sorted(entries, key=lambda e: (e.key, e.cost, _stable(e.pred_key))):
        groups.setdefault((e.key[0], e.key[2]), []).append(e)
    for (label, kind), group in sorted(groups.items()):
        for row in by_group.get((label, kind), ()):
            use = list(group)
            if row.where == "arg-path":
                use = [e for e in use if S.is_arg_path(S.unmark(e.key[3]))]
            if row.where == "callee-state":
                use = [e for e in use if S.unmark(e.key[3]) == "callee"]
            if not use:
                continue
            needs_src = row.gate in flow.SRC_GATES or row.labelled
            if needs_src:
                if label in _POINTS:
                    _owner_join(reader, facts, (e.key for e in use))
                if any(_unit_id(facts, label, e.key[1]) is None for e in use):
                    raise GraphDataError("a source node that a flow gate reads has no unit (a point with no owner, or a node carrying no unit)")
                units.ensure(_unit_id(facts, label, e.key[1]) for e in use)
                if row.gate in ("src:true", "src:false"):
                    use = [e for e in use if flow.gate_open(row.gate, units.get(_unit_id(facts, label, e.key[1])), None)]
                    if not use:
                        continue
            src: dict[str, list[Entry]] = {}
            for e in use:
                src.setdefault(e.key[1], []).append(e)
            steps = ADAPTERS[row.adapter](reader, row, sorted(src), facts)
            needs_dst = row.gate in flow.DST_GATES or row.to == "flow:r"
            if needs_dst:
                units.ensure(s.facts.get("unit") for s in steps)
            for step in steps:
                if step.src not in src:
                    raise GraphDataError(f"query {row.read!r} returned a row for an id it was not asked")
                src_info = units.get(_unit_id(facts, label, step.src)) if needs_src else None
                dst_info = units.get(step.facts.get("unit")) if needs_dst else None
                if not flow.gate_open(row.gate, src_info, dst_info):
                    continue
                _merge(facts, (step.label, step.id), step.facts)
                if step.src_facts:
                    _merge(facts, (label, step.src), step.src_facts)
                own_possible = step.status == "possible"
                status, reason = step.status, step.reason
                if row.labelled:
                    status, reason = flow.labelled_edge(step.status, step.reason, flow.labelled_lang(src_info, dst_info))
                edge = Edge(row.edge, row.dir, status, reason, row.item)
                arrives_unresolved = doubt and step.label == "ContractPoint" and step.facts.get("name") in UNRESOLVED_NAMES
                for e in src[step.src]:
                    path = S.unmark(e.key[3])
                    marked = S.is_marked(e.key[3])
                    if row.where == "match-path" and not S.data_edge_matches((e.key[2], path), step.from_path or ""):
                        continue
                    if row.where == "site-match" and step.id != path:
                        continue
                    if arrives_unresolved and marked:
                        continue       # one unreadable query per chain: a chain that has passed through the unresolved point is not followed into it again
                    to_state = _to_state(row, step, (*e.key[:3], path), dst_info)
                    if to_state is None:
                        continue
                    if doubt and (marked or arrives_unresolved):
                        to_state = (to_state[0], S.mark(to_state[1]))
                    mv_edge, mv_possible, mv_own = edge, status == "possible", own_possible
                    if doubt and e.edge is not None and _JOIN_ROWS.get(row.id) == e.edge.type:   # a site that reads one name and writes another: no flow shows the one reaches the other
                        mv_edge, mv_possible, mv_own = Edge(row.edge, row.dir, "possible", FLOW_DEPENDENT, row.item), True, True
                    if e.doubt and not mv_possible:        # a root seeded for "every point": the first hop is a guess, said as one
                        mv_edge, mv_possible, mv_own = Edge(row.edge, row.dir, "possible", "runtime-built", row.item), True, True
                    out.append(_Move(e, row, step, to_state, mv_edge, mv_possible, mv_own))
    return out


class _Doubt:
    """The unresolved roots of one walk (P3 A5, :data:`DOUBT_RULE`): where a data point reached by a write (impact) or a read (depends-on) also roots the unresolved point of its kind,
    and where the unresolved point so reached roots every other point of the kind. A root is an entry with no predecessor, so an item's chain starts at it (the answer lets a
    ``runtime-built-access`` member start at a data point, ``ccg.answer`` V4). Each read is made once per walk, through ``reader.read``."""

    def __init__(self, reader: Reader, facts: dict[Node, dict[str, Any]], column: str):
        self.reader, self.facts = reader, facts
        self.arrival = ("WRITES", "->") if column == IMPACT else ("READS", "->")
        self._unresolved: dict[str, tuple[str, str] | None] = {}
        self._all: dict[str, list[tuple[str, str]]] = {}

    def unresolved(self, kind: str) -> tuple[str, str] | None:
        """``(cpId, keyNorm)`` of the unresolved point of ``kind``, ``None`` when the graph holds none."""
        if kind not in self._unresolved:
            name = UNRESOLVED[kind]
            rows = [r for r in self.reader.read("cp_by_key", {"key": name}) if len(r) == 3 and r[1] == kind and r[2] == name and isinstance(r[0], str)]
            self._unresolved[kind] = (rows[0][0], name) if rows else None
        return self._unresolved[kind]

    def points(self, kind: str) -> list[tuple[str, str]]:
        """Every point of ``kind`` but its unresolved one: ``(cpId, keyNorm)``, in order."""
        if kind not in self._all:
            skip = UNRESOLVED[kind]
            self._all[kind] = [(r[0], r[1]) for r in self.reader.read("cp_keys", {"kind": kind}) if len(r) == 2 and isinstance(r[0], str) and r[1] != skip]
        return self._all[kind]

    def _root(self, cp: tuple[str, str], kind: str, state: State, cost: Cost, doubt: bool) -> Entry:
        _merge(self.facts, ("ContractPoint", cp[0]), {"kind": kind, "name": cp[1]})
        return Entry(cost, None, None, ("ContractPoint", cp[0], state[0], S.mark(state[1])), doubt=doubt)

    def anchor_roots(self, anchor: Node, state: State, anchor_cp: tuple[str, str] | None) -> list[Entry]:
        """The impact of a data point lists every site on its kind's unresolved point (readers and writers): the root in the anchor's own state."""
        if anchor_cp is None or anchor[0] != "ContractPoint" or anchor_cp[0] not in UNRESOLVED or anchor_cp[1] == UNRESOLVED[anchor_cp[0]]:
            return []
        u = self.unresolved(anchor_cp[0])
        return [] if u is None or self.arrival[0] != "WRITES" else [self._root(u, anchor_cp[0], state, (0, 0, 0, 0), False)]

    def seeds(self, e: Entry) -> list[Entry]:
        """The roots an arrival adds: none unless ``e`` is a data point reached by this column's shared-state hop in ``value`` state."""
        if e.edge is None or (e.edge.type, e.edge.dir) != self.arrival or e.key[0] != "ContractPoint" or e.key[2] != "value":
            return []
        f = self.facts.get(("ContractPoint", e.key[1]), {})
        kind, name = f.get("kind"), f.get("name")
        if kind not in UNRESOLVED:
            return []
        cost: Cost = (0, e.cost[1], e.cost[2], 0)
        if name == UNRESOLVED[kind]:
            return [self._root(p, kind, S.VALUE, cost, True) for p in self.points(kind)]
        u = self.unresolved(kind)
        return [] if u is None or S.is_marked(e.key[3]) else [self._root(u, kind, S.VALUE, cost, False)]


def _keep(kept: dict[Key, list[Entry]], new: Entry) -> bool:
    """Add ``new`` to the arrivals of its state unless one dominates it; drops the arrivals it dominates. ``True`` when it was kept."""
    mine = kept.setdefault(new.key, [])
    if any(_dominates(a, new) for a in mine):
        return False
    mine[:] = [a for a in mine if not _dominates(new, a)]
    mine.append(new)
    return True


def walk(reader: Reader, anchor: Node, state: State | None = None, *, column: str = IMPACT, bound: int | None = None, table: Sequence[Row] | None = None,
         level_guard: int | None = None, mention_bound: Any = _SHIPPED_MENTION, anchor_cp: tuple[str, str] | None = None) -> Walk:
    """Level-synchronous BFS from ``anchor`` in ``state`` over ``table`` (the default :data:`DEFAULT_ROWS` by default).

    **The doubt rules** (the default table only; :data:`DOUBT_RULE`): a data point reached by a write (impact) or a read (depends-on) also roots the unresolved point of its kind, the unresolved
    point so reached roots every other point of the kind, and a chain through the unresolved point never passes through it again (the mark, ``ccg.engine.state.MARK``, is part of the
    state). ``anchor_cp`` is ``(kind, keyNorm)`` of a contract-point anchor, which the walk cannot read from its id: a data point anchored in impact roots the unresolved point of its kind.

    ``bound`` defaults to ``config.DEFAULT_DEPTH_BOUND`` and ``level_guard`` to ``config.LEVEL_GUARD``; a walk that needs more levels raises :class:`WalkError`
    rather than looping or truncating. A variant ``table`` is walked as given; only the shipped one has a version (:meth:`Walk.version`).

    **The mention bound** (``config.MENTION_BOUND``, ``MENTION_REASONS``): a hop whose edge reason is in the mention class is followed only while its arrival distance is at most
    ``min(bound, mention_bound)``, whatever its increment, and a hop past it is cut like a bound cut (counted in :attr:`Walk.unexplored`, never dropped silently). The rule is
    by reason alone, in either column. ``mention_bound`` defaults to ``config.MENTION_BOUND`` for the shipped table and to none for an explicit ``table`` (so a variant walk
    and ``definition(ROWS)``/``definition(SHIPPED_ROWS)`` keep their published versions); ``None`` turns the rule off.

    The bounded result is everything reachable within the bound (``-answer-spec2.md`` §4.1): at each state the walk keeps every arrival no other arrival dominates
    on ``(possible hops, distance)`` and expands the state once per kept arrival.
    **A missing point anchor raises** :class:`GraphDataError` (the flow gate reads the anchor's unit and finds none). A missing ``Symbol``, ``ContractPoint`` or ``ConfigEntry`` anchor does
    not: no gated row leaves it, so the walk is empty. An anchor comes from the resolver over the same snapshot, so a missing one is a stale-snapshot race: the builder re-reads
    the anchor and reports a build error, never a "no impact" answer (``ccg.engine.answer_build``).
    """
    bound = config.DEFAULT_DEPTH_BOUND if bound is None else bound
    level_guard = config.LEVEL_GUARD if level_guard is None else level_guard
    state = _default_state(anchor[0]) if state is None and isinstance(anchor, tuple) and anchor else state
    _check_request(anchor, state, column, bound, level_guard)
    mention_bound = _mention_bound(table, mention_bound)
    rows_table = DEFAULT_ROWS if table is None else tuple(table)
    by_group = _group_rows(rows_table, column)
    doubt = table is None

    start: Key = (anchor[0], anchor[1], state[0], state[1])
    root = Entry((0, 0, 0, 0), None, None, start)
    kept: dict[Key, list[Entry]] = {start: [root]}
    facts: dict[Node, dict[str, Any]] = {}
    units = flow.Units(reader)
    frontier: list[Entry] = [root]
    seeder = _Doubt(reader, facts, column) if doubt else None
    for seed in seeder.anchor_roots(anchor, state, anchor_cp) if seeder else ():
        if _keep(kept, seed):
            frontier.append(seed)
    sizes: list[int] = []
    level = 0
    while frontier:
        level += 1
        if level > level_guard:
            raise WalkError(f"the walk exceeded {level_guard} levels (a cycle the visited set did not stop?)")
        sizes.append(len(frontier))
        cuts: dict[int, set[tuple[str, str, str]]] = {}
        cands: dict[Key, list[tuple]] = {}
        for mv in _expand(reader, by_group, frontier, facts, units, doubt):
            base = mv.frm.cost
            limit = bound if mention_bound is None or mv.edge.reason not in config.MENTION_REASONS else min(bound, mention_bound)
            if base[1] + mv.row.inc > limit:
                cuts.setdefault(id(mv.frm), set()).add(_edge_id(mv.row, mv.frm.key[1], mv.step.id))
                continue
            # the hop's status counts toward the possible hops, its own edge's toward the tie-break after length: they differ on a labelled row (``-answer-spec2.md`` §5)
            cost: Cost = (base[0] + mv.possible, base[1] + mv.row.inc, level, base[3] + mv.own_possible)
            key: Key = (mv.step.label, mv.step.id, mv.to_state[0], mv.to_state[1])
            cands.setdefault(key, []).append((cost, _stable(mv.frm.key), mv.edge.sort_key(), mv.frm, mv.edge))
        for e in frontier:
            e.cuts = frozenset(cuts.get(id(e), ()))
        nxt: list[Entry] = []
        for key in sorted(cands):
            for cost, _, _, frm, edge in sorted(cands[key], key=lambda c: c[:3]):
                new = Entry(cost, frm, edge, key)
                if _keep(kept, new):
                    nxt.append(new)
        if seeder is not None:
            for e in [x for x in nxt if any(y is x for y in kept[x.key])]:
                for seed in seeder.seeds(e):
                    if _keep(kept, seed):
                        nxt.append(seed)
        frontier = [e for e in nxt if any(x is e for x in kept[e.key])]
    visited = set(kept)
    _owner_join(reader, facts, visited)
    best = {k: min(lst, key=lambda e: (e.cost, _stable(e.pred_key), e.edge.sort_key() if e.edge else ())) for k, lst in kept.items()}
    cut = frozenset().union(*(e.cuts for lst in kept.values() for e in lst))
    return Walk(start, column, bound, rows_table, level, sizes, visited, kept, best, cut, facts, units.info, mention_bound, doubt)
