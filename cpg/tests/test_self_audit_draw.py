"""P1-05 5d: the recorded draw for the `self` rule's hand audit (`tests/data/p1_05_5d_self_audit_draw.json`).

The audit itself is the `data-scientist`'s independent gate (plan § 5d, "`self` rule acceptance"); this only pins that the file the
auditor starts from is the pinned draw: `random.Random(20261119).sample` over the sorted population, at a recorded commit, with the
script and normalizer it was rebuilt with. It does not (and cannot) re-derive the population without the rebuilt bundles.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path

from extractors.joern import run
from extractors.joern.normalize import assemble_bundle

DRAW = json.loads((Path(__file__).resolve().parent / "data" / "p1_05_5d_self_audit_draw.json").read_text(encoding="utf-8"))


def test_the_drawn_ids_are_the_seeded_sample_of_the_sorted_population():
    pop = DRAW["populationIds"]
    assert pop == sorted(pop) and len(set(pop)) == len(pop) == DRAW["population"]
    assert [d["callSiteId"] for d in DRAW["drawn"]] == random.Random(DRAW["seed"]).sample(pop, DRAW["drawSize"])
    assert DRAW["seed"] == 20261119 and DRAW["drawSize"] == len(DRAW["drawn"]) == 30 == len({d["callSiteId"] for d in DRAW["drawn"]})


def test_the_population_is_the_sum_of_the_per_unit_counts():
    assert sum(u["selfResolved"] for u in DRAW["units"].values()) == DRAW["population"]
    assert all(d["unitId"] in DRAW["units"] for d in DRAW["drawn"])


def test_the_draw_names_the_commit_the_script_and_the_normalizer_it_was_rebuilt_with():
    assert re.fullmatch(r"[0-9a-f]{40}", DRAW["builtCommit"])
    assert DRAW["restamps"][-1]["check"]["normalizerVersion"] == assemble_bundle.NORMALIZER_VERSION
    stamps = [DRAW["extractScriptSha256"]] + [r["extractScriptSha256"] for r in DRAW.get("restamps", ())][-1:]
    assert hashlib.sha256(run.EXTRACT_SC.read_bytes()).hexdigest() in stamps, \
        "extract.sc changed since the draw and its latest restamp: recompute the population at builtCommit (ids are content hashes); "\
        "the same ids and counts add a `restamps` entry, other ones need a redraw"


def test_a_restamp_records_a_check_that_found_the_drawn_population_unchanged():
    """A restamp is not a new hash alone: it holds what a fresh parse at `builtCommit` gave, and that must be the record's."""
    assert DRAW["restamps"]
    for r in DRAW["restamps"]:
        assert re.fullmatch(r"[0-9a-f]{64}", r["extractScriptSha256"]) and r["reason"].strip()
        check = r["check"]
        made_at = DRAW["restamps"][-1]["check"]["normalizerVersion"] if r is DRAW["restamps"][-1] else DRAW["normalizerVersion"]
        assert check["builtCommit"] == DRAW["builtCommit"] and check["normalizerVersion"] == made_at
        assert check["population"] == DRAW["population"]
        assert check["populationIdsSha256"] == hashlib.sha256("\n".join(DRAW["populationIds"]).encode()).hexdigest()
        assert check["units"] == {k: {f: u[f] for f in ("selfResolved", "nameLinkedDemoted")} for k, u in DRAW["units"].items()}


def test_every_drawn_row_is_a_self_call_to_a_method_of_the_enclosing_class():
    for d in DRAW["drawn"]:
        cls = d["enclosing"].rsplit(".", 1)[0]                           # `path::Class.method` -> `path::Class`
        assert d["confirmedTarget"] == f"{cls}.{d['callee']}", d
        assert d["path"] == d["enclosing"].split("::")[0] and d["line"] > 0


def test_the_draw_was_remade_over_the_p1_50_population_and_keeps_the_previous_one_beside_it():
    """P1-50: the same seed over the new population (the self rule counts the unit's definers); the earlier draw (normalizer 0.6, 511 sites) stays under
    `previous`, and the site the first draw held although an in-unit test double overrides its method is in neither the new population nor the new draw."""
    prev = DRAW["previous"]
    assert prev["normalizerVersion"] == "0.6" and prev["population"] == len(prev["populationIds"]) == 511 and len(prev["drawn"]) == 30
    assert "a118e830a3fd791d5a6b2c9e6f2cf705" in prev["populationIds"]
    assert "a118e830a3fd791d5a6b2c9e6f2cf705" not in DRAW["populationIds"] and DRAW["population"] == 379
    assert {d["callSiteId"] for d in DRAW["drawn"]} <= set(DRAW["populationIds"]) and prev["seed"] == DRAW["seed"]
    assert {u["rootPath"]: u["selfResolved"] for u in DRAW["units"].values() if u["selfResolved"]} == {
        "claude": 9, "falkor-chat/server": 147, "mcp-monitor": 7, "salesperson": 17, "model-bench": 22, "skills": 11, "decision-models": 166}
    assert set(DRAW["populationIds"]) <= set(prev["populationIds"])          # the rule only narrowed: ids are content hashes of unchanged call sites


def test_the_name_linked_demotions_over_all_units_total_3694():
    """P1-50 Done-when 2: the total of sites that lost a target to the type rule (the `self` rule's population is the 379 of them that kept one)."""
    assert sum(u["nameLinkedDemoted"] for u in DRAW["units"].values()) == 3694
    assert DRAW["units"]["0fb899742d4d3687495c30357ca16253"]["nameLinkedDemoted"] == 1333     # falkor-chat/server, pinned at its own row in the slice tier
