# Connected code graph P1: AC-5 re-gate feasibility from the custodian root (counts)

> **Status:** archived · **Owner:** `qa-engineer` · **Tracks:** C-1001 (P1 close-out)

CPG: not applicable — a custodian count over eval data with read-only library calls; no code-level analysis.

Authority: the stakeholder's "Triage, then decide" for the failed gate at `ac5-gate-1-r4`; rules: prereg `docs/plans/connected-code-graph-p1-closeout-prereg.md` "Successors". Counts only; no item, id or shape letter printed. No scoring verb, no run, no read of the R4 run file (so the missed anchors are not used; the dependence check below is independent of which anchors missed). Script: session scratchpad `regate_feas.py` (read-only library calls: `split_manifest.split`, `gate.withheld_counts`, `gate.item_withheld_shape`).

## Re-gate feasibility (counts)

**Verdict: not feasible from what the custodian root holds.** The fresh pool can supply at most 23 scored counting items against the floor of 35, and the one fresh stratum with volume, scripts, would breach the 25% cap on its own.

| Quantity | Count |
|---|---|
| In-scope records of the match file | 419 |
| In-scope records on no `heldout2` list and not in dev (the only possible new fresh draw inside the root) | **0** (http 0, mcp 0, scripts 0, any stratum 0) |
| `heldout2/ac5-reserve.jsonl` (the only unexposed pool) | 35 items, all counting: scripts 25, http 5, wiring 4, mcp 1 |
| Reserve clusters (original S47 cluster ids) | 23 (scripts-primary 18, http-primary 4, wiring-primary 1); 0 overlap with the 52 clusters of the three gated lists (so none in c = 44); 0 contacted |
| Reserve scripts items / clusters | 25 / 19 |
| Reserve clusters whose served set touches any held cluster (so a missed cluster moving to dev, plus the served-anchor rule, could pull them to dev) | **0** (0 touching a held scripts cluster): no reserve cluster is lost to the missed-cluster moves |
| Gated strata (flow flag false): http, mcp, scripts; wiring and flow withheld by decision | reserve wiring 4 items are not scorable |
| Reserve scripts counting items before exclusion / withheld by Q8 shape | 25 / (shape count held back: held-out-derived, relayed to `teco` and the stakeholder only) |
| Cap: refuses above 25% of the fresh counting scripts items | 6.25 of 25; whether this pool passes is stated to `teco` and the stakeholder only |
| Reserve scripts kept after exclusion (items = counting) / their clusters | 17 / 11 |
| Fresh scorable pool: scripts 17 + http 5 + mcp 1 | **23 counting items** (clusters: 11 scripts + the http/mcp reserve clusters; at most 15 http/mcp/scripts reserve clusters, all outside c) |
| Floor (`FRESH_FLOOR`) | 35 counting items on fresh clusters over the scored set |

Reading:

- **Whole pool vs floor:** promoting every reserve cluster (the maximum, `promote_reserve`) gives 23 scorable fresh counting items, 12 short of 35 (the 4 wiring items do not count: wiring is withheld by decision). No smaller draw from the root can satisfy the floor: the smallest draw that does is "all of it plus 12 more", and the pool has no "plus".
- **Cap on the reserve alone:** the shape count of the reserve scripts items is held back from this document (held-out-derived; the prereg gives builders no shape count before the ask). It is relayed to `teco` and the stakeholder, and a new draw changes both numbers.
- **http and mcp:** no fresh items beyond the reserve (http 5, mcp 1); the strata floor of 8 items per gated stratum cannot be met from fresh http (5) or mcp (1) alone, which is only a concern if the re-gate list is the fresh set alone; kept (unmissed) clusters carry the rest of each stratum.
- **What a draw would have to be:** the floor needs at least 12 more scored counting items on fresh clusters than the reserve gives (more after the Q8 exclusion, whose rate on the reserve is held back), drawn blind from records outside the match population (a new extraction and labelling, none of it in the custodian root), with the cap computed over the whole fresh counting scripts set before exclusion. That is one fresh draw (the prereg allows one in this unit) and it is new work, not a custodian query.

## Disclosure note

The reserve scripts shape count is a held-out-derived count relayed to `teco` and the stakeholder only; the prereg says builders get no shape count before the ask, and none is printed here.

## Not done

No R4 run-file read, no triage of the 9 misses, no `regate-list` verb run (it writes lists), no scoring verb, no commit.
