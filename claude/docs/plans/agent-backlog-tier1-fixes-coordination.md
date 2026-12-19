# Agent backlog tier-1 fixes — coordination

> **Status:** active · **Owner:** `teco` · **Tracks:** cobb K-020, tico K-015, cobb K-024 (manual half), tdd-engineer K-008, architect K-005

Source of the ordering: `claude/docs/reviews/agent-backlog-priority.md` (Pass 1 and Pass 2). Items are kaizen items in `claude/<agent>/kaizen/plan.md`. Every item's premise is re-verified by its owner against the current tree before editing: the backlog text predates large changes.

| Unit | Owner | Agent id | Status | Deliverable | Gate → verdict | Cost |
|---|---|---|---|---|---|---|
| U1 manual `docs/manuals/graph-ontology.md` (tico K-015 + cobb K-024 manual half) | `tico` | `aba127c20a64252d1` | accepted | `docs/manuals/graph-ontology.md` (writer also rewrote §4b and added §4d; judged accurate by G1); M1–M3 and nits applied after the gate | G1 → approve with suggestions | 118k tokens / 50 tools |
| U2 `cypher-mcp/server.py` unreachable-message clause (cobb K-020) | `coder` | `a3c248a73210420c6` | accepted | `cypher-mcp/server.py`, `cypher-mcp/tests/test_server.py`; committed f7b91e3a; suite 125 passed re-run by teco; mutant killed per delegate | G1 → approve | 66k tokens / 4 tools |
| U3 `falkor-chat/AGENTS.md` bare-id + `ws:acme` warnings (tdd-engineer K-008, architect K-005) | `coder` | `a0d99c2ab12063d72` | accepted | `falkor-chat/AGENTS.md` (+2 clauses; M4 wording fix by teco after the gate); committed 56d07a7f; file was already over 2,500 words and has 2 lines over 700 chars before and after (lines 89, 90) | G1 → approve with suggestions | 63k tokens / 8 tools |
| G1 review of U1–U3 against the tree | `analyst` | `a4d95c24ce7bc6d7d` | accepted | `claude/docs/reviews/agent-backlog-tier1-fixes.md` | — | — |

Not in scope: the kaizen-plan edits that close these items (the owner of each plan does that after the gate); the architect half of cobb K-024 (`docs/plans/cpg-agent-adoption-graph.md`).

Open after this ledger: closing the five kaizen items (cobb K-020, tico K-015, cobb K-024 manual half, tdd-engineer K-008, architect K-005) in their owners' `kaizen/plan.md`; K-024's architect half (`docs/plans/cpg-agent-adoption-graph.md`) stays open; K-020 takes effect for agents only after `cypher-mcp/build.sh` and a session restart; a `ws:` guard in the seed-script preamble is unfiled follow-up.
