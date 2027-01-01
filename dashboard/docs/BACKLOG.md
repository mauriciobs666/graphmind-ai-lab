# dashboard — Backlog

Living backlog, per the module documentation convention (root `AGENTS.md`) — forward-looking only:
delivered work leaves this file and is recorded in `HISTORY.md`. Items below are proposed from
`docs/plans/dashboard.md` §9 (deferred, seams only).

## Open items

### GAL-F0069 — LLM cost and speed check

- **Status:** 🔵 proposed
- **Depends on:** a requirement for it (out of scope of `docs/requirements/dashboard.md`)
- **Priority:** low
- **Touches:** `dashboard/dashboard/registry.py`, `dashboard/dashboard/checks/`, `dashboard/dashboard/model.py`

One more `Check` (new `source`, `areas`, `Finding` kinds) built in `registry.py`. `CheckResult` is already one gauge per
check, shaped for a later `/metrics`; time series would reopen the OTel/Prometheus decision (`docs/plans/dashboard.md` §3.2).

### GAL-F0070 — Code-graph freshness check

- **Status:** 🔵 proposed
- **Depends on:** a requirement for it
- **Priority:** low
- **Touches:** `dashboard/dashboard/registry.py`, `dashboard/dashboard/checks/`

One more `Check`, as above. Today an empty `ccg-falkordb` after a restart is not a finding (only liveness is probed).

### GAL-F0071 — Agent activity check

- **Status:** 🔵 proposed
- **Depends on:** a requirement for it
- **Priority:** low
- **Touches:** `dashboard/dashboard/registry.py`, `dashboard/dashboard/checks/`

One more `Check`, as above.

### GAL-F0072 — Database-level read-only credential for the coordination read

- **Status:** 🔵 proposed
- **Depends on:** `devops` (it changes the shared `falkordb-dev` configuration)
- **Priority:** medium
- **Touches:** `falkordb-dev` configuration, `dashboard/dashboard/checks/coordination.py`, `dashboard/dashboard/config.py`

A FalkorDB ACL user limited to `GRAPH.RO_QUERY`, `PING` and `GRAPH.LIST` would turn the read-only guarantee from "the code path
cannot write and the server rejects writes on the one data command used" into a credential-level one.

### GAL-F0073 — Source-CIDR allowlist

- **Status:** 🔵 proposed
- **Depends on:** none (the Windows firewall rule already limits the subnet when the owner applies it)
- **Priority:** low
- **Touches:** `dashboard/dashboard/server.py`, `dashboard/dashboard/config.py`

Refuse requests by client address range inside the process, in addition to the Host allowlist.

### GAL-F0074 — Stable public read API in `coordgraph`

- **Status:** 🔵 proposed
- **Depends on:** `coordination-graph/` (the API is owned there)
- **Priority:** medium
- **Touches:** `coordination-graph/coordgraph/`, `dashboard/dashboard/checks/coordination.py`, `dashboard/dashboard/identity_ro.py`

The dashboard imports `views.Q_*`, `needs_view.needs_for`, `drift.check`, `identity.Registry` and the `wilib` fold and journal
readers. Until a public API exists, `tests/live` pins the imported symbols against the real package.

### GAL-F0075 — Drift debounce

- **Status:** 🔵 proposed
- **Depends on:** none
- **Priority:** low
- **Touches:** `dashboard/dashboard/checks/drift.py`

Edits during an active agent session can flash the "Coordination graph is behind the files" finding for one cycle; accepted
for v1. A debounce would require the drift to persist across cycles before it shows.

### GAL-F0076 — Muted "expected down" row for an owner opt-out of a service

- **Status:** 🔵 proposed
- **Depends on:** a stakeholder decision (the stakeholder chose to alarm as specified)
- **Priority:** low
- **Touches:** `dashboard/dashboard/config.py`, `dashboard/dashboard/compose.py`, `dashboard/dashboard/web/app.js`

Let the owner mark a service as expected down so it renders as a muted row, not a Health finding.

### GAL-F0083 — Hosted spending page

- **Status:** 🔵 proposed
- **Depends on:** the owner's approval to build it
- **Priority:** low
- **Touches:** `dashboard/dashboard/checks/`, `dashboard/dashboard/web/`, `llm-gateway/src/llmgateway/spend.py`

A view-only page beside Initiatives with the same hosted-spending figures as `llm-gateway/bin/spend`; an unreadable record
shows a notice, not zero (`docs/requirements/simple-hosted-key.md` FR-16, AC-14; `docs/plans/simple-hosted-key.md` §4, U11).

### GAL-F0085 — Dashboard periodic CPU peaks

- **Status:** 🔵 proposed
- **Depends on:** none
- **Priority:** low
- **Touches:** `dashboard/dashboard/checks/probe_mcp.py`, `dashboard/dashboard/scheduler.py`, `dashboard/dashboard/config.py`

Check in detail why the dashboard causes periodic CPU peaks on the host, and whether to reduce them. Observed 2027-01-01 in a
45 s per-process sample on a 4-core host (other work was running): bursts about every 15 s (`DASHBOARD_CYCLE_S` default), each
3-4 s long, total CPU from about 30% to about 90%. Seen in a burst: the dashboard's Python process, a new `cypher-mcp`
container (`docker run` and `python server.py` startup) and `git`. The user reported a period of about 10 s; the page's 10 s
poll was not measured. Options to weigh: a longer `DASHBOARD_CYCLE_S` (at most 32 with the default timeout), running the
`cypher-mcp` probe less often than the other checks, cheaper `git` reads.
