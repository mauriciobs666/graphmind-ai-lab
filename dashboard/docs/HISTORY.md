# Change History — dashboard

> Dated log of actual changes to the `dashboard` component. Most recent first.

## 2026-12-20 — problem guidance: every problem, notice and banner says what it means, how to fix it, why it matters (GAL-F0056 delivered)

**What:** each expanded problem row, notice and the stale-data banner now shows what it means, how to fix it and why it
matters, from a page-side table keyed on source and reason (or kind); an unknown pair shows a fixed fallback line. Fix
commands are selectable text only, one per file the server states it carried whole, quoted for a shell and offered only
for printable-ASCII paths; wipes and rebuilds stay in words. Back-end: one additive field `Finding.paths` (graph-drift
only, `schemaVersion` unchanged). The graph-sync command is `sync --confirm coordination` (the plain form is refused on
the shared instance). Plan `docs/plans/dashboard3.md`; live spec `docs/DESIGN.md` §2.2, §5.3, §12; requirements FR-15,
AC-13 (two engineering corrections to AC-13 recorded in the decision log, to be confirmed by the product owner).

**Checked:** `analyst` plan gate `docs/reviews/dashboard-guidance-plan.md` (Pass 2 approve with suggestions), unit gates
`docs/reviews/dashboard-guidance.md` (G1, G2), spec check `docs/reviews/dashboard-impl.md` Pass 5-6 (approve),
`security-expert` `docs/reviews/dashboard-guidance-security.md` (Pass 2 approve), `qa-engineer`
`docs/test-reports/dashboard-report.md` ("Guidance round", pass). Suite 1056 passed, 20 deselected. **Not asserted:**
the wording of the 35 table rows beyond fact and safety (product owner reads it; rows marked for the product owner in the
plan are shipped as written); the wording was not read back to the stakeholder (their call).

## 2026-12-20 — page restyle: calm dark theme, urgency and scannable rows (GAL-F0056 delivered)

**What:** the page was restyled after the stakeholder viewed it ("not visually pleasant"): always-dark theme with colour
reserved for problems, urgent and routine tiers shown by a text label, glyph and position (not colour alone), rows that lead
with a short label and subject and keep the full path on a second line, a banner above the header, a count chip that
reflects urgency, "N more (K urgent)" on overflow. Page-side only: the `/api/state` contract, redaction and read-only layers
are unchanged. Plan `docs/plans/dashboard2.md` (`frontend-engineer`); live spec `docs/DESIGN.md` §12 rewritten.

**Checked:** requirements review `docs/reviews/dashboard.md` Pass 3 (urgency table, contrast scope and always-dark were
decided as provisional defaults: the stakeholder can flip them in one table); `analyst` `docs/reviews/dashboard-restyle.md`
(Pass 3 approve with suggestions); `qa-engineer` `docs/test-reports/dashboard-report.md` (restyle round and re-run, no defect).
Suite 942 passed, 20 deselected. Contrast minimum 6.59:1 measured. **Not asserted:** that the look is pleasant; that is the
stakeholder's sign-off on the screenshots in `docs/test-reports/dashboard-restyle-evidence/`.

## 2026-12-20 — dashboard delivered (GAL-F0056 delivered)

**What:** new component `dashboard/`: a read-only summary page on port 8300 (stdlib Python server and poller, vanilla
HTML/JS page), three areas (waiting on the owner, execution/blocked, service health) showing only problems, within 60 s of
a change, reachable on the local network with no login (stakeholder decision). Units D1-D7 (`coder`, `tdd-engineer`,
`frontend-engineer`) and fixes after QA and security; coordination ledger `docs/plans/dashboard-coordination.md`. Live
spec `docs/DESIGN.md` (whole-component, first write). Credential redaction (FR-12) and the proposed AC-10 are best-effort;
limits listed in `README.md` and `docs/DESIGN.md` §7.

**Checked:** `analyst` gates `docs/reviews/dashboard-plan.md`, `dashboard-d1.md` to `dashboard-d7.md` and the spec check
`docs/reviews/dashboard-impl.md` (Pass 4 approve with suggestions); `security-expert` `docs/reviews/dashboard-security.md`
(Pass 2, one major found and fixed: a quadratic regex in the redaction path); `qa-engineer` `docs/test-reports/dashboard-report.md`
(26 of 28 plan items pass; TP-071 and TP-091 owner-run). Suite 918 passed, 20 deselected (live). **Not verified:** AC-7
(reachable from another LAN device) is an owner check until recorded; the real tree is never all-clear until the owner clears the
needs-changes reviews, the requirements without a plan, the unsynced file and the stopped `ccg-falkordb`.
