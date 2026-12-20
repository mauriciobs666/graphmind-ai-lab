# Change History — dashboard

> Dated log of actual changes to the `dashboard` component. Most recent first.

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
