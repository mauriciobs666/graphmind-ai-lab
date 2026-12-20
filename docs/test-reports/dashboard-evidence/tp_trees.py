from qalib import ledger, doc
CLEAR = {
 "a/docs/plans/x-coordination.md": ledger("active", "| U1 | coder | **queued** | none | first |\n| U2 | coder | **accepted** | none | done |\n"),
 "a/docs/requirements/r.md": doc("Ready for design"), "a/docs/plans/r.md": doc("active"),
 "a/docs/reviews/r.md": doc("active", "## Pass 1\n\nVerdict: approve\n"),
}

def bl(ref, status, dep=None):
    return f"### {ref} — title {ref}\n\n- **Status:** {status}\n" + (f"- **Depends on:** {dep}\n" if dep else "") + "\n"

def rv(verdict="needs changes"):
    return doc("active", f"## Pass 1\n\nVerdict: {verdict}\n")

DEFS = {
 "a/docs/plans/x-coordination.md": ledger("active",
    "| U1 | coder | **queued** | none | first |\n"
    "| U2 | coder | **queued** | x:U1 | blocked by U1 |\n"
    "| U3 | coder | **queued** | x:U9 | unresolvable need |\n"
    '| U4 | coder | **paused** | none | ⏸ "which port?" — relayed 2026-12-19 |\n'
    "| U5 | coder | **accepted** | none | `a/docs/reviews/done.md` |\n"),
 "d/docs/plans/y-coordination.md": ledger("archived",
    '| A1 | coder | **paused** | none | ⏸ "archived question" — relayed 2026-10-01 |\n| A2 | coder | **queued** | x:U1 | archived ledger |\n'),
 "a/docs/requirements/rq1.md": doc("Ready for design"),
 "a/docs/requirements/rq2.md": doc("Ready for design"), "a/docs/plans/rq2.md": doc("active"),
 "a/docs/requirements/rq3.md": doc("Ready for design"), "a/docs/plans/rq32.md": doc("active"),
 "a/docs/requirements/rq4.md": doc("Interviewing"),
 "a/docs/reviews/rv-open.md": rv(), "a/docs/plans/rv-open.md": doc("active"),
 "a/docs/reviews/rv-arch.md": rv(), "a/docs/plans/rv-arch.md": doc("archived"),
 "a/docs/reviews/rv-sup.md": rv(), "a/docs/plans/rv-sup.md": doc("superseded"),
 "a/docs/reviews/rv-nosubj.md": rv(),
 "a/docs/reviews/done.md": rv(),
 "a/docs/reviews/rv-ok.md": rv("approve"), "a/docs/plans/rv-ok.md": doc("active"),
 "a/docs/BACKLOG.md": "# Backlog\n\n" + bl("K-001", "🔵 proposed", "K-002") + bl("K-002", "🔵 proposed", "none") + bl("K-003", "🔵 proposed", "K-004")
    + bl("K-004", "⚪ rejected") + bl("K-005", "🔵 proposed", "K-006") + bl("K-006", "⚪ deferred") + bl("K-007", "🔵 proposed", "K-777"),
}
DEFS_EXPECT = {"waiting": {"question:U4", "unplanned:a/docs/requirements/rq1.md", "needs-changes:a/docs/reviews/rv-open.md", "needs-changes:a/docs/reviews/rv-nosubj.md"},
               "execution": {"blocked-unit:U2", "blocked-item:a:K-001", "blocked-item:a:K-005"}}
