"""Day-one counts for the Waiting area, measured without the code under test (plan 2, D4a).

Re-runnable:   .venv/bin/python tests/live/measure_waiting.py --out FILE [--compare]

It reads the real `coordination` graph through a read-only handle (two plain Cypher reads of
its own) and the file tree with `grep`/`head`/`os`, never importing `dashboard.checks.waiting`
and never using coordgraph's views or parsers. `--compare` then imports the function under test and
checks it reports the same sets; the exit status is 1 on a mismatch.

The functions below double as the independent expectation of the corpus test in
`tests/test_waiting_corpus.py`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
KINDS = ("requirements", "plans", "test-plans", "manuals")
ROLES = ("-ml", "-graph", "-rca", "-impl", "-report", "-coordination", "-security")
STATUS_WORDS = ("ready for design", "interviewing", "active", "superseded", "archived")

# Plain reads of the graph: two statements, written here, not imported.
PAUSED = (
    "MATCH (u:Unit {statusToken: 'paused'}) MATCH (l:Ledger {path: u.ledgerPath}) "
    "WHERE coalesce(l.docStatus, '') <> 'archived' RETURN u.key, l.path, u.question"
)
NEEDS_CHANGES = (
    "MATCH (r:Review) WHERE coalesce(r.docStatus, '') <> 'archived' "
    "AND r.verdictClass = 'needs-changes' "
    "OPTIONAL MATCH (l:Ledger) WHERE r.path IN l.resolvedReviews "
    "OR (l.docStatus = 'archived' AND r.path IN l.citedReviews) "
    "WITH r, collect(l.path) AS closedBy WHERE size(closedBy) = 0 RETURN r.path"
)
READY = "MATCH (q:Requirement) WHERE q.docStatus = 'Ready for design' RETURN q.path"


def _run(cmd: list[str], cwd: Path) -> str:
    done = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    return done.stdout


def doc_dirs(root: Path, kinds: tuple[str, ...] = KINDS) -> list[str]:
    tops = [""] + sorted(
        d.name for d in root.iterdir() if d.is_dir() and not d.name.startswith(".")
    )
    return [
        f"{t}/docs/{k}" if t else f"docs/{k}"
        for t in tops
        for k in kinds
        if (root / (f"{t}/docs/{k}" if t else f"docs/{k}")).is_dir()
    ]


def grep_reviews_headers(root: Path, dirs: list[str]) -> dict[str, list[str]]:
    """`{file: [backticked tokens of its Reviews: field]}` from one grep over `dirs`."""
    if not dirs:
        return {}
    out = _run(
        ["grep", "-rnH", "--include=*.md", "-E", r"^> \*\*Status:\*\*.*\*\*Reviews:\*\*", *dirs],
        root,
    )
    found: dict[str, list[str]] = {}
    for line in out.splitlines():
        path, _, rest = line.split(":", 2)
        field = rest.split("**Reviews:**", 1)[1]
        field = re.split(r"\s·\s\*\*", field)[0]
        found[path] = re.findall(r"`([^`]+)`", field)
    return found


def independent_index(root: Path) -> dict[str, list[str]]:
    """`{review path: [documents naming it in a Reviews: header]}` (component-relative too)."""
    index: dict[str, list[str]] = {}
    for doc, tokens in grep_reviews_headers(root, doc_dirs(root)).items():
        comp = doc.split("/")[0] if not doc.startswith("docs/") else ""
        for t in tokens:
            if comp and t.startswith("docs/") and (root / comp / t).is_file():
                index.setdefault(f"{comp}/{t}", []).append(doc)
            else:
                index.setdefault(t, []).append(doc)
    return index


def status_token(root: Path, rel: str) -> str | None:
    line = _run(["grep", "-m1", r"^> \*\*Status:\*\*", rel], root).strip()
    if not line:
        return None
    value = line.split("**Status:**", 1)[1].strip().lstrip("`*_ ").lower()
    for word in STATUS_WORDS:
        if value.startswith(word):
            return word
    return re.split(r"[\s`*_·—:,;.]", value)[0] or None


def independent_subject(
    root: Path, review: str, index: dict[str, list[str]]
) -> tuple[int | None, set[str]]:
    """`(step, subject paths)` by the plan's order, computed with grep and glob."""
    parts = review.split("/")
    comp = "" if parts[0] == "docs" else parts[0]

    own = grep_reviews_headers(root, [review]).get(review, [])
    step1 = {
        c
        for t in own
        for c in ([t, f"{comp}/{t}"] if comp else [t])
        if c != review and (root / c).is_file()
    }
    step1 |= {d for d in index.get(review, []) if d != review}
    if step1:
        return 1, step1

    slug = parts[-1][:-3]
    base = slug
    for role in ROLES:
        if base.endswith(role):
            base = base[: -len(role)]
            break
    base = base.rstrip("0123456789")
    homes = [f"{comp}/docs", "docs"] if comp else ["docs"]
    step2 = set()
    for home in homes:
        for kind in KINDS:
            for cand in {base, slug} - {""}:
                for f in (root / home / kind).glob(f"{cand}*.md"):
                    if re.fullmatch(re.escape(cand) + r"\d*\.md", f.name):
                        step2.add(f.relative_to(root).as_posix())
    if step2:
        return 2, step2

    head = _run(["head", "-n", "15", review], root)
    for token in re.findall(r"`([^`\s]+\.md)`", head):
        segs = token.split("/")
        shaped = (len(segs) == 3 and segs[0] == "docs" and segs[1] in KINDS) or (
            len(segs) == 4 and segs[1] == "docs" and segs[2] in KINDS
        )
        if not shaped or token.endswith("-coordination.md"):
            continue
        for c in [token] + ([f"{comp}/{token}"] if comp and token.startswith("docs/") else []):
            if c != review and (root / c).is_file():
                return 3, {c}
    return None, set()


def independent_counts(root: Path, review: str, index) -> dict:
    step, paths = independent_subject(root, review, index)
    statuses = {p: status_token(root, p) for p in sorted(paths)}
    # a cited path (step 3) is a guess over prose: it can keep a review open, never close it
    opens = (
        not paths
        or step == 3
        or any(s not in ("archived", "superseded") for s in statuses.values())
    )
    return {"review": review, "step": step, "subjects": statuses, "counts": opens}


def has_plan(root: Path, requirement: str) -> bool:
    d = os.path.dirname(os.path.dirname(requirement))
    slug = os.path.basename(requirement)[:-3]
    names = os.listdir(root / d / "plans") if (root / d / "plans").is_dir() else []
    return any(re.fullmatch(re.escape(slug) + r"\d*\.md", n) for n in names)


def ready_on_disk(root: Path) -> list[str]:
    """Requirement files whose header says Ready for design, found by grep over the files."""
    dirs = doc_dirs(root, ("requirements",))
    out = _run(
        ["grep", "-rl", "--include=*.md", "-E", r"^> \*\*Status:\*\* Ready for design", *dirs], root
    )
    return sorted(out.split())


def day_one(root: Path, graph) -> dict:
    def col(q: str) -> list[list]:
        return graph.ro_query(q).result_set

    paused = col(PAUSED)
    reviews = sorted(r[0] for r in col(NEEDS_CHANGES))
    ready_graph = sorted(r[0] for r in col(READY))
    index = independent_index(root)
    rows = [independent_counts(root, r, index) for r in reviews]
    by_step: dict[str, int] = {}
    for r in rows:
        by_step[str(r["step"])] = by_step.get(str(r["step"]), 0) + 1
    return {
        "paused_questions": len(paused),
        "needs_changes_rows": len(reviews),
        "needs_changes_subject_found": sum(1 for r in rows if r["step"] is not None),
        "needs_changes_by_step": by_step,
        "needs_changes_subject_closed": sum(1 for r in rows if not r["counts"]),
        "needs_changes_shown": sorted(r["review"] for r in rows if r["counts"]),
        "ready_for_design_graph": len(ready_graph),
        "ready_for_design_disk": len(ready_on_disk(root)),
        "unplanned_graph": sorted(p for p in ready_graph if not has_plan(root, p)),
        "unplanned_disk": sorted(p for p in ready_on_disk(root) if not has_plan(root, p)),
        "reviews": rows,
    }


def compare(root: Path, graph, measured: dict) -> list[str]:
    """Differences between these counts and the function under test (empty: they agree)."""
    sys.path.insert(0, str(REPO / "dashboard"))
    from dashboard.checks.waiting import collect_waiting  # noqa: PLC0415 - compare mode only

    findings = collect_waiting(graph, root)
    got = {
        k: sorted(
            f.detail["review" if k == "needs-changes" else "requirement"]
            for f in findings
            if f.kind == k
        )
        for k in ("needs-changes", "unplanned-requirement")
    }
    diffs = []
    if got["needs-changes"] != measured["needs_changes_shown"]:
        diffs.append(f"needs-changes: {got['needs-changes']} != {measured['needs_changes_shown']}")
    if got["unplanned-requirement"] != measured["unplanned_graph"]:
        diffs.append(f"unplanned: {got['unplanned-requirement']} != {measured['unplanned_graph']}")
    if sum(1 for f in findings if f.kind == "question") != measured["paused_questions"]:
        diffs.append("paused question count differs")
    return diffs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=REPO)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=6379)
    ap.add_argument("--graph", default="coordination")
    ap.add_argument("--out", type=Path, required=True, help="where to write the JSON")
    ap.add_argument("--compare", action="store_true")
    args = ap.parse_args()

    sys.path.insert(0, str(REPO / "dashboard"))
    from dashboard.readonly import connect_readonly  # noqa: PLC0415 - plumbing only

    graph = connect_readonly(args.host, args.port, args.graph)
    measured = day_one(args.root, graph)
    status = 0
    if args.compare:
        measured["compare_differences"] = compare(args.root, graph, measured)
        status = 1 if measured["compare_differences"] else 0
    args.out.write_text(json.dumps(measured, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary = {k: v for k, v in measured.items() if k not in ("reviews", "needs_changes_shown")}
    print(json.dumps(summary, indent=2, sort_keys=True))
    print(f"written: {args.out}")
    return status


if __name__ == "__main__":
    sys.exit(main())
