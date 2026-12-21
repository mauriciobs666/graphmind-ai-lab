"""Efforts measured without the code under test (plan `docs/plans/dashboard4.md` 5.1, 5.2 4/4b).

Re-runnable:   .venv/bin/python tests/live/measure_efforts.py [--repo DIR]

It reads the registry JSONL, the documents, the history files, the backlogs and the ledgers with
plain regexes and `git ls-files`, never importing `dashboard.checks.efforts` nor any `coordgraph`
parser, and prints the per-effort document counts and the Delivered set. The functions are also
the independent expectation of `tests/test_efforts_corpus.py`.

An effort's *names* are its ID plus the extra spellings the caller states (a minted legacy
effort: `{"GAL-I1-F3": {"cpg:C-1001"}}`); a bare legacy token counts only through a scope.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
KINDS = ("requirements", "plans", "test-plans", "test-reports", "reviews", "manuals")
ROLES = "ml|graph|rca|impl|report|coordination|security"
VERBS = "closed|delivered|fixed|shipped|done"
ID_RE = re.compile(
    r"(?<![A-Za-z0-9._:/-])((?:[a-z0-9][a-z0-9-]*:)?[A-Z]-\d+|[A-Z]{2,6}(?:-[A-Z]\d+)+)"
)
FIELD_RE = re.compile(r"\*\*(Item|Aliases|Tracks):\*\*([^·]*)")


def disk_files(repo: Path) -> list[str]:
    """Regular `*.md` files two or three levels under a top-level directory, plus root `docs/`
    (symlinks, dot directories and `node_modules` left out), as repo-relative paths. Disk, not
    `git ls-files`: an untracked document is still a document."""
    out = []
    for dirpath, dirnames, filenames in os.walk(repo, followlinks=False):
        rel = Path(dirpath).relative_to(repo)
        depth = len(rel.parts)
        dirnames[:] = sorted(
            d
            for d in dirnames
            if not (depth == 0 and (d.startswith(".") or d == "node_modules"))
            and depth < 4
            and not (Path(dirpath) / d).is_symlink()
        )
        for name in sorted(filenames):
            full = Path(dirpath) / name
            if name.endswith(".md") and not full.is_symlink():
                out.append((rel / name).as_posix())
    return out


def registry_features(repo: Path, extra: dict[str, dict] | None = None) -> dict[str, dict]:
    """`{id: {"slug", "home"}}` of the features in the tracked registry, plus `extra` (efforts
    that exist only in an unflushed journal, such as a freshly minted legacy item)."""
    feats: dict[str, dict] = dict(extra or {})
    path = repo / ".work-items" / "registry.jsonl"
    for line in path.read_text(encoding="utf-8").splitlines():
        ev = json.loads(line)
        if ev["ev"] == "new" and ev["type"] == "F":
            feats[ev["id"]] = {"slug": ev.get("slug"), "home": ev["home"], "uid": ev["id"]}
            if ev.get("legacy"):  # a minted legacy effort is also named `<home>:<name>`
                feats[ev["id"]]["legacy"] = f"{ev['legacy']['home']}:{ev['legacy']['name']}"
        elif ev["ev"] == "set" and ev["attr"] == "slug" and ev["uid"] in feats:
            feats[ev["uid"]]["slug"] = ev["value"]
        elif ev["ev"] == "retire" and ev["uid"] in feats:
            del feats[ev["uid"]]
    return feats


def scope_of_path(rel: str) -> str:
    """The legacy home a path belongs to: root docs are `cpg`, `<top>/...` is `<top>`, and an
    agent's own kaizen files `claude/<agent>/...` are the agent."""
    parts = rel.split("/")
    if parts[0] == "docs":
        return "cpg"
    if parts[0] == "claude" and len(parts) > 2 and parts[2] == "kaizen":
        return parts[1]
    return parts[0]


def doc_paths(repo: Path) -> list[str]:
    return sorted(
        f
        for f in disk_files(repo)
        if f.endswith(".md")
        and re.fullmatch(rf"(?:[^/]+/)?docs/(?:{'|'.join(KINDS)})/[^/]+\.md", f)
    )


def header_names(repo: Path, rel: str) -> tuple[str | None, list[str]]:
    """(Status token lowercased, ID spellings in the Item/Aliases/Tracks fields)."""
    lines = (repo / rel).read_text(encoding="utf-8", errors="replace")[:16384].splitlines()
    for line in lines[:4]:
        if line.startswith("> **Status:**"):
            status = re.match(r"> \*\*Status:\*\*\s*`?([A-Za-z ]+?)(?:\s*·|$|[`.,])", line)
            tokens: list[str] = []
            for _label, value in FIELD_RE.findall(line):
                tokens += ID_RE.findall(value)  # as written: scope is applied by the caller
            word = status.group(1).strip().lower() if status else None
            for known in ("ready for design", "interviewing", "active", "superseded", "archived"):
                if word and word.startswith(known):
                    word = known
            return word, tokens
    return None, []


def slug_family(rel: str, slug: str | None) -> bool:
    if not slug:
        return False
    stem = Path(rel).name.removesuffix(".md")
    return stem == slug or re.fullmatch(rf"{re.escape(slug)}\d*(?:-(?:{ROLES}))?", stem) is not None


def _spellings(feats: dict[str, dict], names: dict[str, set[str]]) -> dict[str, set[str]]:
    return {
        id_: {id_} | names.get(id_, set()) | ({f["legacy"]} if f.get("legacy") else set())
        for id_, f in feats.items()
    }


def owning_effort(token: str, rel: str, owner: dict[str, str]) -> str | None:
    """The effort a header token names: an exact spelling; a bare legacy token first as
    `<scope>:<token>` and then, when exactly one effort is spelled `<home>:<token>` for some
    home, that one (the namespace rule; a second owner leaves it unresolved)."""
    if not re.fullmatch(r"[A-Z]-\d+", token):
        return owner.get(token)
    scoped = owner.get(f"{scope_of_path(rel)}:{token}")
    if scoped:
        return scoped
    owners = {i for s, i in owner.items() if s.endswith(":" + token)}
    return owners.pop() if len(owners) == 1 else None


def documents_per_effort(
    repo: Path, names: dict[str, set[str]], extra: dict[str, dict] | None = None
) -> dict[str, list[str]]:
    """`{effort id: [doc path]}` by the link rule, independently computed."""
    feats = registry_features(repo, extra)
    spelled = _spellings(feats, names)
    owner: dict[str, str] = {s: id_ for id_, group in spelled.items() for s in group}
    out: dict[str, list[str]] = {id_: [] for id_ in feats}
    for rel in doc_paths(repo):
        _status, tokens = header_names(repo, rel)
        named = {i for i in (owning_effort(t, rel, owner) for t in tokens) if i}
        if named:
            for id_ in named:
                out[id_].append(rel)
        else:
            for id_, f in feats.items():
                if slug_family(rel, f["slug"]):
                    out[id_].append(rel)
    return {k: sorted(v) for k, v in out.items()}


def history_paths(repo: Path) -> list[str]:
    return sorted(
        f
        for f in disk_files(repo)
        if re.fullmatch(
            r"(?:docs/HISTORY\.md|[^/]+/docs/HISTORY\.md|[^/]+/kaizen/history\.md|[^/]+/[^/]+/kaizen/history\.md|[^/]+/[^/]+/docs/HISTORY\.md)",
            f,
        )
    )


def heading_tokens(line: str) -> list[str]:
    """Tokens a delivery-shaped `##`-`####` heading delivers: the run before a verb (not after a
    comma), plus every ID of a heading carrying a check mark."""
    out: list[str] = []
    word = r"[A-Za-z0-9][A-Za-z0-9._:-]*"
    for m in re.finditer(
        rf"(?<![A-Za-z0-9._:/-])({word}(?:/{word})*)\s+(?:{VERBS})(?![-\w])", line, re.I
    ):
        if line[: m.start()].rstrip().endswith(","):
            continue
        out += [t.rstrip(".:") for t in m.group(1).split("/")]
    if "✅" in line:
        out += ID_RE.findall(line)
    return out


def delivery_heading_efforts(
    repo: Path, names: dict[str, set[str]], extra: dict[str, dict] | None = None
) -> set[str]:
    feats = registry_features(repo, extra)
    owner = {s: id_ for id_, group in _spellings(feats, names).items() for s in group}
    hit: set[str] = set()
    for rel in history_paths(repo):
        scope = scope_of_path(rel)
        in_fence = False
        for line in (repo / rel).read_text(encoding="utf-8", errors="replace").splitlines():
            if re.match(r"\s*(```|~~~)", line):
                in_fence = not in_fence
            if in_fence or not re.match(r"#{2,4}\s", line):
                continue
            for tok in heading_tokens(line):
                spelled = f"{scope}:{tok}" if re.fullmatch(r"[A-Z]-\d+", tok) else tok
                for cand in (spelled, tok):
                    if cand in owner:
                        hit.add(owner[cand])
    return hit


def backlog_paths(repo: Path) -> list[str]:
    return sorted(
        f
        for f in disk_files(repo)
        if re.fullmatch(
            r"(?:docs/BACKLOG\.md|[^/]+/docs/BACKLOG\.md|claude/[^/]+/kaizen/plan\.md)", f
        )
    )


def open_items(repo: Path) -> list[tuple[str, str]]:
    """`[(spelling, backlog path)]` of every open item: a `### <ID> — ` heading whose `Status`
    field does not say delivered; a legacy ID is returned qualified with the backlog's scope."""
    out = []
    for rel in backlog_paths(repo):
        lines = (repo / rel).read_text(encoding="utf-8", errors="replace").splitlines()
        scope = scope_of_path(rel)
        for i, line in enumerate(lines):
            m = re.match(r"### ([A-Z]-\d{3,}|[A-Z]{2,6}(?:-(?:[IST]\d{2,}|[FDK]\d{4,}))+) — ", line)
            if not m:
                continue
            status = next(
                (
                    re.match(r"- \*\*Status:\*\*\s*(.*)", x)
                    for x in lines[i + 1 : i + 4]
                    if x.startswith("- **Status:**")
                ),
                None,
            )
            marker = (status.group(1) if status else "").split(" — ")[0].casefold()
            if "delivered" in marker:
                continue
            tok = m.group(1)
            out.append((f"{scope}:{tok}" if re.fullmatch(r"[A-Z]-\d+", tok) else tok, rel))
    return out


def ledger_live_rows(repo: Path) -> dict[str, int]:
    """`{ledger path: rows whose Status starts queued, in-flight or paused}`, active ledgers."""
    out: dict[str, int] = {}
    for f in disk_files(repo):
        if not re.fullmatch(r"(?:[^/]+/)?docs/plans/[^/]+-coordination\.md", f):
            continue
        status, _ = header_names(repo, f)
        if status == "archived":
            continue
        count, col = 0, None
        for line in (repo / f).read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.startswith("|"):
                col = None
                continue
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            lowered = [re.sub(r"[`*_]", "", c).strip().lower() for c in cells]
            if "status" in lowered and "unit" in " ".join(lowered):
                col = lowered.index("status")
            elif (
                col is not None
                and col < len(lowered)
                and re.match(r"(queued|in[- ]flight|paused|relayed)\b", lowered[col])
            ):
                count += 1
        out[f] = count
    return out


def expected_delivered(
    repo: Path, names: dict[str, set[str]], extra: dict[str, dict] | None = None
) -> set[str]:
    """Heading AND no open backlog item AND no live ledger row (the plan's rule, recomputed)."""
    feats = registry_features(repo, extra)
    spelled = _spellings(feats, names)
    open_refs = {ref for ref, _ in open_items(repo)}
    docs = documents_per_effort(repo, names, extra)
    live = ledger_live_rows(repo)
    out = set()
    for id_ in delivery_heading_efforts(repo, names, extra):
        if any(r == n or r.startswith(n + "-") for r in open_refs for n in spelled[id_]):
            continue
        if any(live.get(p, 0) for p in docs[id_] if p in live):
            continue
        out.add(id_)
    return out


def main(argv: list[str] | None = None) -> int:
    repo = Path(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[1] == "--repo" else REPO
    docs = documents_per_effort(repo, {})
    print("documents per effort (non-zero):", {k: len(v) for k, v in docs.items() if v})
    print("Delivered:", sorted(expected_delivered(repo, {})))
    print("history files:", len(history_paths(repo)), "docs:", len(doc_paths(repo)))
    return 0


if __name__ == "__main__":
    os.environ.setdefault("LC_ALL", "C")
    sys.exit(main())
