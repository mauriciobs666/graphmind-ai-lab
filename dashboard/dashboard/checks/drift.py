"""The coordination graph fallen behind its files (FR-11, plan 3.4).

`collect_drift(graph, repo_root)` runs coordgraph's own `drift.check` (a read: it compares each
covered file's hash with the graph's `Source` rows and re-parses changed files in memory) and
turns any drift (`changed`, `unsynced`, `gone`, `stale-parser`) into one Execution finding
listing the repo-relative paths. Raw text from the check (a parse error's message) goes to the
log, never into the finding. An edit made outside Claude Code, which the hook never saw, is
exactly what this surfaces.
"""

from __future__ import annotations

import logging
from itertools import islice
from pathlib import Path
from typing import Any

from coordgraph import drift
from coordgraph.discover import kind_of
from coordgraph.sync import Parser

from dashboard.checks.blocked import SourceUnreadable
from dashboard.checks.waiting import plain, redact
from dashboard.model import DETAIL_CLIP, MAX_PATHS, PATH_MAX, Finding, is_whole_path

log = logging.getLogger("dashboard.drift")

SOURCE = "coordination"
MAX_LISTED = MAX_PATHS
# Sources the Waiting reads come from: a drifted one means Waiting may be silently wrong.
WAITING_KINDS = frozenset({"review", "requirement", "ledger"})
MORE_RESERVE = "; +999 more"


def _state(d: drift.SourceDrift) -> str:
    if d.note.startswith("does not parse"):
        log.warning("drift: %s: %s", d.path, d.note)
        return f"{d.state}, parse-error"
    return d.state


def _whole(d: drift.SourceDrift) -> bool:
    """Received whole: the validator's predicate plus two stricter producer-side conditions.

    `plain()` equality also refuses whitespace the validator allows (padded or doubled spaces
    would have been collapsed in `detail.files`); a parse-error file is never offered.
    """
    return (
        is_whole_path(d.path)
        and plain(d.path, PATH_MAX) == d.path
        and not d.note.startswith("does not parse")
    )


# Stated limit: the masked path also reaches `Finding.paths`, which the page quotes in the sync
# command ("carried unaltered"); for a credential-shaped name that command names `[redacted]`.
def _shown(path: str) -> str:
    """A path as shown: a credential-shaped file name is masked, as in a row's `docs`."""
    return redact(plain(path, PATH_MAX))


def _paths(drifts: list[drift.SourceDrift]) -> tuple[str, ...]:
    return tuple(islice((_shown(d.path) for d in drifts if _whole(d)), MAX_LISTED))


def collect_drift(
    graph: Any, repo_root: Path | str, require_populated: bool = False
) -> list[Finding]:
    """Zero or one `graph-drift` finding; raises if the graph or the tree cannot be read.

    Sentinel (`require_populated`): an existing graph that holds no `Source` row at all while the
    tree has covered files is empty or half-built, and every read of it answers `[]`. That is
    unreadable ("graph-unreadable"), never an all-clear in Waiting; the sentinel is independent of
    the reads it protects (the file tree is counted by `discover`, the graph by `Source` rows).
    """
    parser = Parser.for_root(repo_root)
    report = drift.check(graph, parser)
    if require_populated and report.source_count == 0 and parser.found:
        log.warning("coordination graph holds no sources but the tree has %d", len(parser.found))
        raise SourceUnreadable("graph-unreadable")
    if report.clean:
        return []
    entries = [f"{_shown(d.path)} ({_state(d)})" for d in report.drifts]
    listed: list[str] = []
    used = 0
    for entry in entries[:MAX_LISTED]:
        if used + len(entry) + len(MORE_RESERVE) > DETAIL_CLIP:
            break
        listed.append(entry)
        used += len(entry) + 2
    if len(entries) > len(listed):
        listed.append(f"+{len(entries) - len(listed)} more")
    n = len(report.drifts)
    findings = [
        Finding.create(
            area="execution",
            kind="graph-drift",
            key="coordination-graph",
            title=f"Coordination graph is behind the files ({n} file{'s' if n != 1 else ''})",
            source=SOURCE,
            detail={"count": str(n), "files": "; ".join(listed)},
            paths=_paths(report.drifts),
        )
    ]
    behind = [d for d in report.drifts if kind_of(d.path) in WAITING_KINDS]
    if behind:
        names = "; ".join(f"{_shown(d.path)} ({d.state})" for d in behind[:MAX_LISTED])
        findings.append(
            Finding.create(
                area="waiting",
                kind="graph-drift",
                key="coordination-graph-waiting",
                title=(
                    "Waiting list may be incomplete: the graph is behind "
                    f"{len(behind)} file{'s' if len(behind) != 1 else ''} it reads"
                ),
                source=SOURCE,
                detail={"count": str(len(behind)), "files": names},
                paths=_paths(behind),
            )
        )
    return findings
