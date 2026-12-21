"""The `initiatives` check: one row per registered effort (plan `docs/plans/dashboard4.md` 2.1).

One cycle opens the coordination graph through `readonly.connect_readonly` (the only door,
read-only), reads the work-item registry without lock or write (`identity_ro`) and then, in this
order: `collect_waiting`, `collect_blocked`, the unit read (`efforts.Q_ALL_UNITS`), the open
item read (`blocked.Q_ITEMS`), the document scan and history read (`efforts.assess_efforts`), and
one bounded git pass (`gitdates.last_changes`). Rows, coverage, `stale` and `flagged` are built
here, server-side, so the page needs no clock.

The document scan, history read and effort loop have a deadline of their own (`ASSESS_SHARE` of
`timeout_s`, cooperative): past it the efforts not reached stay unrecorded (no stage, no documents)
and one `initiatives incomplete: timeout` notice is added; the git pass keeps its own budget.

Failure boundaries (plan 2.1): the graph, the registry or anything unexpected makes the whole
result **unreadable** with one closed `ReasonClass` (`coordination.reason_for`; raw text goes to
the log only), which `compose` turns into one notice on page 2. A failed git read does not: rows
survive with `changed: null` and the report carries one `git unreadable: <reason>` notice.

Every free-text field (title, `waiting`, `blocked.by`) goes through `waiting.free_text` here, at
each call site: redact, then clip, in that order. The model clips but never masks.

Page 2 drops an `unplanned-requirement` line for an effort that has a live matched plan (`plans/`,
not archived or superseded, no role suffix, not a ledger; the collector looks for a plan named
after the requirement's slug only, and page 1 still does); a document name that looks like a
credential is masked in `docs` (a display change: paths elsewhere are never redacted).

Stated limits: attribution of a waiting line or a `blocked.by` entry to an effort goes by the
ledger, requirement or review path in the finding's detail, so a finding about a path no matched
document names belongs to no effort; `ageDays` is display only (`stale` is the raw elapsed time).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from coordgraph.views import ro

from dashboard.checks.blocked import Q_ITEMS, collect_blocked
from dashboard.checks.coordination import DEFAULT_KEY, IdentityReader, reason_for
from dashboard.checks.efforts import Q_ALL_UNITS, Assessment, _open_items, assess_efforts
from dashboard.checks.gitdates import GitDates, last_changes
from dashboard.checks.waiting import collect_waiting, free_text, plain, redact
from dashboard.config import DEFAULT_PATH
from dashboard.identity_ro import ReadOnlyIdentity
from dashboard.model import (
    PATH_MAX,
    ROW_DOCS_MAX,
    ROW_LIST_MAX,
    ROW_TEXT_MAX,
    ROW_TITLE_MAX,
    STALE_DAYS,
    CheckResult,
    Finding,
    InitiativeCoverage,
    InitiativeRow,
    InitiativesReport,
    is_whole_path,
)
from dashboard.readonly import connect_readonly

log = logging.getLogger("dashboard.initiatives")

SOURCE = "initiatives"
PAGE = "initiatives"
DAY_S = 86400
ASSESS_SHARE = 0.4  # of `timeout_s`: the document and history work stops at its own deadline
STAMP = "%Y-%m-%dT%H:%M:%SZ"
WAITING_PATH_KEYS = ("ledger", "requirement", "review")  # where a waiting finding names its file

DatesFn = Callable[..., GitDates]


def _utc(stamp: datetime) -> str:
    return stamp.astimezone(UTC).strftime(STAMP)


def _whole_docs(paths: Iterable[str]) -> list[str]:
    """Paths the row can carry whole; a hostile name is left out (and counted in `docsMore`)."""
    return [p for p in paths if is_whole_path(p) and plain(p, PATH_MAX) == p]


def _by(findings: Iterable[Finding], ledgers: set[str], items: set[tuple[str, str]]) -> list[str]:
    """`waiting on` of the blocked findings that belong to the effort, redacted, in order."""
    out: list[str] = []
    for f in findings:
        d = f.detail
        mine = (f.kind == "blocked-unit" and d.get("ledger") in ledgers) or (
            f.kind == "blocked-item" and (d.get("backlog"), d.get("ref")) in items
        )
        if mine:
            out.append(free_text(d.get("waiting on", ""), ROW_TEXT_MAX))
    return out[:ROW_LIST_MAX]


def _waiting(findings: Iterable[Finding], paths: set[str], planned: bool) -> list[str]:
    """Titles of the waiting-on-owner findings whose file is one of the effort's documents."""
    out: list[str] = []
    for f in findings:
        if planned and f.kind == "unplanned-requirement":
            continue  # the effort has a plan, only not under the requirement's slug
        if any(f.detail.get(k) in paths for k in WAITING_PATH_KEYS):
            out.append(free_text(f.title, ROW_TEXT_MAX))
    return out[:ROW_LIST_MAX]


def _newest(paths: Iterable[str], dates: Mapping[str, datetime | None]) -> datetime | None:
    known = [d for p in paths if (d := dates.get(p)) is not None]
    return max(known) if known else None


def _row(
    a: Assessment,
    changed: datetime | None,
    now: float,
    blocked_findings: Sequence[Finding],
    waiting_findings: Sequence[Finding],
    items: Sequence[Mapping[str, Any]],
) -> InitiativeRow:
    e = a.effort
    open_state = a.state == "open"
    by = None
    if a.blocked_recorded:
        its_items = {(plain(i["path"]), plain(i["ref"], 120)) for i in _open_items(e, items)}
        by = {"by": _by(blocked_findings, set(a.ledgers), its_items)}
    waiting = _waiting(waiting_findings, set(a.docs), bool(a.plans))
    age_days = stale = None
    if changed is not None:
        elapsed = now - changed.timestamp()
        age_days = max(0, int(elapsed // DAY_S))
        stale = open_state and elapsed >= STALE_DAYS * DAY_S
    stale = bool(stale)
    docs = _whole_docs(sorted(a.docs))
    return InitiativeRow(
        id=plain(e.id),
        title=free_text(e.title or "", ROW_TITLE_MAX)
        or free_text(e.slug or "", ROW_TITLE_MAX)
        or plain(e.id),
        slug=plain(e.slug) if e.slug else None,
        component=plain(e.home) or "repo",
        state=a.state,  # type: ignore[arg-type]
        stage=a.stage,
        progress=a.progress,
        blocked=by,
        waiting=waiting,
        changed=None if changed is None else _utc(changed),
        ageDays=age_days,
        stale=stale,
        flagged=open_state and bool(by and by["by"] or waiting or stale),
        docs=[redact(d) for d in docs[:ROW_DOCS_MAX]],
        docsMore=len(a.docs) - len(docs[:ROW_DOCS_MAX]),
    )


def _default_order(rows: Sequence[InitiativeRow]) -> list[InitiativeRow]:
    """Flagged first, then newest change first, undated last, ties by ID (FR-9)."""
    ordered = sorted(rows, key=lambda r: r.id)
    ordered.sort(key=lambda r: r.changed or "", reverse=True)  # undated ('') falls last
    ordered.sort(key=lambda r: not r.flagged)
    return ordered


def _coverage(rows: Sequence[InitiativeRow]) -> InitiativeCoverage:
    """Counted over every registered effort, shown or not (FR-2)."""
    return InitiativeCoverage(
        total=len(rows),
        stage=sum(r.stage is not None for r in rows),
        progress=sum(r.progress is not None for r in rows),
        blocked=sum(r.blocked is not None for r in rows),
        changed=sum(r.changed is not None for r in rows),
    )


class InitiativesCheck:
    source = SOURCE
    areas: tuple[()] = ()  # its failures show on its own page (`registry.validate`)
    page = PAGE
    depends_on: tuple[str, ...] = ()

    def __init__(
        self,
        repo_root: Path | str,
        host: str,
        port: int,
        key: str = DEFAULT_KEY,
        timeout_s: float = 12.0,
        *,
        connect: Callable[[str, int, str], Any] = connect_readonly,
        identity: IdentityReader | None = None,
        wilib_root: Path | str | None = None,
        wall: Callable[[], float] = time.time,
        dates: DatesFn = last_changes,
        path: str = DEFAULT_PATH,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.repo_root = Path(repo_root)
        self.host, self.port, self.key = host, port, key
        self.timeout_s = timeout_s
        self._connect = connect
        self._identity: IdentityReader = identity or ReadOnlyIdentity(self.repo_root, wilib_root)
        self._wall = wall
        self._dates = dates
        self._path = path
        self._clock = clock

    def _report(self) -> InitiativesReport:
        graph = self._connect(self.host, self.port, self.key)
        identity = self._identity.load()
        waiting = collect_waiting(graph, self.repo_root)
        blocked = collect_blocked(graph, identity)  # raises when the registry is degraded
        units = ro(graph, Q_ALL_UNITS)
        items = ro(graph, Q_ITEMS)
        assessments = assess_efforts(
            self.repo_root,
            identity,
            units,
            items,
            deadline=self._clock() + ASSESS_SHARE * self.timeout_s,
            clock=self._clock,
        )
        wanted = {p for a in assessments for p in a.docs}
        git = self._dates(
            self.repo_root, wanted, wall=self._wall, timeout_s=self.timeout_s, path=self._path
        )
        if git.notes:
            log.info("last changed not recorded: %s", "; ".join(git.notes))
        now = self._wall()
        rows = [
            _row(a, _newest(a.docs, git.changed), now, blocked.findings, waiting, items)
            for a in assessments
        ]
        notices = (
            [{"source": "git", "text": f"git unreadable: {git.failure}"}] if git.failure else []
        )
        if assessments.timed_out:
            notices.append({"source": SOURCE, "text": "initiatives incomplete: timeout"})
        return InitiativesReport(_default_order(rows), _coverage(rows), notices)

    def run(self) -> CheckResult:
        try:
            report = self._report()
        except Exception as exc:  # noqa: BLE001 - every failure degrades visibly, none escapes
            log.warning("initiatives unreadable: %s: %s", type(exc).__name__, exc)
            return CheckResult(SOURCE, time.monotonic(), (), reason_for(exc))
        return CheckResult(SOURCE, time.monotonic(), (), None, (), report)
