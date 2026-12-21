"""Pure composition of stored check results into the `/api/state` snapshot (plan 3.5, 4.2).

Runs per request, never in the poller: a missing or old result is replaced here by an
unreadable notice, so a dead poller can never yield a `clear` area. No I/O, no mutation.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import replace

from dashboard.model import (
    AREA_ORDER,
    MAX_AGE_S,
    POLL_S,
    SCHEMA_VERSION,
    STALE_DAYS,
    AreaId,
    AreaJson,
    Check,
    CheckResult,
    Finding,
    InitiativesJson,
    NoticeJson,
    Snapshot,
    coverage_to_json,
    finding_to_json,
    row_to_json,
)

AREA_TITLES: dict[str, str] = {
    "waiting": "Waiting on you",
    "execution": "Execution",
    "health": "Health",
}
SOURCE_LABELS: dict[str, str] = {"coordination": "coordination graph"}
COVERAGE_AREA: AreaId = "execution"
INITIATIVES_SOURCE = "initiatives"
DRIFT_SOURCE = "coordination"  # whose `graph-drift` findings the Initiatives page repeats
EMPTY_COVERAGE = {"total": 0, "stage": 0, "progress": 0, "blocked": 0, "changed": 0}
FUTURE_SKEW_S = 1.0  # a stamp further ahead of `now` than this is not trusted
NO_RESULT_AGE_S = MAX_AGE_S + 1.0  # age reported when a source has no result at all


def _notice(source: str, reason: str | None) -> NoticeJson:
    if reason is None:
        return {"source": source, "text": f"no fresh result from {source}"}
    label = SOURCE_LABELS.get(source, source)
    return {"source": source, "text": f"{label} unreadable: {reason}"}


def _age(result: CheckResult | None, now: float) -> float:
    if result is None:
        return NO_RESULT_AGE_S
    age = now - result.observed_at
    if not math.isfinite(age) or age < -FUTURE_SKEW_S:
        return NO_RESULT_AGE_S  # non-finite or from the future: cannot be called fresh
    return max(0.0, age)


def _unhealthy(result: CheckResult | None) -> bool:
    return (
        result is not None
        and result.unreadable is None
        and any(f.area == "health" and f.kind == "service-unhealthy" for f in result.findings)
    )


def _reaches(start: str, target: str, checks: Mapping[str, Check]) -> bool:
    """True when `target` is reachable from `start` through `depends_on` (cycle-safe)."""
    seen: set[str] = set()
    todo = [start]
    while todo:
        cur = todo.pop()
        if cur == target:
            return True
        if cur in seen or cur not in checks:
            continue
        seen.add(cur)
        todo.extend(checks[cur].depends_on)
    return False


def _attach_cause(
    f: Finding, check: Check, usable: Mapping[str, CheckResult], checks: Mapping[str, Check]
) -> Finding:
    cause = None
    if f.area == "health" and f.kind == "service-unhealthy":
        cause = next(
            (
                d
                for d in check.depends_on
                if _unhealthy(usable.get(d)) and not _reaches(d, check.source, checks)
            ),
            None,
        )
    return replace(f, cause=cause)


def _initiatives(usable: Mapping[str, CheckResult], checks: Mapping[str, Check]) -> InitiativesJson:
    """The Initiatives page's section (plan dashboard4 2.1); only called when the check exists."""
    res = usable.get(INITIATIVES_SOURCE)
    section: InitiativesJson = {
        "state": "unreadable",
        "notices": [],
        "findings": [],
        "staleDays": STALE_DAYS,
        "coverage": dict(EMPTY_COVERAGE),
        "rows": [],
    }
    if res is None:
        section["notices"].append(_notice(INITIATIVES_SOURCE, None))
        return section
    report = res.initiatives
    if res.unreadable is not None or report is None:
        section["notices"].append(_notice(INITIATIVES_SOURCE, res.unreadable or "unexpected"))
        return section
    section["state"] = "ok"
    section["notices"].extend({"source": n["source"], "text": n["text"]} for n in report.notices)
    section["coverage"] = coverage_to_json(report.coverage)
    section["rows"] = [row_to_json(r) for r in report.rows]
    if DRIFT_SOURCE in checks:
        coord = usable.get(DRIFT_SOURCE)
        if coord is None:
            section["notices"].append(_notice(DRIFT_SOURCE, None))
        elif coord.unreadable is not None:
            section["notices"].append(_notice(DRIFT_SOURCE, coord.unreadable))
        else:
            section["findings"] = [
                finding_to_json(f) for f in coord.findings if f.kind == "graph-drift"
            ]
    return section


def compose(
    results: Mapping[str, CheckResult], checks: Mapping[str, Check], now: float
) -> Snapshot:
    ages = {s: _age(results.get(s), now) for s in checks}
    fresh = {s: ages[s] <= MAX_AGE_S for s in checks}
    usable = {s: results[s] for s in checks if fresh[s] and s in results}

    findings: dict[str, list[Finding]] = {a: [] for a in AREA_ORDER}
    notices: dict[str, list[NoticeJson]] = {a: [] for a in AREA_ORDER}
    coverage: dict[str, list[str]] = {a: [] for a in AREA_ORDER}

    for source, check in checks.items():
        res = usable.get(source)
        if res is None:
            for a in check.areas:
                notices[a].append(_notice(source, None))
        elif res.unreadable is not None:
            for a in check.areas:
                notices[a].append(_notice(source, res.unreadable))
        elif source != INITIATIVES_SOURCE:  # its data reaches the Initiatives section only
            for f in res.findings:
                findings[f.area].append(_attach_cause(f, check, usable, checks))
            coverage[COVERAGE_AREA].extend(res.coverage)

    areas: list[AreaJson] = []
    for a in AREA_ORDER:
        counted = sum(1 for f in findings[a] if f.cause is None) + len(notices[a])
        state = "unreadable" if notices[a] else "problems" if findings[a] else "clear"
        areas.append(
            {
                "id": a,
                "title": AREA_TITLES[a],
                "state": state,
                "count": counted,
                "findings": [finding_to_json(f) for f in findings[a]],
                "notices": notices[a],
                "coverage": coverage[a],
            }
        )

    age_s = max(ages.values(), default=0.0)
    snapshot: Snapshot = {
        "schemaVersion": SCHEMA_VERSION,
        "ageS": age_s,
        "stale": age_s > MAX_AGE_S,
        "pollS": POLL_S,
        "areas": areas,
    }
    if INITIATIVES_SOURCE in checks:
        snapshot["initiatives"] = _initiatives(usable, checks)
    return snapshot
