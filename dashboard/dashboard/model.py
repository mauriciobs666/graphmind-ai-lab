"""Data model and interfaces every other unit codes against (plan section 4.2).

Pure data and contracts: no I/O. `compose` (D2) and `ResultStore` (D2's scheduler) are
declared here only as the signatures others import.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Literal, NotRequired, Protocol, TypedDict, get_args

SCHEMA_VERSION = 1
POLL_S = 10  # client poll interval, sent to the page as `pollS`
MAX_AGE_S = 45.0  # a result older than this is never shown as current (plan 3.5)
DETAIL_CLIP = 600
MAX_PATHS = 20  # whole paths a `graph-drift` finding may carry
PATH_MAX = 200  # code points in one path

AreaId = Literal["waiting", "execution", "health"]  # tuple order is the display priority
AREA_ORDER: tuple[AreaId, ...] = get_args(AreaId)

# Fixed reason classes (plan 3.3): the only failure vocabulary that may reach /api/state.
ReasonClass = Literal[
    "timeout",
    "refused",
    "bad-reply",
    "loading",
    "http-5xx",
    "image-not-built",
    "docker-unreachable",
    "command-changed",
    "invalid-config",
    "registry-unreadable",
    "graph-unreadable",
    "record-unreadable",
    "parse-error",
    "no-fresh-result",
    "unexpected",
]
REASON_CLASSES: frozenset[str] = frozenset(get_args(ReasonClass))

Stage = Literal["Requirements", "Design", "Building", "Testing", "Delivered", "Archived"]
STAGES: tuple[Stage, ...] = get_args(Stage)  # tuple order is the lifecycle order
STALE_DAYS = 14  # an open effort unchanged for this long is stale (FR-4)
ROW_TITLE_MAX = 140
ROW_TEXT_MAX = 200
ROW_LIST_MAX = 5  # `blocked.by` and `waiting`
ROW_DOCS_MAX = 12
PROGRESS_KEYS = ("done", "inFlight", "notStarted", "other")
COVERAGE_KEYS = ("total", "stage", "progress", "blocked", "changed")
CHANGED_RE = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z")

FindingKind = Literal[
    "question",
    "unplanned-requirement",
    "needs-changes",
    "blocked-unit",
    "blocked-item",
    "graph-drift",
    "service-unhealthy",
    "source-unreadable",
    "test-seams-enabled",
    "spend-warning",
    "spend-unknown",
]
FINDING_KINDS: frozenset[str] = frozenset(get_args(FindingKind))


def finding_id(kind: str, source: str, key: str) -> str:
    """Stable across cycles: sha1(kind|source|key)[:12]."""
    return hashlib.sha1(f"{kind}|{source}|{key}".encode()).hexdigest()[:12]


def clip(text: str, limit: int = DETAIL_CLIP) -> str:
    return text if len(text) <= limit else text[:limit]


def is_whole_path(path: object) -> bool:
    """A path the page may turn into a command: non-empty, at most PATH_MAX code points, printable.

    The one predicate shared by the `Finding` validator and the drift producer.
    """
    return isinstance(path, str) and 0 < len(path) <= PATH_MAX and path.isprintable()


@dataclass(frozen=True)
class Finding:
    id: str
    area: AreaId
    kind: str
    title: str  # one line
    detail: Mapping[str, str]  # drill-down fields; values are clipped to 600 characters
    source: str
    cause: str | None = None  # only on Health findings (plan 3.3)
    paths: tuple[str, ...] = ()  # whole repo-relative paths; `graph-drift` only

    def __post_init__(self) -> None:
        if self.area not in AREA_ORDER:
            raise ValueError(f"unknown area {self.area!r}")
        if self.kind not in FINDING_KINDS:
            raise ValueError(f"unknown finding kind {self.kind!r}")
        if self.cause is not None and self.area != "health":
            raise ValueError("cause is only allowed on health findings")
        object.__setattr__(self, "paths", tuple(self.paths))
        if self.paths:
            if self.kind != "graph-drift":
                raise ValueError("paths is only allowed on graph-drift findings")
            if len(self.paths) > MAX_PATHS:
                raise ValueError(f"paths holds at most {MAX_PATHS} entries")
            if not all(is_whole_path(p) for p in self.paths):
                raise ValueError("paths entries must be whole paths (printable, non-empty, <=200)")
        object.__setattr__(self, "title", " ".join(self.title.split()))
        object.__setattr__(
            self, "detail", {str(k): clip(str(v)) for k, v in dict(self.detail).items()}
        )

    @classmethod
    def create(
        cls,
        *,
        area: AreaId,
        kind: str,
        key: str,
        title: str,
        source: str,
        detail: Mapping[str, str] | None = None,
        cause: str | None = None,
        paths: tuple[str, ...] | list[str] = (),
    ) -> Finding:
        """Build a finding whose `id` is derived from (kind, source, key)."""
        return cls(
            id=finding_id(kind, source, key),
            area=area,
            kind=kind,
            title=title,
            detail=detail or {},
            source=source,
            cause=cause,
            paths=tuple(paths),
        )


def _state_of(stage: str | None) -> str:
    return {"Delivered": "delivered", "Archived": "archived"}.get(stage or "", "open")


def _text(value: object, name: str, *, empty: bool = False) -> str:
    """A bounded, printable (so control-free) string, or ValueError naming the field."""
    ok = isinstance(value, str) and len(value) <= ROW_TEXT_MAX and value.isprintable()
    if not ok or (not empty and not value):
        raise ValueError(f"{name} must be a printable string of 1..{ROW_TEXT_MAX} characters")
    return str(value)


def _strings(value: object, name: str) -> list[str]:
    if isinstance(value, str) or not isinstance(value, Sequence):
        raise ValueError(f"{name} must be a list of strings, not {type(value).__name__}")
    return [str(v) for v in value]


def _utc_stamp(value: object) -> bool:
    if not isinstance(value, str) or not CHANGED_RE.fullmatch(value):
        return False
    try:
        datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        return False
    return True


def _count(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


@dataclass(frozen=True)
class InitiativeRow:
    """One effort on the Initiatives page (plan `docs/plans/dashboard4.md` 2.1).

    Validated at construction like `Finding`: an invalid row never reaches `/api/state`.
    """

    id: str
    title: str
    slug: str | None
    component: str
    state: Literal["open", "delivered", "archived"]
    stage: str | None  # a member of STAGES; None reads "not recorded"
    progress: Mapping[str, int] | None
    blocked: Mapping[str, list[str]] | None  # {"by": [...]}; None = no Needs recorded
    waiting: Sequence[str]
    changed: str | None  # UTC `YYYY-MM-DDTHH:MM:SSZ`
    ageDays: int | None  # display only
    stale: bool
    flagged: bool
    docs: Sequence[str]
    docsMore: int

    def __post_init__(self) -> None:
        _text(self.id, "id")
        _text(self.component, "component")
        if self.slug is not None:
            _text(self.slug, "slug")
        if self.stage is not None and self.stage not in STAGES:
            raise ValueError(f"unknown stage {self.stage!r}")
        if self.state != _state_of(self.stage):
            raise ValueError(f"state {self.state!r} does not follow stage {self.stage!r}")
        if self.state != "open" and (self.stale or self.flagged):
            raise ValueError("only an open row may be stale or flagged")
        object.__setattr__(self, "title", clip(" ".join(self.title.split()), ROW_TITLE_MAX))
        if self.progress is not None:
            prog = dict(self.progress)
            if set(prog) != set(PROGRESS_KEYS) or not all(_count(v) for v in prog.values()):
                raise ValueError("progress needs the four non-negative integer counts")
            object.__setattr__(self, "progress", prog)
        if self.blocked is not None:
            blocked = dict(self.blocked)
            if "by" not in blocked:
                raise ValueError("blocked needs a `by` list")
            by = [clip(b, ROW_TEXT_MAX) for b in _strings(blocked["by"], "by")]
            if len(by) > ROW_LIST_MAX:
                raise ValueError(f"blocked.by holds at most {ROW_LIST_MAX} entries")
            object.__setattr__(self, "blocked", {"by": by})
        waiting = _strings(self.waiting, "waiting")
        if len(waiting) > ROW_LIST_MAX:
            raise ValueError(f"waiting holds at most {ROW_LIST_MAX} entries")
        object.__setattr__(self, "waiting", [clip(w, ROW_TEXT_MAX) for w in waiting])
        docs = _strings(self.docs, "docs")
        object.__setattr__(self, "docs", docs)
        if len(self.docs) > ROW_DOCS_MAX:
            raise ValueError(f"docs holds at most {ROW_DOCS_MAX} entries")
        if not all(is_whole_path(d) for d in self.docs):
            raise ValueError("docs entries must be whole paths (printable, non-empty, <=200)")
        if not _count(self.docsMore):
            raise ValueError("docsMore must be a non-negative integer")
        if self.changed is not None and not _utc_stamp(self.changed):
            raise ValueError(f"changed must be UTC YYYY-MM-DDTHH:MM:SSZ, got {self.changed!r}")
        if (self.changed is None) != (self.ageDays is None):
            raise ValueError("ageDays is present exactly when changed is")
        if self.ageDays is not None and not _count(self.ageDays):
            raise ValueError("ageDays must be a non-negative integer")
        if self.stale and self.changed is None:
            raise ValueError("a stale row needs a known changed date")
        if self.state == "open" and self.ageDays is not None:
            if self.stale != (self.ageDays >= STALE_DAYS):
                raise ValueError(f"stale must equal (ageDays >= {STALE_DAYS})")
        reason = bool((self.blocked and self.blocked["by"]) or self.waiting or self.stale)
        if self.flagged != (self.state == "open" and reason):
            raise ValueError("flagged exactly when an open row is stale, blocked or waiting")


@dataclass(frozen=True)
class InitiativeCoverage:
    """How many of the `total` non-retired features have each fact recorded."""

    total: int
    stage: int
    progress: int
    blocked: int
    changed: int

    def __post_init__(self) -> None:
        if not all(_count(getattr(self, k)) for k in COVERAGE_KEYS):
            raise ValueError("coverage counts must be non-negative integers")
        if any(getattr(self, k) > self.total for k in COVERAGE_KEYS):
            raise ValueError("coverage count above total")


def _notice_of(raw: object) -> dict[str, str]:
    """A check-level notice, validated and clipped so `compose` can never raise on it."""
    if not isinstance(raw, Mapping):
        raise ValueError("notice must be a mapping with `source` and `text`")
    source, text = raw.get("source"), raw.get("text")
    if not isinstance(source, str) or not isinstance(text, str):
        raise ValueError("notice needs string `source` and `text`")
    return {"source": clip(source, ROW_TEXT_MAX), "text": clip(text, DETAIL_CLIP)}


@dataclass(frozen=True)
class InitiativesReport:
    """What the `initiatives` check returns: every row plus the coverage line."""

    rows: Sequence[InitiativeRow]
    coverage: InitiativeCoverage
    notices: Sequence[Mapping[str, str]] = ()  # the check's own, e.g. a degraded git read

    def __post_init__(self) -> None:
        if not all(isinstance(r, InitiativeRow) for r in self.rows):
            raise ValueError("rows must all be InitiativeRow")
        object.__setattr__(self, "rows", tuple(self.rows))
        object.__setattr__(self, "notices", tuple(_notice_of(n) for n in self.notices))


@dataclass(frozen=True)
class CheckResult:
    source: str  # the check's own: falkordb-dev, coordination, shop-spend, ...
    observed_at: float  # time.monotonic() at completion
    findings: tuple[Finding, ...]
    # None = readable. Else a member of ReasonClass; compose turns it into one notice
    # per area. Raw failure text is logged, never stored here.
    unreadable: ReasonClass | None
    coverage: tuple[str, ...] = ()
    initiatives: InitiativesReport | None = None  # only the `initiatives` check sets it

    def __post_init__(self) -> None:
        if self.unreadable is not None and self.unreadable not in REASON_CLASSES:
            raise ValueError(f"unreadable must be a ReasonClass, got {self.unreadable!r}")


class Check(Protocol):
    source: str
    areas: tuple[AreaId, ...]
    depends_on: tuple[str, ...]
    timeout_s: float

    def run(self) -> CheckResult:
        """May raise; the scheduler maps an exception to unreadable."""
        ...


class ResultStore(Protocol):  # implemented by D2's scheduler; D5 uses a fake
    def latest(self) -> Mapping[str, CheckResult]: ...

    def sources(self) -> Mapping[str, Check]: ...


class FindingJson(TypedDict):
    id: str
    area: str
    kind: str
    title: str
    detail: dict[str, str]
    source: str
    cause: str | None
    paths: NotRequired[list[str]]  # only when non-empty


class NoticeJson(TypedDict):
    source: str
    text: str


class AreaJson(TypedDict):
    id: str
    title: str
    state: Literal["clear", "problems", "unreadable"]
    count: int  # excludes findings that carry a `cause`
    findings: list[FindingJson]
    notices: list[NoticeJson]
    coverage: list[str]


class InitiativeRowJson(TypedDict):
    id: str
    title: str
    slug: str | None
    component: str
    state: str
    stage: str | None
    progress: dict[str, int] | None
    blocked: dict[str, list[str]] | None
    waiting: list[str]
    changed: str | None
    ageDays: int | None
    stale: bool
    flagged: bool
    docs: list[str]
    docsMore: int


class InitiativesJson(TypedDict):
    state: Literal["ok", "unreadable"]
    notices: list[NoticeJson]
    findings: list[FindingJson]
    staleDays: int
    coverage: dict[str, int]
    rows: list[InitiativeRowJson]


class Snapshot(TypedDict):
    """The `GET /api/state` body."""

    schemaVersion: int
    ageS: float
    stale: bool
    pollS: int
    areas: list[AreaJson]
    initiatives: NotRequired[InitiativesJson]  # only when the `initiatives` check is registered


def finding_to_json(f: Finding) -> FindingJson:
    out: FindingJson = {
        "id": f.id,
        "area": f.area,
        "kind": f.kind,
        "title": f.title,
        "detail": dict(f.detail),
        "source": f.source,
        "cause": f.cause,
    }
    if f.paths:
        out["paths"] = list(f.paths)
    return out


def row_to_json(r: InitiativeRow) -> InitiativeRowJson:
    return {
        "id": r.id,
        "title": r.title,
        "slug": r.slug,
        "component": r.component,
        "state": r.state,
        "stage": r.stage,
        "progress": None if r.progress is None else dict(r.progress),
        "blocked": None if r.blocked is None else {"by": list(r.blocked["by"])},
        "waiting": list(r.waiting),
        "changed": r.changed,
        "ageDays": r.ageDays,
        "stale": r.stale,
        "flagged": r.flagged,
        "docs": list(r.docs),
        "docsMore": r.docsMore,
    }


def coverage_to_json(c: InitiativeCoverage) -> dict[str, int]:
    return {k: getattr(c, k) for k in COVERAGE_KEYS}


class ComposeFn(Protocol):
    """Signature of `dashboard.compose.compose` (D2): pure; D5 imports it."""

    def __call__(
        self, results: Mapping[str, CheckResult], checks: Mapping[str, Check], now: float
    ) -> Snapshot: ...
