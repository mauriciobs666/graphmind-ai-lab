"""Data model and interfaces every other unit codes against (plan section 4.2).

Pure data and contracts: no I/O. `compose` (D2) and `ResultStore` (D2's scheduler) are
declared here only as the signatures others import.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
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
    "parse-error",
    "no-fresh-result",
    "unexpected",
]
REASON_CLASSES: frozenset[str] = frozenset(get_args(ReasonClass))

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


@dataclass(frozen=True)
class CheckResult:
    source: str  # falkordb-dev | ccg-falkordb | falkor-chat | cypher-mcp | coordination
    observed_at: float  # time.monotonic() at completion
    findings: tuple[Finding, ...]
    # None = readable. Else a member of ReasonClass; compose turns it into one notice
    # per area. Raw failure text is logged, never stored here.
    unreadable: ReasonClass | None
    coverage: tuple[str, ...] = ()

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


class Snapshot(TypedDict):
    """The `GET /api/state` body."""

    schemaVersion: int
    ageS: float
    stale: bool
    pollS: int
    areas: list[AreaJson]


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


class ComposeFn(Protocol):
    """Signature of `dashboard.compose.compose` (D2): pure; D5 imports it."""

    def __call__(
        self, results: Mapping[str, CheckResult], checks: Mapping[str, Check], now: float
    ) -> Snapshot: ...
