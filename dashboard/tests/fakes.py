"""Fake `Check` objects shared by the scheduler and compose tests."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from dashboard.model import AreaId, CheckResult, Finding


@dataclass
class FakeCheck:
    source: str
    areas: tuple[AreaId, ...] = ("health",)
    depends_on: tuple[str, ...] = ()
    timeout_s: float = 1.0
    behaviour: Callable[[], CheckResult] | None = None
    calls: int = field(default=0)

    def run(self) -> CheckResult:
        self.calls += 1
        if self.behaviour is not None:
            return self.behaviour()
        return CheckResult(self.source, 0.0, (), None)


def finding(
    source: str,
    area: AreaId = "health",
    kind: str = "service-unhealthy",
    key: str = "k",
    title: str = "t",
) -> Finding:
    return Finding.create(area=area, kind=kind, key=key, title=title, source=source)


def result(source: str, at: float, *findings: Finding, unreadable=None, coverage=()) -> CheckResult:
    return CheckResult(source, at, tuple(findings), unreadable, tuple(coverage))
