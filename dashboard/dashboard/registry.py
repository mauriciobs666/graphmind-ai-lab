"""The registry: builds the checks the process runs from `Config` (plan 4.1, 9).

Seven sources (`falkordb-dev`, `ccg-falkordb`, `falkor-chat`, `cypher-mcp`,
`coordination`, `shop-spend`, `initiatives`), plus an eighth, `test-seams`, only when the test
seams are on: a seams-on service carries a permanent Health finding so it is itself an alarm
(plan 3.6, security review M4). A new source (plan 9) is one more entry in `build_checks`.

`validate` refuses what `compose` could not make sense of: duplicate sources, a check with no
`areas` (no area would ever show its failure; only the `initiatives` source, with
`page == "initiatives"`, shows its failures on that page instead), and a `depends_on` that
names itself or closes a cycle (every finding would count as "caused", leaving a red area with
a zero chip).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping, Sequence

from dashboard.checks.coordination import CoordinationCheck
from dashboard.checks.initiatives import InitiativesCheck
from dashboard.checks.probe_http import falkor_chat_probe
from dashboard.checks.probe_mcp import CypherMcpProbe
from dashboard.checks.probe_resp import ccg_probe, falkordb_dev_probe
from dashboard.checks.shop_spend import ShopSpendCheck
from dashboard.config import Config
from dashboard.identity_ro import ReadOnlyIdentity
from dashboard.model import Check, CheckResult, Finding

log = logging.getLogger("dashboard.registry")

SEAMS_SOURCE = "test-seams"
INITIATIVES_SOURCE = "initiatives"
INITIATIVES_PAGE = "initiatives"  # the one page whose check may declare no Summary area


class RegistryError(Exception):
    """The set of checks is not a valid registry."""


class SeamsEnabledCheck:
    """Reports the standing alarm that the test seams are on (a Health finding, every cycle)."""

    source = SEAMS_SOURCE
    areas = ("health",)
    depends_on: tuple[str, ...] = ()

    def __init__(self, timeout_s: float = 12.0) -> None:
        self.timeout_s = timeout_s

    def run(self) -> CheckResult:
        finding = Finding.create(
            area="health",
            kind="test-seams-enabled",
            key=SEAMS_SOURCE,
            title="Test seams enabled: this service can be steered by environment",
            source=SEAMS_SOURCE,
            detail={"hint": "DASHBOARD_TEST_SEAMS=1 is for tests; unset it for the real service"},
        )
        return CheckResult(SEAMS_SOURCE, time.monotonic(), (finding,), None)


def _is_initiatives_check(check: Check) -> bool:
    return (
        check.source == INITIATIVES_SOURCE and getattr(check, "page", "summary") == INITIATIVES_PAGE
    )


def validate(checks: Sequence[Check]) -> None:
    """Raise `RegistryError` for duplicate sources, empty `areas`, self or cyclic `depends_on`."""
    by_source: dict[str, Check] = {}
    for check in checks:
        if check.source in by_source:
            raise RegistryError(f"duplicate check source {check.source!r}")
        by_source[check.source] = check
    for check in checks:
        if not check.areas and not _is_initiatives_check(check):
            raise RegistryError(f"check {check.source!r} declares no areas")
    for check in checks:
        if _on_a_cycle(check.source, by_source):
            raise RegistryError(
                f"check {check.source!r} depends on itself (directly or in a cycle)"
            )


def _on_a_cycle(start: str, by_source: Mapping[str, Check]) -> bool:
    seen: set[str] = set()
    todo = list(by_source[start].depends_on)
    while todo:
        cur = todo.pop()
        if cur == start:
            return True
        if cur in seen or cur not in by_source:
            continue
        seen.add(cur)
        todo.extend(by_source[cur].depends_on)
    return False


def build_checks(cfg: Config) -> list[Check]:
    """The validated checks for this configuration, in display order: sources that share an area
    show their findings in this order (within a tier), and a long area hides its last ones."""
    identity = ReadOnlyIdentity(cfg.repo_root)  # one registry reader for both coordination checks
    checks: list[Check] = [
        falkordb_dev_probe(cfg),
        ccg_probe(cfg),
        falkor_chat_probe(cfg),
        CypherMcpProbe.from_config(cfg),
        CoordinationCheck(
            cfg.repo_root,
            cfg.coord_host,
            cfg.coord_port,
            cfg.coord_key,
            cfg.check_timeout_s,
            identity=identity,
        ),
        # after `coordination`: spending rows must not push the owner's questions out of sight
        ShopSpendCheck(
            cfg.shop_spend_db,
            path_is_set=cfg.shop_spend_db_is_set,
            timeout_s=cfg.check_timeout_s,
        ),
        InitiativesCheck(
            cfg.repo_root,
            cfg.coord_host,
            cfg.coord_port,
            cfg.coord_key,
            cfg.check_timeout_s,
            identity=identity,
            path=cfg.path,
        ),
    ]
    if cfg.test_seams:
        log.warning("TEST SEAMS ENABLED: this service can be steered by environment")
        checks.append(SeamsEnabledCheck(cfg.check_timeout_s))
    validate(checks)
    return checks
