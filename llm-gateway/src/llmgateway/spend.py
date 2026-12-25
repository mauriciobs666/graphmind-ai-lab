"""What the calls of the simple key mode cost: the sums over its spending record
(docs/plans/simple-hosted-key.md §3.3, FR-15). Adds and creates nothing."""

import argparse
import contextlib
import os
import sqlite3
import sys
import urllib.parse
from collections.abc import Mapping, Sequence
from dataclasses import astuple, dataclass

from llmgateway.keyholder import UNRELEASED_STATUSES
from llmgateway.simplekey import BUSY_WAIT_S, RECORD_VERSION, spend_path


class SpendUnreadable(Exception):
    """There is a record, but its sums cannot be told: never to be shown as zero."""


@dataclass(frozen=True, slots=True)
class Figures:
    """`refused`: calls the provider answered with an error status that is never billed. `unknown`:
    every other call without a known cost, such as a timeout. Each sum covers the calls whose own
    figure is known: the tokens of another model's reply count, its cost does not."""

    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_nanousd: int = 0
    refused: int = 0
    unknown: int = 0


@dataclass(frozen=True, slots=True)
class SpendTotals:
    overall: Figures
    components: Mapping[str, Figures]


_REFUSED = f"""cost_nanousd IS NULL AND http_status >= 400
    AND http_status NOT IN ({", ".join(map(str, sorted(UNRELEASED_STATUSES)))})"""
_SUMS = f"""SELECT component, COUNT(*),
    COALESCE(SUM(input_tokens), 0), COALESCE(SUM(output_tokens), 0),
    COALESCE(SUM(cost_nanousd), 0),
    COALESCE(SUM({_REFUSED}), 0),
    COALESCE(SUM(cost_nanousd IS NULL), 0) - COALESCE(SUM({_REFUSED}), 0)
    FROM simple_key_calls {{where}} GROUP BY component ORDER BY component"""


def _read(path: str, where: str, values: Sequence[str]) -> list[tuple]:
    # Not `mode=ro`: only a connection that may write can take back what a killed writer left
    # half done. `rw` creates no file either.
    uri = f"file:{urllib.parse.quote(path)}?mode=rw"
    with contextlib.closing(sqlite3.connect(uri, uri=True, timeout=BUSY_WAIT_S)) as db:
        (version,) = db.execute("PRAGMA user_version").fetchone()
        if version == 0 and not db.execute("SELECT 1 FROM sqlite_master").fetchone():
            return []  # created, but its first call was never written
        if version != RECORD_VERSION:
            raise SpendUnreadable(f"{path} has the unknown version {version}")
        return db.execute(_SUMS.format(where=where), values).fetchall()


def _figures(
    path: str | os.PathLike[str], where: str = "", values: Sequence[str] = ()
) -> dict[str, Figures]:
    """By component. No record means no calls."""
    path = os.fspath(path)
    try:
        os.stat(path)
        rows = _read(path, where, values)
    except FileNotFoundError:
        rows = []
    except (OSError, sqlite3.Error) as exc:
        raise SpendUnreadable(f"{path}: {type(exc).__name__}: {exc}") from exc
    return {component: Figures(*sums) for component, *sums in rows}


def totals(path: str | os.PathLike[str]) -> SpendTotals:
    components = _figures(path)
    columns = zip(*map(astuple, components.values()), strict=True)
    return SpendTotals(Figures(*map(sum, columns)), components)


def run_figures(path: str | os.PathLike[str], component: str, run_id: str) -> Figures:
    """The figures of one run of a component, its retried attempts included. All zero, `calls` too,
    when the record has no such run or does not exist."""
    found = _figures(path, "WHERE component = ? AND run_id = ?", (component, run_id))
    return found.get(component, Figures())


_HEADINGS = ("component", "calls", "input tokens", "output tokens", "US$", "refused", "unknown")


def _line(name: str, f: Figures) -> tuple[str, ...]:
    tokens = (f"{f.input_tokens:,}", f"{f.output_tokens:,}")
    dollars = f"{f.cost_nanousd / 1e9:,.6f}"
    return (name, f"{f.calls:,}", *tokens, dollars, f"{f.refused:,}", f"{f.unknown:,}")


def _shown(found: SpendTotals) -> str:
    table = [_HEADINGS, *(_line(name, f) for name, f in found.components.items())]
    table.append(_line("total", found.overall))
    widths = [max(map(len, column)) for column in zip(*table, strict=True)]
    lines = []
    for first, *rest in table:
        cells = [first.ljust(widths[0]), *map(str.rjust, rest, widths[1:])]
        lines.append("  ".join(cells))
    lines += ["", "US$ is an estimate. `refused`: the provider answered with an error."]
    if unknown := found.overall.unknown:
        calls = "1 call" if unknown == 1 else f"{unknown:,} calls"
        lines.append(
            f"The cost of {calls} is unknown, such as after a timeout, and not in the sum: the "
            "real cost may be higher."
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    argparse.ArgumentParser(
        prog="spend", description="Calls, tokens and estimated cost of the simple key mode."
    ).parse_args(argv)
    path = spend_path()
    try:
        found = totals(path)
    except SpendUnreadable as exc:
        print(f"The spending record cannot be read: {exc}", file=sys.stderr)
        return 1
    print(_shown(found) if found.overall.calls else f"No hosted calls are recorded ({path}).")
    return 0
