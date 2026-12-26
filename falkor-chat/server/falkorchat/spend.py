"""The shop's spending record: what each paid model call cost, and the owner's warnings
(FR-19; docs/plans/cyber-storefront.md §3.9).

Three layers, all in this file:

  * `counting_transport` wraps the HTTP transport of one model (`modelconfig` applies it). A
    call to an address on this machine or a private network passes through untouched. Any
    other call gets a row **before** it is sent, completed when it ends. With a *test
    record* it is the other way round: local calls get the row, and no other is sent.
  * `SpendCounter` is the server's side of the record. **It never raises**: a call that cannot
    be written waits in memory and is written later, and until then `counting` is False.
  * `SpendRecord` is the SQLite file. Its schema and views are `spend_schema.sql`, the contract
    every reader uses; the totals, the unknown calls and the open notices are defined there
    and nowhere else.

The rule behind every branch: a cost that is not certain is *unknown*, never zero.

Standard library only, and no import from this package, so scripts and tests can load this
file by path. Run as a program it is `scripts/shop_spend.sh`.

No conversation text, address or credential is stored or logged.
"""

from __future__ import annotations

import argparse
import http.client
import ipaddress
import logging
import os
import re
import socket
import sqlite3
import sys
import threading
import time
import urllib.request
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from decimal import ROUND_CEILING, Decimal, InvalidOperation
from functools import cache
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

_log = logging.getLogger("falkorchat.spend")

SCHEMA_VERSION = 1
_SCHEMA_PATH = Path(__file__).with_name("spend_schema.sql")

DEFAULT_DB = "~/.local/state/graphmind-ai-lab/spend.sqlite3"
# A record whose file name ends like this is a test record (§3.10); nothing else makes one.
TEST_SUFFIX = ".test.sqlite3"
TEST_RECORD_TEXT = "Test spending record: paid models are blocked"
NANOS_PER_USD = 1_000_000_000
# An open row is unknown this long after it was written (`calls.overdue_at`). The views use
# the same 10 minutes for rows dated in the future.
OVERDUE_MS = 600_000
# How long one write waits for another process before the call is kept in memory instead.
LOCK_WAIT_S = 2.0
# The same once a write has failed, until one works: a visitor's turn is not to stand still
# for the full time at every call of a long outage.
LOCK_WAIT_FAILING_S = 0.1
# After an outage the waiting calls are written in parts, each its own transaction, with a
# pause in which other writers get the lock (SQLite's waiters try again every 0.1 s at most).
WAITING_PART = 50
WAITING_PAUSE_S = 0.1


def now_ms() -> int:
    return time.time_ns() // 1_000_000


# ── configuration, shared by the server and the script ───────────────────────


def db_path_from_env() -> str:
    """`FALKORCHAT_SPEND_DB`, else the default. A relative path is kept as it is, and then
    refused by `SpendRecord`: the server and the script would resolve it differently."""
    return str(Path(os.environ.get("FALKORCHAT_SPEND_DB") or DEFAULT_DB).expanduser())


def is_test_record(path: str | Path) -> bool:
    """By the name alone, also when only the file a link leads to has such a name: paid calls
    must not end up in a test record under either name."""
    return any(str(p).endswith(TEST_SUFFIX) for p in (path, os.path.realpath(path)))


def warn_step_from_env() -> int:
    """`FALKORCHAT_SPEND_WARN_USD` (default 5) in billionths of a dollar."""
    raw = os.environ.get("FALKORCHAT_SPEND_WARN_USD") or "5"
    try:
        usd = Decimal(raw)
        if usd.is_finite() and usd >= Decimal("0.01"):
            return int(usd * NANOS_PER_USD)
    except InvalidOperation:
        pass
    raise ValueError(
        f"FALKORCHAT_SPEND_WARN_USD={raw!r} must be an amount in US dollars, at least 0.01"
    )


# ── prices ───────────────────────────────────────────────────────────────────

_MAX_PRICE = Decimal(100_000)  # US$ per million tokens; above this it is a typing error
_MAX_TOKENS = 100_000_000      # per call; above this the count is not believable


@dataclass(frozen=True)
class TokenPrice:
    """US dollars per million tokens. `long` is (`over`, input, output): a prompt of more than
    `over` tokens is charged at those prices for the whole call."""

    input: Decimal
    output: Decimal
    long: tuple[int, Decimal, Decimal] | None = None

    def cost(self, input_tokens: int, output_tokens: int) -> int:
        """In billionths of a dollar, a part of one rounded up."""
        price_in, price_out = self.input, self.output
        if self.long is not None and input_tokens > self.long[0]:
            _, price_in, price_out = self.long
        # US$ per million tokens x 10^9 / 10^6
        nanos = (input_tokens * price_in + output_tokens * price_out) * 1000
        return int(nanos.to_integral_value(rounding=ROUND_CEILING))


# Read 2026-12-25 at https://platform.claude.com/docs/en/models/haiku-5-5/overview.
# An overlay entry `models.<ref>.price` replaces it without a code change:
#   {"input": 0.1, "output": 0.5, "long": {"over": 100000, "input": 0.5, "output": 2.5}}
PRICES: dict[str, TokenPrice] = {
    "anthropic/claude-haiku-5-5": TokenPrice(
        Decimal("0.10"), Decimal("0.50"), (100_000, Decimal("0.50"), Decimal("2.50"))
    ),
}

_warned_prices: set[str] = set()


def _amount(value: Any) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("not a number")
    amount = Decimal(str(value))
    if not amount.is_finite() or not 0 <= amount <= _MAX_PRICE:
        raise ValueError("out of range")
    return amount


def _parse_price(raw: Any) -> TokenPrice:
    if not isinstance(raw, Mapping) or not {"input", "output"} <= set(raw) <= {
        "input", "output", "long"
    }:
        raise ValueError("needs input and output, and may have long")
    long = None
    if "long" in raw:
        tier = raw["long"]
        if not isinstance(tier, Mapping) or set(tier) != {"over", "input", "output"}:
            raise ValueError("long needs over, input and output")
        over = tier["over"]
        if isinstance(over, bool) or not isinstance(over, int) or over < 0:
            raise ValueError("long.over must be a number of tokens")
        long = (over, _amount(tier["input"]), _amount(tier["output"]))
    price = TokenPrice(_amount(raw["input"]), _amount(raw["output"]), long)
    if price.input == price.output == 0 or (long is not None and long[1] == long[2] == 0):
        # A placeholder would record paid calls as free. A model that is free is one on this
        # machine, whose calls are not counted, so its price is never used.
        raise ValueError("input and output are both zero")
    return price


def price_for(ref: str, settings: Mapping[str, Any]) -> TokenPrice | None:
    """The price of `ref`: the overlay's `price` setting when present, else the constant.
    A `price` that cannot be used means *no known price*, never the constant: the owner meant
    to change it, so the constant is known to be wrong."""
    if "price" not in settings:
        return PRICES.get(ref)
    try:
        return _parse_price(settings["price"])
    except ValueError as exc:
        if ref not in _warned_prices:
            _warned_prices.add(ref)
            _log.warning(
                "model %s: its price in the model overlay cannot be used (%s); the cost of "
                "its calls is recorded as unknown", ref, exc,
            )
        return None


# ── which addresses are counted ──────────────────────────────────────────────

_LOCAL_NETWORKS = tuple(
    ipaddress.ip_network(net)
    for net in (
        "127.0.0.0/8", "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "169.254.0.0/16",
        "::1/128", "fc00::/7", "fe80::/10",
    )
)


def _is_local_ip(text: str) -> bool:
    ip = ipaddress.ip_address(text)
    if ip.version == 6 and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return any(ip in net for net in _LOCAL_NETWORKS if net.version == ip.version)


def is_local_address(url: str) -> bool:
    """True only when every address the URL's host leads to is on this machine or a private
    network. Any doubt (no host, a name that does not resolve, mixed answers) is False, so
    the call is counted. The name itself proves nothing and is never looked at."""
    try:
        host = urlsplit(url).hostname
        if not host:
            return False
        try:
            return _is_local_ip(host)
        except ValueError:
            # a name, or an unusual spelling of a number: ask what connecting would ask
            answers = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
            return bool(answers) and all(_is_local_ip(a[4][0]) for a in answers)
    except (ValueError, OSError):  # UnicodeError is a ValueError, gaierror an OSError
        return False


class PaidCallBlockedError(RuntimeError):
    """The call would have left this machine and its private networks, although a test record
    is in use, or although its address was local a moment ago and so it was not counted. Not a
    `ProviderCallError`, so neither a retry nor a fallback model hides it."""


def _connect_local(address: tuple[str, int], *args: Any, **kwargs: Any) -> socket.socket:
    """`socket.create_connection`, to nowhere but a local address. The name is asked for once
    and the connection goes to that answer, so a name that has moved since
    `is_local_address` looked cannot lead anywhere else."""
    answers = socket.getaddrinfo(*address, type=socket.SOCK_STREAM)
    if not all(_is_local_ip(a[4][0]) for a in answers):
        raise PaidCallBlockedError("not called: its address no longer leads to this machine")
    for last, (*_, found) in enumerate(answers, 1):
        host, port, *more = found
        if more and more[1] and "%" not in host:  # `fe80::…` needs its network interface
            host = f"{host}%{more[1]}"
        try:
            return socket.create_connection((host, port), *args, **kwargs)
        except OSError:
            if last == len(answers):
                raise
    raise OSError("the name has no address")


class _LocalHTTPConnection(http.client.HTTPConnection):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._create_connection = _connect_local


class _LocalHTTPSConnection(http.client.HTTPSConnection):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._create_connection = _connect_local


class _LocalHTTPHandler(urllib.request.HTTPHandler):
    def http_open(self, req: urllib.request.Request) -> Any:
        return self.do_open(_LocalHTTPConnection, req)


class _LocalHTTPSHandler(urllib.request.HTTPSHandler):
    def https_open(self, req: urllib.request.Request) -> Any:
        return self.do_open(_LocalHTTPSConnection, req)


class _NoRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *_args: Any) -> None:
        return None  # the redirect is then an ordinary HTTP error


@cache
def _local_opener() -> urllib.request.OpenerDirector:
    """Built once: building it loads all certificates. Threads can share it, because what
    belongs to a call is kept in its request and its own connection."""
    return urllib.request.build_opener(
        urllib.request.ProxyHandler({}), _NoRedirects, _LocalHTTPHandler, _LocalHTTPSHandler
    )


def open_local_only(request: urllib.request.Request, *, timeout: float) -> Any:
    """`urllib.request.urlopen` for calls to local addresses: connects only to this machine
    and its private networks, uses no proxy from the environment and follows no redirect."""
    return _local_opener().open(request, timeout=timeout)


# ── the outcome of a call ────────────────────────────────────────────────────


@dataclass(frozen=True)
class Outcome:
    """How a call ended: `known` (with its cost), `free` or `unknown`."""

    status: str
    cost: int | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None


_UNKNOWN = Outcome("unknown")


def _token_count(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= _MAX_TOKENS:
        return None
    return value


def answered_outcome(body: Any, price: TokenPrice | None) -> Outcome:
    """A call that was answered: its cost, or `unknown` without a usable token count or price.

    Two counts that look usable are not: a prompt of zero tokens (nothing was measured), and a
    `total_tokens` above the sum of the two parts (some providers list thinking tokens only
    there, and charge for them). A `total_tokens` that is there but is no count is a doubt
    of the same kind."""
    usage = body.get("usage") if isinstance(body, Mapping) else None
    if not isinstance(usage, Mapping):
        return _UNKNOWN
    tokens_in = _token_count(usage.get("prompt_tokens"))
    tokens_out = _token_count(usage.get("completion_tokens"))
    if not tokens_in or tokens_out is None:
        return _UNKNOWN
    if "total_tokens" in usage:
        total = _token_count(usage["total_tokens"])
        if total is None or total > tokens_in + tokens_out:
            return _UNKNOWN
    if price is None:
        return Outcome("unknown", None, tokens_in, tokens_out)
    return Outcome("known", price.cost(tokens_in, tokens_out), tokens_in, tokens_out)


def failed_outcome(exc: BaseException) -> Outcome:
    """A call that raised. `free` only when the provider refused it (a `4xx` except `408`) or
    was never reached (connection refused, address not found); `unknown` otherwise.

    `kind="connection"` alone does not separate these, because a connection lost while sending
    has it too, so the underlying error decides. Read with `getattr`: this file does not
    import `transport.ProviderCallError`."""
    if isinstance(exc, PaidCallBlockedError):
        return Outcome("free")
    kind, status = getattr(exc, "kind", None), getattr(exc, "status", None)
    if kind == "http" and isinstance(status, int) and 400 <= status < 500 and status != 408:
        return Outcome("free")
    reason = getattr(exc.__cause__, "reason", None)
    if kind == "connection" and isinstance(reason, (ConnectionRefusedError, socket.gaierror)):
        return Outcome("free")
    return _UNKNOWN


def counting_transport(
    transport: Callable[[str, dict[str, Any]], dict[str, Any]],
    *,
    local: Callable[[str, dict[str, Any]], dict[str, Any]],
    counter: SpendCounter,
    model: str,
    price: TokenPrice | None,
) -> Callable[[str, dict[str, Any]], dict[str, Any]]:
    """`transport`, with each call to a counted address recorded. What it sends, returns and
    raises is unchanged, except that with a test record it refuses any address that is not
    local.

    A call to a local address goes through `local`, which must connect with
    `open_local_only`: this function sees only the address that is asked for, not where the
    connection goes, and a name can lead elsewhere a moment later."""

    def _counted(url: str, payload: dict[str, Any]) -> dict[str, Any]:
        send = transport
        if is_local_address(url):
            if not counter.record.is_test:
                return local(url, payload)
            send = local
        elif counter.record.is_test:
            raise PaidCallBlockedError(
                f"{model} was not called: a test spending record is in use "
                "(FALKORCHAT_SPEND_DB), so paid models are blocked"
            )
        entry = counter.start(model)
        try:
            body = send(url, payload)
        except BaseException as exc:
            counter.finish(entry, failed_outcome(exc))
            raise
        counter.finish(entry, answered_outcome(body, price))
        return body

    return _counted


# ── the record ───────────────────────────────────────────────────────────────


class SpendRecordError(Exception):
    """The record cannot be read or written: unreadable, locked, or not a version 1 record."""


class SpendRecordMissingError(SpendRecordError):
    """There is no file at the path (only when the file system itself says "not found")."""


class NoSuchNoticeError(Exception):
    """The id was never a notice."""


@dataclass(frozen=True)
class Entry:
    """One call. `outcome` is None while it runs."""

    id: str
    model: str
    started_at: int
    outcome: Outcome | None = None
    finished_at: int | None = None


@dataclass(frozen=True)
class Notice:
    """A row of the view `notices`."""

    id: str
    total: int
    at: int
    calls: int | None


@dataclass(frozen=True)
class Summary:
    """The view `spend`, with the open notices: US$ steps in order, then unknown calls."""

    total: int
    calls: int
    unknown_calls: int
    highest_cost: int | None
    notices: tuple[Notice, ...]
    dismissed_steps: tuple[Notice, ...] = ()  # only the terminal needs these


_STEP_ID = re.compile(r"([0-9]{1,9})(?:\.([0-9]{1,9}))?", re.ASCII)
_UNKNOWN_ID = re.compile(r"unknown:([0-9]{1,18})", re.ASCII)


class SpendRecord:
    """The SQLite file. Every method opens and closes its own connection, so it can be used
    from any thread. All of them raise `SpendRecordError` when the file cannot be used."""

    def __init__(
        self,
        path: str | Path,
        *,
        warn_step: int = 5 * NANOS_PER_USD,
        clock: Callable[[], int] = now_ms,
        timeout: float = LOCK_WAIT_S,
    ) -> None:
        self.path = str(path)
        self.is_test = is_test_record(path)
        self._warn_step = warn_step
        self._clock = clock
        self._timeout = timeout

    # connections ............................................................

    @contextmanager
    def _connection(
        self, *, create: bool, max_wait: float | None = None
    ) -> Iterator[sqlite3.Connection]:
        """A connection that may write, on a checked version. It must be able to write even to
        read: that is what repairs a file whose writer was killed while saving."""
        conn = None
        try:
            if not os.path.isabs(self.path):
                raise SpendRecordError(f"the path must be absolute: {self.path!r}")
            if self.is_test and not os.path.realpath(self.path).endswith(TEST_SUFFIX):
                raise SpendRecordError("this test record is a link to a file that is not one")
            if create:
                os.makedirs(os.path.dirname(self.path), exist_ok=True)
            else:
                os.stat(self.path)
            timeout = self._timeout if max_wait is None else min(self._timeout, max_wait)
            conn = sqlite3.connect(self.path, timeout=timeout, isolation_level=None)
            self._check_version(conn, create=create)
            yield conn
        except FileNotFoundError as exc:
            raise SpendRecordMissingError(f"no record at {self.path}") from exc
        except (sqlite3.Error, OSError) as exc:
            raise SpendRecordError(f"{type(exc).__name__}: {exc}") from exc
        finally:
            if conn is not None:
                conn.close()  # rolls back whatever was not committed

    def _check_version(self, conn: sqlite3.Connection, *, create: bool) -> None:
        [version] = conn.execute("PRAGMA user_version").fetchone()
        if version == SCHEMA_VERSION:
            return
        if version == 0 and create:
            if conn.execute("SELECT 1 FROM sqlite_master").fetchone() is None:
                # One transaction. Two processes may both get here: `IF NOT EXISTS` makes the
                # second a no-op.
                schema = _SCHEMA_PATH.read_text(encoding="utf-8")
                conn.executescript(f"BEGIN IMMEDIATE;\n{schema}\nCOMMIT;")
                return
            [version] = conn.execute("PRAGMA user_version").fetchone()
            if version == SCHEMA_VERSION:  # created between the two reads
                return
        raise SpendRecordError(f"not a version {SCHEMA_VERSION} spending record: {self.path}")

    @staticmethod
    @contextmanager
    def _transaction(conn: sqlite3.Connection) -> Iterator[None]:
        """`BEGIN IMMEDIATE`: take the write lock before reading, so two processes wait for
        each other. A plain `BEGIN` that reads first fails at once instead."""
        conn.execute("BEGIN IMMEDIATE")
        yield
        conn.execute("COMMIT")

    # writing .................................................................

    def write(self, entries: Iterable[Entry], *, max_wait: float | None = None) -> None:
        """Save `entries` in one transaction, creating the record if needed. Repeating an entry
        changes nothing: a missing row is added, an open row is completed, a completed one is
        left alone. With no entries it only checks that the record can be written.

        The whole table is read once for the total and for the last unknown moment, not for
        each entry; the lock keeps both true until the end. `max_wait` shortens the wait for
        another process's lock."""
        entries = list(entries)
        with (
            self._connection(create=True, max_wait=max_wait) as conn, self._transaction(conn)
        ):
            last = self._store_unknown_moments(conn)
            total = self._total(conn) if any(e.outcome is not None for e in entries) else 0
            for entry in entries:
                total = self._apply(conn, entry, total, last)

    def _apply(
        self, conn: sqlite3.Connection, entry: Entry, total: int, last: int
    ) -> int:
        """Save one entry; returns the record's total after it. `total` is the one before it,
        `last` the latest `unknown_at` before this transaction (calls that become unknown in
        one transaction may share a moment: no notice shows one without the other)."""
        now = self._clock()
        row = conn.execute("SELECT status FROM calls WHERE id = ?", (entry.id,)).fetchone()
        if row is None:
            conn.execute(
                "INSERT INTO calls (id, component, model, status, started_at, overdue_at) "
                "VALUES (?, 'shop', ?, 'open', ?, ?)",
                (entry.id, entry.model, entry.started_at, now + OVERDUE_MS),
            )
        if entry.outcome is None or (row is not None and row[0] != "open"):
            return total
        outcome = entry.outcome
        unknown_at = None
        if outcome.status == "unknown":
            # The moment of writing, and later than every earlier one: a notice already shown
            # cannot cover this call. COALESCE keeps the moment an overdue call already has.
            unknown_at = max(now, last + 1)
        conn.execute(
            "UPDATE calls SET status = ?, cost = ?, input_tokens = ?, output_tokens = ?, "
            "finished_at = ?, unknown_at = COALESCE(unknown_at, ?) WHERE id = ?",
            (outcome.status, outcome.cost, outcome.input_tokens, outcome.output_tokens,
             entry.finished_at, unknown_at, entry.id),
        )
        after = total + (outcome.cost or 0)
        step = self._warn_step
        for count in range(total // step + 1, after // step + 1):
            # The total never falls and this is under the lock, so no step comes twice. Should
            # someone delete calls by hand, IGNORE keeps a dismissed step dismissed; REPLACE
            # would open it again.
            conn.execute(
                "INSERT OR IGNORE INTO warnings (step, total, at) VALUES (?, ?, ?)",
                (count * step, after, now),
            )
        return after

    @staticmethod
    def _total(conn: sqlite3.Connection) -> int:
        return conn.execute("SELECT total FROM spend").fetchone()[0]

    @staticmethod
    def _last_unknown_at(conn: sqlite3.Connection) -> int:
        return conn.execute("SELECT COALESCE(MAX(unknown_at), 0) FROM calls").fetchone()[0]

    _UNSTORED = (
        "SELECT u.id, u.unknown_at, c.overdue_at <= clock.now, clock.now "
        "FROM unknown_calls AS u JOIN calls AS c ON c.id = u.id, clock "
        "WHERE c.unknown_at IS NULL"
    )

    def _store_unknown_moments(self, conn: sqlite3.Connection) -> int:
        """Store `unknown_at` for calls that became unknown by the clock, inside a write
        transaction and before anything else in it. Returns the latest `unknown_at`.

        That order keeps the moments rising in the order the calls became unknown, which is
        what lets a dismissal cover the calls that were shown and no later one. An overdue
        call gets `overdue_at`, as the view already says; a row dated in the future gets the
        present moment, because its own date would cover calls still to come."""
        rows = conn.execute(self._UNSTORED).fetchall()
        last = newest = self._last_unknown_at(conn)
        for call_id, derived, overdue, now in rows:
            moment = derived if overdue else now
            moment = moment if moment > last else last + 1
            newest = max(newest, moment)
            conn.execute("UPDATE calls SET unknown_at = ? WHERE id = ?", (moment, call_id))
        return newest

    # reading .................................................................

    def read(self) -> Summary:
        """The total and the open notices. Raises `SpendRecordMissingError` without a file."""
        with self._connection(create=False) as conn:
            if conn.execute(self._UNSTORED).fetchone() is not None:
                try:
                    with self._transaction(conn):
                        self._store_unknown_moments(conn)
                except sqlite3.OperationalError:  # locked or read-only: the views still work
                    if conn.in_transaction:
                        conn.execute("ROLLBACK")
            conn.execute("BEGIN")  # both views at one moment; nothing is written
            totals = conn.execute(
                "SELECT total, calls, unknown_calls, highest_cost FROM spend"
            ).fetchone()
            notices = [Notice(*row) for row in conn.execute(
                "SELECT id, total, at, calls FROM notices"
            )]
            dismissed = tuple(Notice(_step_id(step), total, at, None) for step, total, at in (
                conn.execute(
                    "SELECT step, total, at FROM warnings WHERE dismissed_at IS NOT NULL"
                )
            ))
            conn.execute("COMMIT")
        notices.sort(key=lambda n: (n.calls is not None, _step_nanos(n.id) or 0))
        return Summary(*totals, tuple(notices), dismissed)

    # dismissing ..............................................................

    def dismiss(self, notice_id: str) -> str:
        """`"dismissed"`, or `"already"` when it was cleared before. Raises
        `NoSuchNoticeError` for an id that was never a notice."""
        step = _step_nanos(notice_id)
        unknown = _UNKNOWN_ID.fullmatch(notice_id)
        if step is None and unknown is None:
            raise NoSuchNoticeError(notice_id)
        with self._connection(create=False) as conn, self._transaction(conn):
            now = self._clock()
            if step is not None:
                known = conn.execute("SELECT 1 FROM warnings WHERE step = ?", (step,)).fetchone()
                if known is None:
                    raise NoSuchNoticeError(notice_id)
                changed = conn.execute(
                    "UPDATE warnings SET dismissed_at = ? WHERE step = ? AND dismissed_at IS NULL",
                    (now, step),
                ).rowcount
            else:
                changed = self._dismiss_unknown(conn, notice_id, int(unknown[1]), now)
        return "dismissed" if changed else "already"

    def _dismiss_unknown(
        self, conn: sqlite3.Connection, notice_id: str, at: int, now: int
    ) -> int:
        """Mark the calls the notice `at` can have shown, as the views showed them, so before
        `_store_unknown_moments` gives any of them another moment.

        Normally those are all up to `at`. After a clock change `at` can lie ahead of a call
        that became unknown later, and which then was never shown:
          * `at` is stored: a call whose own moment is not stored yet may be such a one;
          * `at` is a date still to come: every other call may be.
        Those are left. At worst the notice returns once more."""
        if conn.execute("SELECT 1 FROM calls WHERE unknown_at = ?", (at,)).fetchone():
            shown = "c.unknown_at IS NOT NULL"
        elif conn.execute("SELECT 1 FROM unknown_calls WHERE unknown_at = ?", (at,)).fetchone():
            shown = "(u.unknown_at = :at OR :at <= (SELECT now FROM clock))"
        else:
            raise NoSuchNoticeError(notice_id)
        ids = conn.execute(
            "SELECT u.id FROM unknown_calls AS u JOIN calls AS c ON c.id = u.id "
            f"WHERE u.dismissed_at IS NULL AND u.unknown_at <= :at AND {shown}", {"at": at},
        ).fetchall()
        self._store_unknown_moments(conn)
        conn.executemany(
            "UPDATE calls SET dismissed_at = ? WHERE id = ?", [(now, row[0]) for row in ids]
        )
        return len(ids)


def _step_nanos(notice_id: str) -> int | None:
    """`"10"` or `"2.5"` as billionths of a dollar; None for anything else."""
    match = _STEP_ID.fullmatch(notice_id)
    if match is None:
        return None
    return int(match[1]) * NANOS_PER_USD + int((match[2] or "").ljust(9, "0"))


def _step_id(step: int) -> str:
    """The reverse of `_step_nanos`, as the view `notices` writes it."""
    whole, rest = divmod(step, NANOS_PER_USD)
    return f"{whole}.{rest:09d}".rstrip("0") if rest else str(whole)


# ── what the owner reads ─────────────────────────────────────────────────────


def usd(nanos: int) -> str:
    """In whole cents, rounded down, so a total below a step never looks as if it reached it."""
    cents = nanos // 10_000_000
    if cents == 0 and nanos > 0:
        return "less than US$0.01"
    return f"US${cents // 100:,}.{cents % 100:02d}"


def _calls(count: int) -> str:
    return f"{count} call" if count == 1 else f"{count} calls"


def total_text(summary: Summary) -> str:
    unknown = summary.unknown_calls
    plus = f", plus {_calls(unknown)} of unknown cost" if unknown else ""
    return f"Total so far: {usd(summary.total)}{plus}."


def notice_text(notice: Notice, summary: Summary) -> str:
    if notice.calls is None:
        return f"The shop's paid calls have passed US${notice.id}. {total_text(summary)}"
    have = "has" if notice.calls == 1 else "have"
    return (
        f"{notice.calls} of the shop's paid calls {have} an unknown cost. "
        f"Known total so far: {usd(summary.total)}."
    )


# ── the server's side ────────────────────────────────────────────────────────


class SpendCounter:
    """Records calls for one server process and says in its log what the owner must know.

    No method raises: the shop goes on when the record does not. An entry that could not be
    written waits here under its call's id, its outcome added when the call ends. `check`
    writes what waits, every minute. A visitor's call writes only itself: it must not stand
    still for the calls of others."""

    def __init__(self, record: SpendRecord, *, clock: Callable[[], int] = now_ms) -> None:
        self.record = record
        self._clock = clock
        self._lock = threading.Lock()  # guards the three fields below, never held during a write
        self._waiting: dict[str, Entry] = {}
        self._failing = False
        self._told = False  # the log's last word on it is "not being counted"
        # One check at a time: the one at shutdown can start while the minute's still runs, and
        # both would say the same step.
        self._checking = threading.Lock()
        # what the log has already said; used by `check` only
        self._announced_steps: set[str] | None = None  # None until the record was read once
        self._announced_unknown_at = 0

    @property
    def waiting(self) -> int:
        with self._lock:
            return len(self._waiting)

    @property
    def counting(self) -> bool:
        """False from the first write that fails until one works and nothing waits."""
        with self._lock:
            return not self._waiting and not self._failing

    def start(self, model: str) -> Entry:
        """Before the call. Returns what `finish` takes."""
        model = model.encode("utf-8", "replace").decode("utf-8")
        entry = Entry(uuid.uuid4().hex, model, self._clock())
        self._save(entry, max_wait=self._max_wait())
        return entry

    def finish(self, entry: Entry, outcome: Outcome) -> None:
        """After the call, however it ended."""
        ended = replace(entry, outcome=outcome, finished_at=self._clock())
        self._save(ended, max_wait=self._max_wait())

    def _max_wait(self) -> float | None:
        with self._lock:
            return LOCK_WAIT_FAILING_S if self._failing else None

    def _write_waiting(self) -> None:
        """Write what waits, in parts. Stops at the first failure: the rest waits on. With
        nothing waiting it finds out whether the record can be written."""
        with self._lock:
            waiting = list(self._waiting.values())
        for first in range(0, len(waiting) or 1, WAITING_PART):
            if first:
                time.sleep(WAITING_PAUSE_S)
            if not self._save(*waiting[first:first + WAITING_PART]):
                return

    def _save(self, *entries: Entry, max_wait: float | None = None) -> bool:
        try:
            self.record.write(entries, max_wait=max_wait)
        except Exception as exc:  # noqa: BLE001 - the shop never stops because of the record
            self._note_failure(exc, entries)
            return False
        with self._lock:
            for entry in entries:
                kept = self._waiting.get(entry.id)
                # Not if its call ended while it was written: the outcome still has to go.
                if kept is not None and (kept.outcome is None or entry.outcome is not None):
                    del self._waiting[entry.id]
            self._failing = False
            again = self._told and not self._waiting
            self._told = self._told and not again
        if again:
            _log.warning("The shop's paid calls are being counted again; none is missing.")
        return True

    def _note_failure(self, exc: Exception, entries: tuple[Entry, ...]) -> None:
        """Said when it begins and each time one more call has to wait, not only every minute:
        the process may end before the next check."""
        with self._lock:
            before = len(self._waiting)
            for entry in entries:
                kept = self._waiting.get(entry.id)
                if kept is None or kept.outcome is None:  # an outcome is never taken back
                    self._waiting[entry.id] = entry
            count = len(self._waiting)
            news = not self._told or count > before
            self._failing = self._told = True
        if news:
            _log.warning(
                "The shop's paid calls are not being counted: the spending record %s cannot be "
                "written (%s). %s waiting to be written.",
                self.record.path, exc, _calls(count),
            )

    def check(self, *, start: bool = False, final: bool = False) -> None:
        """Every minute, at start and at shutdown: write what waits, and say each new notice
        once. This is also what finds a call that became unknown because time passed."""
        try:
            with self._checking:
                if start and self.record.is_test:
                    _log.warning(TEST_RECORD_TEXT)
                self._write_waiting()
                try:
                    summary = self.record.read()
                except SpendRecordError as exc:
                    self._note_failure(exc, ())
                else:
                    self._announce(summary, start=start)
                if final and self.waiting:
                    _log.warning(
                        "The server is stopping: %s was never written to the spending record, "
                        "and is missing from the total.", _calls(self.waiting),
                    )
        except Exception:  # noqa: BLE001 - as above
            _log.exception("the check of the spending record failed")

    def _announce(self, summary: Summary, *, start: bool) -> None:
        """A step is said once, also when it was dismissed before this check. Those already
        dismissed at the first look are from before this server."""
        if self._announced_steps is None:
            self._announced_steps = {step.id for step in summary.dismissed_steps}
        notices = sorted(
            summary.dismissed_steps + summary.notices,
            key=lambda n: (n.calls is not None, _step_nanos(n.id) or 0),
        )
        new = [
            notice for notice in notices
            if (notice.id not in self._announced_steps if notice.calls is None
                # The moment only rises when another call joins; when one is solved it can fall.
                else notice.at > self._announced_unknown_at)
        ]
        for notice in new:
            if notice.calls is None:
                self._announced_steps.add(notice.id)
            else:
                self._announced_unknown_at = notice.at
        if start:
            opened = ", ".join(
                f"US${n.id}" if n.calls is None else f"{_calls(n.calls)} of unknown cost"
                for n in new
            )
            _log.log(
                logging.WARNING if new else logging.INFO,
                "The shop's paid calls. %s%s", total_text(summary),
                f" Still open notices: {opened}." if new else "",
            )
            return
        for notice in new:
            _log.warning("%s", notice_text(notice, summary))


# ── scripts/shop_spend.sh ────────────────────────────────────────────────────

_COMMAND = "falkor-chat/scripts/shop_spend.sh"


def _show(record: SpendRecord) -> None:
    summary = record.read()
    print(f"The shop's paid calls: {summary.calls}. {total_text(summary)}")
    if not summary.notices:
        print("No open notices.")
    for notice in summary.notices:
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(notice.at / 1000))
        if notice.calls is None:
            print(f"\nPassed US${notice.id} on {when}, at a total of {usd(notice.total)}.")
        else:
            print(f"\n{_calls(notice.calls)} of unknown cost, the latest on {when}.")
        print(f"  to dismiss: {_COMMAND} --dismiss {notice.id}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="shop_spend.sh",
        description="What the shop's paid model calls cost so far, and the open notices. "
        "The record is FALKORCHAT_SPEND_DB, by default " + DEFAULT_DB + ".",
    )
    parser.add_argument(
        "--dismiss", metavar="ID", help="clear one notice everywhere: 10, or unknown:<at>"
    )
    args = parser.parse_args(argv)
    record = SpendRecord(db_path_from_env(), timeout=10)
    try:
        if args.dismiss is None:
            try:
                _show(record)
            except SpendRecordMissingError as exc:
                print(f"Nothing has been counted yet: {exc}.")
        elif record.dismiss(args.dismiss) == "dismissed":
            print(f"Dismissed {args.dismiss}.")
        else:
            print(f"{args.dismiss} was already dismissed.")
    except NoSuchNoticeError:
        print(
            f"ERROR: {args.dismiss!r} was never a notice. Run {_COMMAND} to see the open ones.",
            file=sys.stderr,
        )
        return 1
    except SpendRecordError as exc:
        print(f"ERROR: the spending record cannot be used: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
