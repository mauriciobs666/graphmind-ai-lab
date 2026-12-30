"""The simple key mode: one key in a private file of the owner's account, no root-owned
installation (docs/plans/simple-hosted-key.md §3.1, §3.3).

ccg's broker repeats the key, price and record rules here without importing this module;
`tests/simple_key_cases.json` holds the two equal.
"""

import contextlib
import http.client
import json
import math
import os
import pwd
import re
import socket
import sqlite3
import ssl
import stat
import tempfile
import threading
import time
import urllib.parse
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from llmgateway.config import GatewayConfig
from llmgateway.engine import AttemptsFailed, Gateway
from llmgateway.failures import Condition, error_object
from llmgateway.keyholder import UNRELEASED_STATUSES, scrub
from llmgateway.providers.anthropic import PATH
from llmgateway.records import UNRECORDABLE_MODEL, Attempt
from llmgateway.transport import (
    DEFAULT_MAX_RESPONSE_BYTES,
    TransportFailure,
    WireRequest,
    WireResponse,
)
from llmgateway.types import IDENT, CallFailed, FailureClass, Request, Usage

MODEL = "claude-haiku-5-5"
ENDPOINT = "https://api.anthropic.com:443"
# Prices read on this day (https://platform.claude.com/docs/en/about-claude/pricing), in billionths
# of a dollar per token. A longer prompt pays the higher prices for all its tokens.
PRICE_VERSION = "2026-12-24"
LONG_PROMPT_OVER = 100_000
INPUT_OUTPUT_PRICE = (100, 500)
LONG_INPUT_OUTPUT_PRICE = (500, 2500)

# A key that `simple-key setup` generated. Whatever else is saved counts as a real key.
TEST_KEY_PREFIX = "simple-mode-test-key-"

_SAVE = "The owner saves a key with `llm-gateway/bin/simple-key key`."
_KEY = re.compile(rb"[!-~]{1,4096}")
_LONGEST_KEY_FILE = 2 * 4096  # with the whitespace around the key
_SHA256 = re.compile(r"[0-9a-f]{64}")


class AgentSessionRefused(Exception):
    pass


class KeyMissing(Exception):
    pass


class KeyUnsafe(Exception):
    pass


class NotRecorded(Exception):
    pass


def _home() -> Path:
    """By the password database: `HOME` could be set by the caller."""
    return Path(pwd.getpwuid(os.getuid()).pw_dir)


def simple_dir() -> Path:
    """The private folder."""
    return _home() / ".config" / "llmgateway" / "simple"


def refuse_in_agent_session(environ: Mapping[str, str]) -> None:
    """Layer 2 of the guard: Claude Code sets this variable for every command an agent runs."""
    if "CLAUDE_CODE_CHILD_SESSION" in environ:
        raise AgentSessionRefused(
            "this is an agent's session. The owner does this from their own terminal."
        )


# --- private files ---


def _in_git_tree(folder: str | os.PathLike[str]) -> bool:
    """Where the folder really is: `~/.config` may be a link into a repository of settings."""
    real = Path(os.path.realpath(folder))
    return any(os.path.lexists(parent / ".git") for parent in (real, *real.parents))


class _Secret(str):
    """A text that a tool which prints local variables does not show, nor a part of it, as some
    first cut a long one. `str(x)` and `encode()` give the text itself."""

    def __repr__(self) -> str:
        return "<secret>"

    def __getitem__(self, index) -> str:
        return _Secret(super().__getitem__(index))


def _read_private(path: Path, limit: int) -> bytes:
    """The content of an own, private, regular file; at most one byte over `limit`."""
    try:
        handle = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    except (FileNotFoundError, NotADirectoryError):
        raise KeyMissing(f"{path} does not exist. {_SAVE}") from None
    except OSError as exc:
        raise KeyUnsafe(f"{path} is a link or cannot be opened ({exc.strerror})") from None
    try:
        found = os.fstat(handle)
        if not stat.S_ISREG(found.st_mode):
            raise KeyUnsafe(f"{path} is not a regular file")
        if found.st_uid != os.getuid():
            raise KeyUnsafe(f"{path} belongs to another account")
        if found.st_mode & 0o077:
            raise KeyUnsafe(f"{path} is open to other accounts: `chmod 600` closes it")
        with os.fdopen(handle, "rb", closefd=False) as file:
            return file.read(limit + 1)
    finally:
        os.close(handle)


def _write_private(path: Path, content: bytes) -> None:
    """A new file beside the old one, renamed over it."""
    os.makedirs(path.parent, mode=0o700, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")  # 0600
    try:
        with os.fdopen(handle, "wb") as file:
            file.write(content)
            file.flush()
            os.fsync(handle)
        os.replace(temporary, path)
    except BaseException:
        os.unlink(temporary)
        raise


def _one_key(raw: bytes) -> _Secret | None:
    """The key a file holds, empty when it holds nothing, None when it is not one key."""
    text = raw.strip()
    if text and (len(raw) > _LONGEST_KEY_FILE or not _KEY.fullmatch(text)):
        return None
    return _Secret(text.decode("ascii"))


def read_key(
    path: str | os.PathLike[str] | None = None,
    *,
    environ: Mapping[str, str] | None = None,
    agent_may_run: bool = False,
) -> str:
    """The saved key. Read for every call, so a replaced or removed one counts at once. No error,
    nor what it was raised from, nor a local variable on its way, holds any of the file's text.
    An agent's session is refused unless `agent_may_run`, which only model-bench's hosted run
    passes (FR-14)."""
    if not agent_may_run:
        refuse_in_agent_session(os.environ if environ is None else environ)
    path = simple_dir() / "simple-mode.key" if path is None else Path(path)
    key = _one_key(_read_private(path, _LONGEST_KEY_FILE))
    if _in_git_tree(path.parent):
        raise KeyUnsafe(f"{path} is inside a git work tree")
    if key == "":
        raise KeyMissing(f"{path} is empty. {_SAVE}")
    if key is None:
        raise KeyUnsafe(
            f"{path} does not hold one key: 1 to 4096 printable ASCII characters without a space"
        )
    return key


# --- confirmed content (FR-9) ---


def _confirmed() -> dict[str, dict[str, str]]:
    """Component -> content id -> hash. Anything unreadable confirms nothing: the owner is asked
    again."""
    try:
        found = json.loads(_read_private(simple_dir() / "confirmed.json", 1 << 20))
    except (KeyMissing, KeyUnsafe, ValueError):
        return {}
    if not isinstance(found, dict) or not all(isinstance(v, dict) for v in found.values()):
        return {}
    return found


def is_confirmed(component: str, content_id: str, sha256: str) -> bool:
    return isinstance(sha256, str) and _confirmed().get(component, {}).get(content_id) == sha256


def confirm_content(
    component: str, content_id: str, sha256: str, *, environ: Mapping[str, str] | None = None
) -> None:
    """Record the owner's word that this content may be sent. A changed hash replaces the old."""
    refuse_in_agent_session(os.environ if environ is None else environ)
    if not IDENT.fullmatch(component) or not IDENT.fullmatch(content_id):
        raise ValueError("component and content id must be plain identifiers")
    if not isinstance(sha256, str) or not _SHA256.fullmatch(sha256):
        raise ValueError("sha256 must be 64 lower-case hexadecimal digits")
    found = _confirmed()
    found.setdefault(component, {})[content_id] = sha256
    _write_private(simple_dir() / "confirmed.json", json.dumps(found, indent=1).encode())


# --- prices ---


def cost_nanousd(input_tokens: int | None, output_tokens: int | None) -> int | None:
    """The estimated cost in billionths of a dollar; None when a count is unknown. `input_tokens`
    is the whole prompt, cached tokens included, as Anthropic counts its length. Cached tokens are
    priced as ordinary input: this mode never asks for caching."""
    if input_tokens is None or output_tokens is None:
        return None
    long = input_tokens > LONG_PROMPT_OVER
    per_input, per_output = LONG_INPUT_OUTPUT_PRICE if long else INPUT_OUTPUT_PRICE
    return input_tokens * per_input + output_tokens * per_output


# --- spending limits (FR-13; docs/plans/simple-hosted-key2.md §3.1) ---

_AMOUNTS = ("run_nanousd", "month_nanousd")
_LONGEST_LIMITS_FILE = 4096
_DOLLARS = re.compile(r"[0-9]{1,12}(\.[0-9]{0,9})?|\.[0-9]{1,9}")
_BILLION = 10**9
# The only component whose runs have a limit of their own.
_RUN_LIMITED = "model-bench"
SET_BOTH = "`llm-gateway/bin/simple-key limit --run <US$> --month <US$>`"
_NOT_SET = (
    f"hosted use is off: the spending limits are not set. The owner sets both with {SET_BOTH}."
)
_UNREADABLE = (
    "hosted use is off: {path} cannot be read as the spending limits. The owner sets both with "
    f"{SET_BOTH}."
)
_REACHED = {
    "month-limit": (
        "this month's spending limit of US${limit} is reached (US${counted} counted, an "
        "estimate): the call was not sent. The owner raises it with "
        "`llm-gateway/bin/simple-key limit --month <US$>`, or waits for next month."
    ),
    "run-limit": (
        "the run's spending limit of US${limit} is reached (US${counted} counted, an estimate): "
        "the call was not sent. The owner allows more with `--limit-usd <US$>`, or with "
        "`llm-gateway/bin/simple-key limit --run <US$>`."
    ),
}


class LimitRefused(Exception):
    """A spending limit stops the call. `reason` is the `HostedStopped` one."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


@dataclass(frozen=True, slots=True)
class Limits:
    """In billionths of a dollar. There is no default: the amounts are only in the owner's file."""

    run_nanousd: int
    month_nanousd: int


def limits_path() -> Path:
    return simple_dir() / "limits.json"


def _once(pairs: list[tuple[str, object]]) -> dict[str, object]:
    found = dict(pairs)
    if len(found) != len(pairs):
        raise ValueError("a member is there twice")
    return found


def read_stored_limits(path: str | os.PathLike[str] | None = None) -> dict[str, int]:
    """The amounts the file holds, by member name: none, one or both."""
    path = limits_path() if path is None else Path(path)
    try:
        raw = _read_private(path, _LONGEST_LIMITS_FILE)
        if len(raw) > _LONGEST_LIMITS_FILE or _in_git_tree(path.parent):
            raise ValueError("too long, or inside a git work tree")
        found = json.loads(raw.decode("utf-8"), object_pairs_hook=_once)
        if not isinstance(found, dict) or not set(found) <= set(_AMOUNTS):
            raise ValueError("not the two amounts")
        if not all(type(value) is int and value >= 0 for value in found.values()):
            raise ValueError("not an amount")
    except KeyMissing:
        return {}
    except (KeyUnsafe, OSError, ValueError, RecursionError):
        raise LimitRefused("limits-unreadable", _UNREADABLE.replace("{path}", str(path))) from None
    return found


def read_limits(path: str | os.PathLike[str] | None = None) -> Limits:
    """Read for every call, so a changed amount counts at once."""
    found = read_stored_limits(path)
    if len(found) != len(_AMOUNTS):
        raise LimitRefused("limits-not-set", _NOT_SET)
    return Limits(**found)


def parse_usd(text: str) -> int:
    """An amount typed in dollars, 0 or more, as billionths. `ValueError` for anything else."""
    if not _DOLLARS.fullmatch(text):
        raise ValueError("not an amount in US dollars")
    whole, _, fraction = text.partition(".")
    return int(whole or "0") * _BILLION + int(fraction.ljust(9, "0"))


def format_usd(nanousd: int) -> str:
    whole, fraction = divmod(nanousd, _BILLION)
    return f"{whole}.{fraction:09d}".rstrip("0").rstrip(".")


# --- the spending record (FR-7, FR-15) ---

RECORD_VERSION = 2
READABLE_VERSIONS = (1, RECORD_VERSION)
BOUND_MARGIN_TOKENS = 1024  # covers the text the provider adds for tools
UNBOUNDED_NANOUSD = 11_000_000  # what a row without a cost and without a bound counts
# A call without a cost that the provider refused, which is never billed.
REFUSED = f"""cost_nanousd IS NULL AND http_status >= 400
    AND http_status NOT IN ({", ".join(map(str, sorted(UNRELEASED_STATUSES)))})"""
_COUNTED = f"""SELECT COALESCE(SUM(CASE
    WHEN cost_nanousd IS NOT NULL THEN cost_nanousd
    WHEN {REFUSED} THEN 0
    ELSE COALESCE(bound_nanousd, {UNBOUNDED_NANOUSD}) END), 0) FROM simple_key_calls"""
BUSY_WAIT_S = 5.0
THINKING_OFF = {"type": "disabled"}
_TABLE = """CREATE TABLE IF NOT EXISTS simple_key_calls (
    id            TEXT    NOT NULL PRIMARY KEY,
    ts            REAL    NOT NULL,
    component     TEXT    NOT NULL,
    run_id        TEXT,
    model         TEXT    NOT NULL,
    settings      TEXT    NOT NULL,
    input_tokens  INTEGER,
    output_tokens INTEGER,
    cost_nanousd  INTEGER,
    price_version TEXT    NOT NULL,
    http_status   INTEGER,
    stop_reason   TEXT,
    bound_nanousd INTEGER
)"""
_SAME_MODEL = re.compile(re.escape(MODEL) + r"(-\d{8})?")  # the dated form names a snapshot of it
_STOP_REASON = re.compile(r"[a-z_]{1,64}")
_MOST_TOKENS = 10**9  # far above any request; a larger count is malformed


def spend_path() -> Path:
    return _home() / ".local" / "state" / "llmgateway" / "simple-key.sqlite3"


def bound_nanousd(body_bytes: int, max_tokens: int) -> int:
    """What a call can cost at most: a token is at least one byte of the body."""
    return cost_nanousd(body_bytes + BOUND_MARGIN_TOKENS, max_tokens)


def _month(now: float) -> tuple[float, float]:
    """The first second of the calendar month of `now` in local time, and of the next one."""
    year, month = time.localtime(now)[:2]
    return tuple(time.mktime((year, m, 1, 0, 0, 0, 0, 0, -1)) for m in (month, month + 1))


def _check_limit(
    db: sqlite3.Connection, reason: str, limit: int, where: str, values: Sequence[object]
) -> None:
    (counted,) = db.execute(f"{_COUNTED} WHERE {where}", values).fetchone()
    if counted >= limit:
        message = _REACHED[reason].replace("{limit}", format_usd(limit))
        raise LimitRefused(reason, message.replace("{counted}", format_usd(counted)))


@dataclass(frozen=True, slots=True)
class ReplyFigures:
    """What one reply adds to its row. The counts are all known or all None; the cost is also None
    when another model answered, whose prices this mode does not know. A text that is not a plain
    name is replaced, so nothing else can get into the record."""

    input_tokens: int | None
    output_tokens: int | None
    cost_nanousd: int | None
    model: str
    same_model: bool
    stop_reason: str | None


def _count(value: object) -> int:
    if type(value) is not int or not 0 <= value <= _MOST_TOKENS:
        raise ValueError("not a token count")
    return value


def _tokens(usage: object) -> tuple[int, int] | tuple[None, None]:
    """The whole prompt, cached tokens included, and the output; unknown when any part is missing
    or malformed."""
    if not isinstance(usage, Mapping):
        return None, None
    cached = [usage.get(k) for k in ("cache_read_input_tokens", "cache_creation_input_tokens")]
    try:
        prompt = [
            _count(v) for v in (usage.get("input_tokens"), *(c for c in cached if c is not None))
        ]
        return sum(prompt), _count(usage.get("output_tokens"))
    except ValueError:
        return None, None


def read_figures(reply: Mapping[str, Any]) -> ReplyFigures:
    tokens = _tokens(reply.get("usage"))
    model, stop = reply.get("model"), reply.get("stop_reason")
    plain = isinstance(model, str) and IDENT.fullmatch(model) is not None
    same = plain and _SAME_MODEL.fullmatch(model) is not None
    if stop is not None and not (isinstance(stop, str) and _STOP_REASON.fullmatch(stop)):
        stop = "invalid"
    return ReplyFigures(
        *tokens,
        cost_nanousd=cost_nanousd(*tokens) if same else None,
        model=model if plain else UNRECORDABLE_MODEL,
        same_model=same,
        stop_reason=stop,
    )


def _settings_text(settings: Mapping[str, Any]) -> str:
    limit = settings.get("max_tokens")
    known = set(settings) == {"max_tokens", "thinking"} and settings["thinking"] == THINKING_OFF
    if not known or type(limit) is not int or limit < 1:
        raise NotRecorded("only `max_tokens` and disabled `thinking` can be recorded as settings")
    return json.dumps({"max_tokens": limit, "thinking": THINKING_OFF}, separators=(",", ":"))


class SpendLog:
    """The spending record: one row per hosted call, written before it is sent and completed from
    its reply. Every method opens its own connection and waits up to `busy_wait_s` for a lock.
    `NotRecorded` says that nothing was written."""

    def __init__(
        self,
        path: str | os.PathLike[str] | None = None,
        *,
        busy_wait_s: float = BUSY_WAIT_S,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._path = spend_path() if path is None else Path(path)
        self._busy_wait_s = busy_wait_s
        self._clock = clock

    def _check_place(self) -> None:
        """Before anything is created: a link or a git tree would take the record elsewhere."""
        for own in (self._path.parent, self._path):
            if own.is_symlink():
                raise NotRecorded(f"{own} is a link")
        if _in_git_tree(self._path.parent):
            raise NotRecorded(f"{self._path} is inside a git work tree")

    def _create(self) -> None:
        """The file, private from the start; SQLite gives its journal the same mode."""
        os.makedirs(self._path.parent, mode=0o700, exist_ok=True)
        flags = os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
        handle = os.open(self._path, flags, 0o600)
        try:
            if not stat.S_ISREG(os.fstat(handle).st_mode):
                raise NotRecorded(f"{self._path} is not a regular file")
        finally:
            os.close(handle)

    @contextlib.contextmanager
    def _writing(self, *, create: bool) -> Iterator[sqlite3.Connection]:
        """One transaction under one write lock."""
        try:
            self._check_place()
            if create:
                self._create()
            uri = f"file:{urllib.parse.quote(str(self._path))}?mode=rw"
            connection = sqlite3.connect(
                uri, uri=True, timeout=self._busy_wait_s, isolation_level=None
            )
            with contextlib.closing(connection) as db:
                db.execute("BEGIN IMMEDIATE")
                (version,) = db.execute("PRAGMA user_version").fetchone()
                if version == 0 and create:
                    db.execute(_TABLE)
                    db.execute(f"PRAGMA user_version={RECORD_VERSION}")
                elif version == 1 and create:
                    db.execute("ALTER TABLE simple_key_calls ADD COLUMN bound_nanousd INTEGER")
                    db.execute(f"PRAGMA user_version={RECORD_VERSION}")
                elif version != RECORD_VERSION:
                    raise NotRecorded(f"{self._path} has the unknown version {version}")
                yield db
                db.execute("COMMIT")
        except (OSError, sqlite3.Error) as exc:
            raise NotRecorded(f"{self._path}: {type(exc).__name__}: {exc}") from None

    def begin(
        self,
        component: str,
        *,
        run_id: str | None,
        settings: Mapping[str, Any],
        body_bytes: int,
        run_limit_nanousd: int | None = None,
    ) -> str:
        """The row of a call about to be sent, its usage unknown. Returns its id.

        `LimitRefused`, with no row, when the limits are not usable or one is reached. The sum and
        the row are one transaction, so a call in flight counts for every other one.
        `run_limit_nanousd` stands for the stored limit of the run, never for a missing file."""
        text = _settings_text(settings)
        for name in (component, run_id):
            if name is not None and not IDENT.fullmatch(name):
                raise NotRecorded("component and run id must be plain identifiers")
        limits = read_limits()
        run_limit = None
        if component == _RUN_LIMITED and run_id is not None:
            run_limit = limits.run_nanousd if run_limit_nanousd is None else run_limit_nanousd
        bound = bound_nanousd(body_bytes, settings["max_tokens"])
        call_id = uuid.uuid4().hex
        with self._writing(create=True) as db:
            now = self._clock()
            month = "ts >= ? AND ts < ?"
            _check_limit(db, "month-limit", limits.month_nanousd, month, _month(now))
            if run_limit is not None:
                _check_limit(db, "run-limit", run_limit, "run_id = ?", (run_id,))
            db.execute(
                "INSERT INTO simple_key_calls (id, ts, component, run_id, model, settings,"
                " price_version, bound_nanousd) VALUES (?,?,?,?,?,?,?,?)",
                (call_id, now, component, run_id, MODEL, text, PRICE_VERSION, bound),
            )
        return call_id

    def finish(self, call_id: str, http_status: int, figures: ReplyFigures | None = None) -> None:
        """Complete a row. Without `figures` its usage and cost stay unknown."""
        columns: dict[str, Any] = {"http_status": http_status}
        if figures is not None:
            for name in ("input_tokens", "output_tokens", "cost_nanousd", "model", "stop_reason"):
                columns[name] = getattr(figures, name)
        assignments = ", ".join(f"{name} = ?" for name in columns)
        with self._writing(create=False) as db:
            changed = db.execute(
                f"UPDATE simple_key_calls SET {assignments} WHERE id = ?",
                (*columns.values(), call_id),
            )
            if changed.rowcount != 1:
                raise NotRecorded("the call's row is gone")


# --- the exchange with Anthropic ---

ANTHROPIC_VERSION = "2023-06-01"
_ERROR_CHARS = 300
_QUOTE_RUN = 16
_ERROR_TYPE = re.compile(r"[a-z_]{1,64}")


def _stop(reason: str, message: str) -> CallFailed:
    """A failure that names its own `HostedStopped` reason. Never retried."""
    return CallFailed(FailureClass.CONFIG, message, reason)


def _tls() -> ssl.SSLContext:
    """Verifies the certificate and the host name. Not `ssl.create_default_context`, which would
    write the session secrets to a file that the environment names (`SSLKEYLOGFILE`)."""
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.load_default_certs()
    return context


def _json_object(data: bytes) -> dict[str, Any] | None:
    try:
        found = json.loads(data)
    except (ValueError, RecursionError):
        return None
    return found if isinstance(found, dict) else None


def _post(
    endpoint: str,
    tls: ssl.SSLContext,
    body: bytes,
    headers: Mapping[str, str],
    timeout_s: float,
    max_bytes: int,
) -> tuple[int, str | None, bytes]:
    """One POST, with no proxy and no redirect. Returns status, content type and at most
    `max_bytes + 1` bytes of the body.

    `timeout_s` runs from the first connection attempt to the last byte. The name lookup before it
    is the system's own, and an address that does not answer can use up the time once for each
    address the name has."""
    parts = urllib.parse.urlsplit(endpoint)
    deadline = time.monotonic() + timeout_s
    connection = http.client.HTTPSConnection(
        parts.hostname, parts.port, timeout=timeout_s, context=tls
    )
    connection.set_debuglevel(0)  # the class-wide switch would print the headers and the body
    late = threading.Event()

    def cut_off(sock: socket.socket) -> None:
        late.set()
        with contextlib.suppress(OSError):
            # Not `sock.shutdown`: on a TLS socket it first drops the encryption.
            socket.socket.shutdown(sock, socket.SHUT_RDWR)

    # A socket's own timeout covers one read, so a slow trickle would never end.
    timer = problem = interrupted = None
    try:
        connection.connect()
        timer = threading.Timer(deadline - time.monotonic(), cut_off, (connection.sock,))
        timer.daemon = True
        timer.start()
        connection.request("POST", PATH, body, dict(headers))
        response = connection.getresponse()
        data = response.read(max_bytes + 1)
        if response.length and len(data) <= max_bytes:
            problem = "the reply was cut short"
    except TimeoutError:
        late.set()
    except (OSError, http.client.HTTPException) as exc:
        problem = type(exc).__name__  # its text may quote the reply
    except BaseException as exc:
        interrupted = exc
    finally:
        if timer is not None:
            timer.cancel()
        connection.close()
    # Raised here, so that what was caught is not attached to it.
    if interrupted is not None:
        # Without the library's frames: one of them holds the headers while it sends.
        raise interrupted.with_traceback(None)
    if late.is_set():
        raise TransportFailure(Condition.SOCKET_TIMEOUT, f"no full reply within {timeout_s:g} s")
    if problem is not None:
        raise TransportFailure(Condition.CONNECTION_REFUSED_OR_RESET, problem)
    return response.status, response.getheader("Content-Type"), data


_FORMAT_NAMES = frozenset({"role", "type", "id", "tool_use_id", "name"})
# Below these fields only the caller chooses the names; a JSON schema has its own `type`.
_FREE_FIELDS = {"input": frozenset(), "input_schema": frozenset({"type"})}


def _texts(node: Any, skipped: frozenset[str] = _FORMAT_NAMES) -> Iterator[str]:
    """The request's own texts, without the values that belong to the format."""
    if isinstance(node, str):
        yield node
    elif isinstance(node, list):
        for item in node:
            yield from _texts(item, skipped)
    elif isinstance(node, dict):
        for name, value in node.items():
            if name not in skipped or isinstance(value, dict):
                free = _FREE_FIELDS.get(name) if skipped is _FORMAT_NAMES else None
                yield from _texts(value, skipped if free is None else free)


def _quotes(said: str, texts: Iterable[str]) -> bool:
    """`said` holds `_QUOTE_RUN` characters in a row of a text, or the whole of a shorter one. A
    single word counts only in quotation marks: errors have words of their own."""
    long = []
    for text in map(str.strip, texts):
        if len(text) >= _QUOTE_RUN:
            long.append(text)
        elif len(text) >= 4 and " " in text:
            if text in said:
                return True
        elif text and re.search(f"['\"`]{re.escape(text)}['\"`]", said):
            return True
    together = "\0".join(long)  # one search for each run, however many texts there are
    runs = (said[i : i + _QUOTE_RUN] for i in range(len(said) - _QUOTE_RUN + 1))
    return any(run in together for run in runs)


def _error_text(status: int, data: bytes, sent: Mapping[str, Any], key: str) -> str:
    """The provider's own words, for a message: without the key, without text of the request, on
    one line and cut to size."""
    error = error_object(data)
    kind, said = error.get("type"), error.get("message")
    text = f"HTTP {status}"
    if isinstance(kind, str) and _ERROR_TYPE.fullmatch(kind):
        text += f", {kind}"
    if isinstance(said, str) and said:
        said = scrub(said.encode("utf-8", "replace"), key).decode("utf-8", "replace")
        # Only what can be shown, and the rest of a quote that begins there: the search costs time.
        said = said[: _ERROR_CHARS + _QUOTE_RUN]
        if _quotes(said, _texts([sent.get(k) for k in ("system", "messages", "tools")])):
            said = "(its message quotes the request and is not shown)"
        text += ": " + "".join(c if c.isprintable() else " " for c in said)
    return text[:_ERROR_CHARS]


class SimpleKeyTransport:
    """Sends one model's Messages calls to one address with the saved key, and records each.

    The order of an exchange: address, model and body; the key, and that it is not the test key;
    the limits and the row; then the connection. Whatever stops it before the row leaves no
    trace, and from the row on there is exactly one row, unknown until the reply completes it. A
    reply is returned even when its row cannot be completed.

    `endpoint`, `tls`, `environ` and the paths are for tests and a test launcher only. The first
    three need `key_path`: the saved key goes to no other address, and to nobody from an agent's
    session, unless its file is named. `agent_may_run` sends the key's calls from an agent's
    session too; only model-bench's hosted run passes it (`docs/plans/simple-hosted-key2.md`
    §3.5)."""

    reaches_hosted = True

    def __init__(
        self,
        *,
        key_path: str | os.PathLike[str] | None = None,
        record_path: str | os.PathLike[str] | None = None,
        endpoint: str = ENDPOINT,
        tls: ssl.SSLContext | None = None,
        environ: Mapping[str, str] | None = None,
        max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
        run_limit_nanousd: int | None = None,
        agent_may_run: bool = False,
    ) -> None:
        if run_limit_nanousd is not None:
            if type(run_limit_nanousd) is not int or run_limit_nanousd < 0:
                raise ValueError("run_limit_nanousd must be a whole number, 0 or more")
        if key_path is None and (endpoint, tls, environ) != (ENDPOINT, None, None):
            raise ValueError("endpoint, tls and environ are for tests: give key_path with them")
        self._key_path = key_path
        self._record = SpendLog(record_path)
        self._endpoint = endpoint
        self._given_tls = tls
        self._environ = environ
        self._agent_may_run = agent_may_run
        self._max_bytes = max_response_bytes
        self._run_limit = run_limit_nanousd
        # Of the last exchange:
        self.settings: dict[str, Any] = {}
        self.figures: ReplyFigures | None = None
        self.last_error: str | None = None

    def _checked_body(self, request: WireRequest) -> dict[str, Any]:
        address = (request.hosted, request.method, request.base_url, request.path)
        if address != (True, "POST", self._endpoint, PATH):
            raise _stop("rejected", f"this mode sends only to {self._endpoint}{PATH}")
        if not self._endpoint.startswith("https://"):
            raise _stop("rejected", "this mode sends only over https")
        body = _json_object(request.body)
        if body is None or body.get("model") != MODEL:
            raise _stop("rejected", f"this mode sends only calls to the model {MODEL}")
        return body

    def _usable_key(self) -> str:
        try:
            key = read_key(self._key_path, environ=self._environ, agent_may_run=self._agent_may_run)
        except KeyMissing as exc:
            raise _stop("key-missing", str(exc)) from None
        except (KeyUnsafe, AgentSessionRefused) as exc:
            raise _stop("key-unsafe", str(exc)) from None
        host = urllib.parse.urlsplit(self._endpoint).hostname
        real = host == urllib.parse.urlsplit(ENDPOINT).hostname
        if real and key.startswith(TEST_KEY_PREFIX):
            raise _stop("test-key", f"only the test key is saved. {_SAVE}")
        return key

    def exchange(self, request: WireRequest) -> WireResponse:
        self.settings, self.figures, self.last_error = {}, None, None
        body = self._checked_body(request)
        key = self._usable_key()
        tls = self._given_tls or _tls()
        headers = {
            "Content-Type": "application/json",
            "anthropic-version": ANTHROPIC_VERSION,
            "x-api-key": key,
        }
        self.settings = {k: body[k] for k in ("max_tokens", "thinking") if k in body}
        try:
            call_id = self._record.begin(
                request.component,
                run_id=request.run_id,
                settings=self.settings,
                body_bytes=len(request.body),
                run_limit_nanousd=self._run_limit,
            )
        except LimitRefused as exc:
            raise _stop(exc.reason, str(exc)) from None
        except NotRecorded as exc:
            raise _stop(
                "not-recorded", f"the call could not be recorded and was not sent: {exc}"
            ) from None

        status, content_type, data = _post(
            self._endpoint, tls, request.body, headers, request.timeout_s, self._max_bytes
        )
        too_large = len(data) > self._max_bytes
        data = scrub(data, key)
        reply = None if too_large else _json_object(data)
        success = 200 <= status < 300
        if success and reply is not None:
            self.figures = read_figures(reply)
        with contextlib.suppress(NotRecorded):  # the reply is paid for
            self._record.finish(call_id, status, self.figures)
        if too_large:
            raise _stop("rejected", f"the provider's reply (HTTP {status}) is too large")
        if success and reply is None:
            raise _stop("rejected", f"the provider's reply (HTTP {status}) could not be read")
        if status >= 400:
            data = data if reply is not None else b""  # its status alone says what it is
            self.last_error = _error_text(status, data, body, key)
        return WireResponse(status, data, content_type)


# --- what a component calls ---

RETRY_WAITS_S = (2, 8, 30)
_RETRIED = ("rate_limit", "outage", "timeout", "connection")
_PROVIDER = "anthropic"
_CALL_SITE = _SCOPE = "simple-key"

REASONS = frozenset(
    {
        "key-missing",
        "test-key",
        "key-unsafe",
        "key-rejected",
        "no-credit",
        "temporary",
        "rejected",
        "not-recorded",
        "run-limit",
        "month-limit",
        "limits-not-set",
        "limits-unreadable",
    }
)
# For a failure that does not name its own reason. Without a default: a new class must be placed.
_REASON_OF = {
    **dict.fromkeys(
        (
            FailureClass.RATE_LIMIT,
            FailureClass.OUTAGE,
            FailureClass.TIMEOUT,
            FailureClass.CONNECTION,
        ),
        "temporary",
    ),
    FailureClass.OUT_OF_CREDIT: "no-credit",
    FailureClass.AUTH: "key-rejected",
    FailureClass.PERMISSION: "key-rejected",
    # Nothing is loaded, reserved or configured in this mode: these say that the call as made, or
    # its reply, cannot be used.
    FailureClass.MODEL_NOT_LOADED: "rejected",
    FailureClass.REJECTED: "rejected",
    FailureClass.POLICY_REFUSED: "rejected",
    FailureClass.RUN_BOUND: "rejected",
    FailureClass.CONFIG: "rejected",
}
_SAYS = {
    "key-rejected": "the provider rejected the saved key",
    "no-credit": "no credit is left at the provider, or its spending limit is reached",
    "temporary": "the provider did not answer the call",
    "rejected": "the call was refused, or its reply could not be used",
}


class HostedStopped(Exception):
    """A hosted call that gave no usable reply. `message` is for the owner to read."""

    def __init__(self, reason: str, message: str) -> None:
        if reason not in REASONS:
            raise ValueError(f"unknown reason {reason!r}")
        super().__init__(message)
        self.reason = reason
        self.message = message


@dataclass(frozen=True, slots=True)
class HostedReply:
    """`model` is the name the provider reported: the one asked, or a dated form of it. `usage` and
    `cost_nanousd` are this reply's, None when unknown, without the failed attempts before it. The
    record has the same, except when it could not be written after the reply: then its row stays
    unknown. `settings` are the ones sent."""

    message: Mapping[str, Any] = field(repr=False)
    tool_calls: tuple[Mapping[str, Any], ...] = field(repr=False)
    model: str
    stop_reason: str | None
    usage: Usage
    cost_nanousd: int | None
    settings: Mapping[str, Any]


class _NoStore:
    """This mode's record is the transport's; the gateway's own store is not used."""

    def write(self, attempt: Attempt, *, text_allowed: bool = False) -> None:
        pass


def _stopped(failure: CallFailed, last_error: str | None) -> HostedStopped:
    if failure.code in REASONS:
        return HostedStopped(failure.code, str(failure))
    reason = _REASON_OF[failure.failure_class]
    says = _SAYS[reason]
    attempts = len(failure.classes) if isinstance(failure, AttemptsFailed) else 1
    if attempts > 1:
        says += f" ({attempts} attempts)"
    return HostedStopped(reason, f"{says}: {last_error or failure}")


class SimpleKeyClient:
    """Hosted calls for one component of the owner's, from its own process.

    The keyword arguments after `run_id` go to `SimpleKeyTransport`: `run_limit_nanousd` and
    `agent_may_run` are for model-bench's hosted run, the others for tests and a test launcher
    only."""

    def __init__(
        self,
        component: str,
        *,
        run_id: str | None = None,
        sleep: Callable[[float], object] = time.sleep,
        endpoint: str = ENDPOINT,
        **transport: Any,
    ) -> None:
        for name in (component, run_id):
            if name is not None and not IDENT.fullmatch(name):
                raise ValueError("component and run id must match [A-Za-z0-9_:.\\-/@+]{1,200}")
        self._component = component
        self._run_id = run_id
        self._sleep = sleep
        self._endpoint = endpoint
        self._transport = transport
        self._new_transport()  # refuses wrong arguments here, not at the first call

    def _new_transport(self) -> SimpleKeyTransport:
        return SimpleKeyTransport(endpoint=self._endpoint, **self._transport)

    def _config(self, timeout_s: float) -> GatewayConfig:
        provider = {
            "kind": "anthropic",
            "base_url": self._endpoint,
            "model": MODEL,
            "pinned_models": [MODEL],
            "key_ref": "simple-key",
            "wire_profile": "haiku-5-5",
        }
        site = {
            "component": self._component,
            "scopes": [_SCOPE],
            "chain": [_PROVIDER],
            "timeout_s": timeout_s,
            "retry": {
                "max": len(RETRY_WAITS_S),
                "on": list(_RETRIED),
                "wait_s": list(RETRY_WAITS_S),
            },
        }
        return GatewayConfig(
            protected=True,  # built here, not read from a file
            providers={_PROVIDER: provider},
            scopes={_SCOPE: {}},
            call_sites={_CALL_SITE: site},
        )

    def chat(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        max_tokens: int,
        timeout_s: float,
    ) -> HostedReply:
        """One call, or `HostedStopped`. `timeout_s` bounds each attempt, not the call: with three
        retries and their waits a call takes about four times that and 40 s more at most. Longer
        only when the record is locked (up to 5 s before and 5 s after each attempt) or when
        several addresses of the provider do not answer (`timeout_s` for each)."""
        if type(max_tokens) is not int or max_tokens < 1:
            raise ValueError("max_tokens must be a positive whole number")
        if type(timeout_s) not in (int, float) or not 0 < timeout_s < math.inf:
            raise ValueError("timeout_s must be a positive number of seconds")
        # One transport per call: what it keeps of the last exchange is this call's.
        transport = self._new_transport()
        gateway = Gateway(self._config(timeout_s), transport, _NoStore(), sleep=self._sleep)
        request = Request(
            _CALL_SITE,
            tuple(messages),
            run_id=self._run_id,
            tools=None if tools is None else tuple(tools),
            settings={"max_tokens": max_tokens},
        )
        try:
            reply = gateway.call(request)
        except CallFailed as exc:
            reply, stopped = None, _stopped(exc, transport.last_error)
        if reply is None:
            raise stopped  # outside the handler, so that nothing is attached to it
        figures = transport.figures
        if not figures.same_model:
            raise HostedStopped(
                "rejected",
                f"another model than {MODEL} answered ({figures.model}). The reply is not used; "
                "the spending record names the model, its cost is unknown",
            )
        return HostedReply(
            message=reply.message,
            tool_calls=tuple(reply.message.get("tool_calls", ())),
            model=figures.model,
            stop_reason=reply.provider_detail.get("stop_reason"),
            usage=Usage(figures.input_tokens, figures.output_tokens),
            cost_nanousd=figures.cost_nanousd,
            settings=transport.settings,
        )
