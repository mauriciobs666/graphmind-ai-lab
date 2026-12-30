"""The broker's side of the simple key mode: the hosted exchanger that sends ccg's own two requests with the owner's saved
key (``docs/plans/simple-hosted-key.md`` §3.3, §3.5), within the month's spending limit (``simple-hosted-key2.md`` §3.3).

The broker never imports ``llmgateway``, so the key rules, the limits, the prices and the spending record of
``llmgateway.simplekey`` are repeated here; ``llm-gateway/tests/simple_key_cases.json`` holds the two equal. ``cpg/tests/test_broker_simplekey_front.py``
holds the two requests below equal to what the front sends.
"""
from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import os
import pwd
import re
import sqlite3
import stat
import time
import urllib.parse
import uuid
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping

from ccg.broker import addr as addr_mod
from ccg.broker import structured
from ccg.broker.audit import PreconditionError
from ccg.broker.structured import Exchange, HiddenBytes

MODEL = "claude-haiku-5-5"
ENDPOINT = "https://api.anthropic.com:443"
PATH = "/v1/messages"
ANTHROPIC_VERSION = "2023-06-01"
COMPONENT = "ccg"
TEST_KEY_PREFIX = "simple-mode-test-key-"
AGENT_SESSION = "CLAUDE_CODE_CHILD_SESSION"  # Claude Code sets it for every command an agent runs

REFUSAL_STATUS = 499  # the key holder's form of a refusal, which the gateway treats as final
REFUSAL_CONTENT_TYPE = "application/vnd.llmgateway.refusal+json"
#: `simpleKeyReason` -> `holderRefusal`
REASONS = {"no-key": "key_missing", "test-key": "key_missing", "unsafe-key": "key_missing", "code-changed": "key_missing",
           "not-recorded": "key_missing", "not-a-ccg-request": "body_invalid", "limits-not-set": "key_missing",
           "limits-unreadable": "key_missing", "month-limit": "key_missing"}

#: Shown for a pause whose own text is not to be had.
PAUSED = "hosted use is paused until the broker is restarted: run `cpg/infra/ccg-broker.sh restart`"
_SAVE = "The owner saves a key with `llm-gateway/bin/simple-key key`."


class Refused(Exception):
    """A hosted call that is not sent. ``detail`` is one line for a person; it never quotes the key or the request."""

    def __init__(self, reason: str, detail: str):
        super().__init__(detail)
        self.reason, self.detail = reason, detail


# ------------------------------------------------------------------ ccg's own two requests

# SHA-256 of `front/prompts/interpret.txt`, of `front/prompts/summary.txt`, and of the question's `output_config` in
# the spelling of `structured.serialize_body`.
QUESTION_SYSTEM = "fa1dc0985339abaa8fa9ec99c639027d84c6f447a9964219299b3e141f6c9fad"
QUESTION_OUTPUT = "235e5d48779a474fc2ab487fbb6be021c0661278a91ea122c7dfebecfa0000e3"
SUMMARY_SYSTEM = "a361428ff59559da553c73f117c1890f10b895e932dbd1c3b4a63df21b02a68d"
QUESTION_MAX_TOKENS, SUMMARY_MAX_TOKENS = 384, 200
QUESTION_MAX_CHARS = 1000
THINKING_OFF = {"type": "disabled"}
_BODY_KEYS = {"model", "max_tokens", "system", "messages", "thinking"}
_RESOLVED_COUNTS = {"items", "confirmed", "possible", "groups", "groupedMembers"}
_DIRECTIONS = ("impact", "depends-on")
_OTHER_STATUSES = ("ambiguous", "unresolved")
_MOST_COUNTED = 10**9  # far above any answer; without a limit a number could carry a text


def _is(text: Any, sha256: str) -> bool:
    return isinstance(text, str) and hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest() == sha256


def _user_text(messages: Any) -> "str | None":
    """The one user message's text; None for anything else."""
    if not isinstance(messages, list) or len(messages) != 1 or not isinstance(messages[0], dict):
        return None
    [message] = messages
    if set(message) != {"role", "content"} or message["role"] != "user" or not isinstance(message["content"], str):
        return None
    return message["content"]


def _is_digest(text: str) -> bool:
    """The summary's counts exactly as the front writes them: one spelling only, so nothing else fits in."""
    found = _json_object(text)
    if found is None or text != json.dumps(found, sort_keys=True):
        return False
    status = found.pop("status", None)
    if status == "resolved":
        names = _RESOLVED_COUNTS
        if found.pop("direction", None) not in _DIRECTIONS:
            return False
    elif status in _OTHER_STATUSES:
        names = {"options"}
    else:
        return False
    return set(found) == names and all(type(v) is int and 0 <= v <= _MOST_COUNTED for v in found.values())


def is_ccg_request(body: Any) -> bool:
    """The question or the summary of §3.5's table, and nothing else."""
    if not isinstance(body, dict) or body.get("model") != MODEL or body.get("thinking") != THINKING_OFF:
        return False
    text, limit = _user_text(body.get("messages")), body.get("max_tokens")
    if text is None or type(limit) is not int:
        return False
    if set(body) == _BODY_KEYS | {"output_config"}:
        output = json.dumps(body["output_config"], ensure_ascii=False, separators=(",", ":"))
        return (limit == QUESTION_MAX_TOKENS and _is(output, QUESTION_OUTPUT) and _is(body["system"], QUESTION_SYSTEM)
                and len(text) <= QUESTION_MAX_CHARS)
    return (set(body) == _BODY_KEYS and limit == SUMMARY_MAX_TOKENS and _is(body["system"], SUMMARY_SYSTEM)
            and _is_digest(text))


# ------------------------------------------------------------------ the key


def _home() -> Path:
    """By the password database: ``HOME`` could be set by the caller."""
    return Path(pwd.getpwuid(os.getuid()).pw_dir)


def key_path() -> Path:
    return _home() / ".config" / "llmgateway" / "simple" / "simple-mode.key"


_KEY = re.compile(rb"[!-~]{1,4096}")
_LONGEST_KEY_FILE = 2 * 4096  # with the whitespace around the key


class _Secret(str):
    """A text that a tool which prints local variables does not show, nor a part of it. ``str(x)`` and ``encode()`` give
    the text itself."""

    def __repr__(self) -> str:
        return "<hidden>"

    def __getitem__(self, index) -> "_Secret":
        return _Secret(super().__getitem__(index))


def _in_git_tree(folder: Path) -> bool:
    """Where the folder really is: ``~/.config`` may be a link into a repository of settings."""
    real = Path(os.path.realpath(folder))
    return any(os.path.lexists(parent / ".git") for parent in (real, *real.parents))


def _read_private(path: Path, longest: int = _LONGEST_KEY_FILE) -> HiddenBytes:
    """The content of an own, private, regular file; at most one byte over ``longest``. The refusals speak of the key;
    `read_limits` words its own."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    except (FileNotFoundError, NotADirectoryError):
        raise Refused("no-key", f"no key is saved. {_SAVE}") from None
    except OSError as exc:
        raise Refused("unsafe-key", f"{path} is a link or cannot be opened ({exc.strerror})") from None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise Refused("unsafe-key", f"{path} is not a regular file")
        if st.st_uid != os.getuid():
            raise Refused("unsafe-key", f"{path} belongs to another account")
        if st.st_mode & 0o077:
            raise Refused("unsafe-key", f"{path} is open to other accounts: `chmod 600` closes it")
        with os.fdopen(fd, "rb", closefd=False) as file:
            return HiddenBytes(file.read(longest + 1))
    finally:
        os.close(fd)


def read_key(path: "str | os.PathLike[str] | None" = None, *, environ: "Mapping[str, str] | None" = None) -> str:
    """The saved key, or `Refused`. Read for every call, so a replaced or removed key counts at once. Never in an agent's
    session: the broker's own environment is closed, so this stops a script that imports the module."""
    if AGENT_SESSION in (os.environ if environ is None else environ):
        raise Refused("unsafe-key", "this is an agent's session: only ccg's broker reads the key")
    path = key_path() if path is None else Path(path)
    raw = _read_private(path)
    if _in_git_tree(path.parent):
        raise Refused("unsafe-key", f"{path} is inside a git work tree")
    text = HiddenBytes(raw.strip())
    if not text:
        raise Refused("no-key", f"{path} is empty. {_SAVE}")
    if len(raw) > _LONGEST_KEY_FILE or not _KEY.fullmatch(text):
        raise Refused("unsafe-key",
                      f"{path} does not hold one key: 1 to 4096 printable ASCII characters without a space")
    return _Secret(text.decode("ascii"))


def refuse_test_key(key: str, endpoint: str) -> None:
    """The key that ``simple-key setup`` generates never goes to the real address."""
    host = urllib.parse.urlsplit(endpoint).hostname
    if host == urllib.parse.urlsplit(ENDPOINT).hostname and key.startswith(TEST_KEY_PREFIX):
        raise Refused("test-key", f"only the test key is saved. {_SAVE}")


def _key_forms(key: str) -> list[HiddenBytes]:
    """The key as a reply could spell it: as it is, JSON- and URL-escaped, in hexadecimal and inside base64."""
    raw = HiddenBytes(key.encode("ascii"))
    forms = [raw, HiddenBytes(json.dumps(str(key))[1:-1].encode()), HiddenBytes(urllib.parse.quote(raw, safe="").encode()),
             HiddenBytes(raw.hex().encode())]
    for shift in range(3):  # where the key starts within a base64 group; the characters it shares with others are left out
        skip, end = (0, 2, 3)[shift], (shift + len(raw)) * 8 // 6
        for encode in (base64.b64encode, base64.urlsafe_b64encode):
            forms.append(HiddenBytes(encode(b"x" * shift + raw)[skip:end]))
    return [f for f in forms if len(f) >= 8]


def _without_key(data: bytes, key: str) -> bytes:
    for form in _key_forms(key):
        data = data.replace(form, b"[redacted]")
    return data


def _clean_body(data: bytes, key: str) -> bytes:
    """A reply without the key, also where JSON escapes spell it another way."""
    data = _without_key(data, key)
    try:
        plain = json.dumps(json.loads(data)).encode("ascii")
    except (ValueError, RecursionError):
        return data
    cleaned = _without_key(plain, key)
    return data if cleaned == plain else cleaned


# ------------------------------------------------------------------ the spending limits

_AMOUNTS = ("run_nanousd", "month_nanousd")
_LONGEST_LIMITS_FILE = 4096
_SET_BOTH = "`llm-gateway/bin/simple-key limit --run <US$> --month <US$>`"
_NOT_SET = f"hosted use is off: the spending limits are not set. The owner sets both with {_SET_BOTH}."
_UNREADABLE = "hosted use is off: {path} cannot be read as the spending limits. The owner sets both with " + _SET_BOTH + "."
_MONTH_REACHED = ("this month's spending limit of US${limit} is reached (US${counted} counted, an estimate): the call was not "
                  "sent. The owner raises it with `llm-gateway/bin/simple-key limit --month <US$>`, or waits for next month.")


def limits_path() -> Path:
    return _home() / ".config" / "llmgateway" / "simple" / "limits.json"


def _once(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    found = dict(pairs)
    if len(found) != len(pairs):
        raise ValueError("a member is there twice")
    return found


def read_limits(path: "str | os.PathLike[str] | None" = None) -> dict[str, int]:
    """Both amounts in billionths of a dollar, or `Refused`: there is no default. Read for every call."""
    path = limits_path() if path is None else Path(path)
    found: Any = {}
    try:
        raw = _read_private(path, _LONGEST_LIMITS_FILE)
        if len(raw) > _LONGEST_LIMITS_FILE or _in_git_tree(path.parent):
            raise ValueError
        found = json.loads(raw.decode("utf-8"), object_pairs_hook=_once)
        if not isinstance(found, dict) or not set(found) <= set(_AMOUNTS):
            raise ValueError
        if not all(type(value) is int and value >= 0 for value in found.values()):
            raise ValueError
    except (Refused, OSError, ValueError, RecursionError) as exc:
        if not (isinstance(exc, Refused) and exc.reason == "no-key"):  # no file: nothing is set
            raise Refused("limits-unreadable", _UNREADABLE.replace("{path}", str(path))) from None
    if len(found) != len(_AMOUNTS):
        raise Refused("limits-not-set", _NOT_SET)
    return found


def format_usd(nanousd: int) -> str:
    whole, fraction = divmod(nanousd, 10**9)
    return f"{whole}.{fraction:09d}".rstrip("0").rstrip(".")


# ------------------------------------------------------------------ prices and what a reply says

# Prices read on this day (https://platform.claude.com/docs/en/about-claude/pricing), in billionths of a dollar per token.
# A longer prompt pays the higher prices for all its tokens.
PRICE_VERSION = "2026-12-24"
LONG_PROMPT_OVER = 100_000
INPUT_OUTPUT_PRICE = (100, 500)
LONG_INPUT_OUTPUT_PRICE = (500, 2500)

_NAME = re.compile(r"[A-Za-z0-9_:.\-/@+]{1,200}")
_SAME_MODEL = re.compile(re.escape(MODEL) + r"(-[0-9]{8})?")  # the dated form names a snapshot of it
_STOP_REASON = re.compile(r"[a-z_]{1,64}")
_MOST_TOKENS = 10**9


def cost_nanousd(input_tokens: "int | None", output_tokens: "int | None") -> "int | None":
    """The estimated cost in billionths of a dollar; None when a count is unknown. ``input_tokens`` is the whole prompt."""
    if input_tokens is None or output_tokens is None:
        return None
    per_input, per_output = LONG_INPUT_OUTPUT_PRICE if input_tokens > LONG_PROMPT_OVER else INPUT_OUTPUT_PRICE
    return input_tokens * per_input + output_tokens * per_output


def _json_object(data: "str | bytes") -> "dict[str, Any] | None":
    try:
        found = json.loads(data)
    except (ValueError, RecursionError):
        return None
    return found if isinstance(found, dict) else None


def _tokens(usage: Any) -> "tuple[int, int] | tuple[None, None]":
    """The whole prompt, cached tokens included, and the output; unknown when any part is missing or malformed."""
    if not isinstance(usage, dict):
        return None, None
    prompt = [usage.get("input_tokens")]
    prompt += [usage[k] for k in ("cache_read_input_tokens", "cache_creation_input_tokens") if usage.get(k) is not None]
    output = usage.get("output_tokens")
    if not all(type(n) is int and 0 <= n <= _MOST_TOKENS for n in (*prompt, output)):
        return None, None
    return sum(prompt), output


def read_figures(reply: Mapping[str, Any]) -> dict[str, Any]:
    """The columns one successful reply adds to its row. A text that is not a plain name is replaced, so nothing else can
    get into the record. No cost when another model answered, whose prices are not known here."""
    model, stop = reply.get("model"), reply.get("stop_reason")
    plain = isinstance(model, str) and _NAME.fullmatch(model) is not None
    prompt, output = _tokens(reply.get("usage"))
    return {
        "input_tokens": prompt,
        "output_tokens": output,
        "cost_nanousd": cost_nanousd(prompt, output) if plain and _SAME_MODEL.fullmatch(model) else None,
        "model": model if plain else "invalid-reported-model",
        "stop_reason": stop if stop is None or (isinstance(stop, str) and _STOP_REASON.fullmatch(stop)) else "invalid",
    }


# ------------------------------------------------------------------ the spending record

RECORD_VERSION = 2
BOUND_MARGIN_TOKENS = 1024  # covers the text the provider adds for tools
UNBOUNDED_NANOUSD = 11_000_000  # what a row without a cost and without a bound counts
# What one row adds to the month: its cost; nothing when the provider refused the call (408, 504 and 524 do not say
# that); else its bound, as for a call in flight.
_COUNTED = f"""SELECT COALESCE(SUM(CASE
    WHEN cost_nanousd IS NOT NULL THEN cost_nanousd
    WHEN http_status >= 400 AND http_status NOT IN (408, 504, 524) THEN 0
    ELSE COALESCE(bound_nanousd, {UNBOUNDED_NANOUSD}) END), 0) FROM simple_key_calls WHERE ts >= ? AND ts < ?"""
BUSY_WAIT_S = 5.0
_TABLE = """CREATE TABLE simple_key_calls (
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


def record_path() -> Path:
    return _home() / ".local" / "state" / "llmgateway" / "simple-key.sqlite3"


class NotRecorded(Exception):
    """Nothing was written."""


def _settings_text(body: Mapping[str, Any]) -> str:
    """Only these two values of a body are ever recorded."""
    limit = body.get("max_tokens")
    if type(limit) is not int or limit < 1 or body.get("thinking") != THINKING_OFF:
        raise NotRecorded("only `max_tokens` and disabled `thinking` can be recorded as settings")
    return json.dumps({"max_tokens": limit, "thinking": THINKING_OFF}, separators=(",", ":"))


def bound_nanousd(body_bytes: int, max_tokens: int) -> int:
    """What a call can cost at most: a token is at least one byte of the body."""
    return cost_nanousd(body_bytes + BOUND_MARGIN_TOKENS, max_tokens)


def _month(now: float) -> tuple[float, float]:
    """The first second of the calendar month of ``now`` in local time, and of the next one."""
    year, month = time.localtime(now)[:2]
    return tuple(time.mktime((year, m, 1, 0, 0, 0, 0, 0, -1)) for m in (month, month + 1))


class SpendLog:
    """The spending record, shared with the gateway: one row per hosted call, written before it is sent and completed from its
    reply. Every method opens its own connection and waits up to `BUSY_WAIT_S` for a lock."""

    def __init__(self, path: "str | os.PathLike[str] | None" = None, *, clock: Callable[[], float] = time.time):
        self._path = record_path() if path is None else Path(path)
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
        fd = os.open(self._path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, 0o600)
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise NotRecorded(f"{self._path} is not a regular file")
        finally:
            os.close(fd)

    @contextlib.contextmanager
    def _writing(self, *, create: bool) -> Iterator[sqlite3.Connection]:
        """One transaction under one write lock; a new record's table, version and first row are in the same one."""
        try:
            self._check_place()
            if create:
                self._create()
            uri = f"file:{urllib.parse.quote(str(self._path))}?mode=rw"  # never creates: a file removed meanwhile stays removed
            with contextlib.closing(sqlite3.connect(uri, uri=True, timeout=BUSY_WAIT_S, isolation_level=None)) as db:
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

    def begin(self, run_id: "str | None", body: Mapping[str, Any], *, body_bytes: int) -> str:
        """The row of a call about to be sent, its usage unknown. Returns its id.

        `Refused`, with no row, when the limits are not usable or the month's is reached. The sum and the row are one
        transaction, so a call in flight counts for every other one. ccg has no limit for a run."""
        settings = _settings_text(body)
        if run_id is not None and not _NAME.fullmatch(run_id):
            raise NotRecorded("the run id must be a plain identifier")
        limit = read_limits()["month_nanousd"]
        bound = bound_nanousd(body_bytes, body["max_tokens"])
        call_id = uuid.uuid4().hex
        with self._writing(create=True) as db:
            now = self._clock()
            (counted,) = db.execute(_COUNTED, _month(now)).fetchone()
            if counted >= limit:
                reached = _MONTH_REACHED.replace("{limit}", format_usd(limit))
                raise Refused("month-limit", reached.replace("{counted}", format_usd(counted)))
            added = db.execute("INSERT INTO simple_key_calls (id, ts, component, run_id, model, settings, price_version,"
                               " bound_nanousd) VALUES (?,?,?,?,?,?,?,?)",
                               (call_id, now, COMPONENT, run_id, MODEL, settings, PRICE_VERSION, bound))
            if added.rowcount != 1:  # a trigger in the file can drop a row without an error
                raise NotRecorded(f"{self._path} did not take the row")
        return call_id

    def finish(self, call_id: str, http_status: int, figures: "Mapping[str, Any] | None" = None) -> None:
        """Complete a row. Without ``figures`` (`read_figures`) its usage and cost stay unknown."""
        columns = {"http_status": http_status, **(figures or {})}
        assignments = ", ".join(f"{name} = ?" for name in columns)
        with self._writing(create=False) as db:
            changed = db.execute(f"UPDATE simple_key_calls SET {assignments} WHERE id = ?", (*columns.values(), call_id))
            if changed.rowcount != 1:
                raise NotRecorded("the call's row is gone")


# ------------------------------------------------------------------ the exchanger


def harden() -> None:
    """No core file, and no other process of this account reads this one's memory: both could show the key. From here on
    root owns the files in ``/proc/<pid>``; ``cmdline`` and ``status`` stay readable."""
    import ctypes
    import resource

    set_dumpable, get_dumpable = 4, 3
    try:
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        libc = ctypes.CDLL(None)
        none = [ctypes.c_ulong(0)] * 4
        libc.prctl(set_dumpable, *none)
        if libc.prctl(get_dumpable, *none) != 0:
            raise OSError("the process is still dumpable")
    except (OSError, ValueError, AttributeError) as exc:
        raise PreconditionError(f"core files and memory reading cannot be switched off: {exc}") from None


def _log_nothing(_message: str) -> None:
    pass


class SimpleKeyExchanger:
    """The broker's ``hosted_exchanger`` with ``--simple-key``: ``(endpoint, method, path, body, gateway_run_id) -> Exchange``.

    The order of a call: that it is one of ccg's own two; that hosted use is not paused; the key, and that it is not the
    test key; the address; the limits and the row; then the connection. Whatever stops it before the row leaves no row and nothing was
    sent. From the row on there is exactly one, unknown until the reply completes it, and nothing here sends a call twice.

    ``local_entries`` are the manifests' ``egress.local``: a hosted name must not lead to one of them. Hosted
    use is off for the life of the object when ``paused`` is not None. It is then a function that returns the text to show
    now, the cause and the remedy; whatever it returns or raises, hosted use stays off. The other keyword arguments are for tests only, and all but ``record_path``
    need ``key_path``: the saved key goes to no other address unless its file is named."""

    def __init__(self, local_entries: Iterable[Mapping[str, Any]] = (), *, paused: "Callable[[], str] | None" = None,
                 log: Callable[[str], None] = _log_nothing, record_path: "str | os.PathLike[str] | None" = None,
                 key_path: "str | os.PathLike[str] | None" = None, **seams: Any):
        if seams and key_path is None:
            raise ValueError("these arguments are for tests: give key_path with them")
        self._paused, self.log = paused, log
        self._egress = {"local": list(local_entries)}
        self._key_path, self._record_path = key_path, record_path
        self._set_seams(**seams)

    def _set_seams(self, *, endpoint: str = ENDPOINT, environ: "Mapping[str, str] | None" = None,
                   resolver: Callable[[str], list[str]] = addr_mod.default_resolver,
                   iface: Callable[[], addr_mod.IfaceData] = addr_mod.read_interfaces,
                   clock: Callable[[], float] = time.time,
                   tls_factory: Callable[[], Any] = structured.make_tls_context,
                   exchanger: Callable[..., Exchange] = structured.exchange) -> None:
        if not endpoint.startswith("https://"):
            raise ValueError("this mode sends only over https")
        self._endpoint, self._environ = endpoint, environ
        self._record = SpendLog(self._record_path, clock=clock)
        self._resolver, self._iface, self._tls_factory, self._exchanger = resolver, iface, tls_factory, exchanger

    def _pause_text(self) -> str:
        try:
            text = self._paused()
        except Exception:  # only the wording is lost
            text = None
        return text if isinstance(text, str) and text else PAUSED

    def _usable_key(self) -> str:
        if self._paused is not None:
            raise Refused("code-changed", self._pause_text())
        key = read_key(self._key_path, environ=self._environ)
        refuse_test_key(key, self._endpoint)
        return key

    def state(self) -> "tuple[str | None, str | None]":
        """The pause or the fault of the saved key that refuses every hosted call now, as ``(simpleKeyReason, detail)``, or
        ``(None, None)``. That is no promise that a call goes through: the spending record and the provider's address are
        checked by the call alone, because the first takes a write to the record and the second a name lookup, and asking for
        the state changes nothing. A record that cannot be written refuses each call as ``not-recorded``."""
        try:
            self._usable_key()
        except Refused as exc:
            return exc.reason, exc.detail
        return None, None

    def __call__(self, endpoint: str, method: str, path: str, body: bytes, gateway_run_id: "str | None") -> Exchange:
        try:
            return self._send(endpoint, method, path, body, gateway_run_id)
        except Refused as exc:
            self.log(f"hosted call refused: {exc.reason}: {exc.detail}")
            refusal = {"holderRefusal": REASONS[exc.reason], "simpleKeyReason": exc.reason, "simpleKeyDetail": exc.detail}
            return Exchange("completed", REFUSAL_STATUS, REFUSAL_CONTENT_TYPE, structured.serialize_body(refusal), 0, 0)
        except addr_mod.AddressDenied as exc:
            self.log(f"hosted call not sent: {exc.reason}")
            return Exchange("upstream-error", None, None, None, 0, 0)

    def _send(self, endpoint: str, method: str, path: str, body: bytes, run_id: "str | None") -> Exchange:
        asked = _json_object(body or b"")
        try:
            if (endpoint, method, path) != (self._endpoint, "POST", PATH) or not is_ccg_request(asked):
                raise ValueError
            body = structured.serialize_body(asked)  # what was checked, not what was received
        except ValueError:  # also half of a two-part character, which has no bytes
            raise Refused("not-a-ccg-request", "only ccg's own question and summary are sent to the hosted model") from None
        key = self._usable_key()
        address = addr_mod.validate(self._egress, "hosted", {"endpoint": self._endpoint}, resolver=self._resolver,
                                    iface=self._iface)
        tls = self._tls_factory()
        host = urllib.parse.urlsplit(self._endpoint).hostname
        try:
            call_id = self._record.begin(run_id, asked, body_bytes=len(body))
        except NotRecorded as exc:
            raise Refused("not-recorded", f"the call could not be recorded and was not sent: {exc}") from None
        reply = self._exchanger("https", host, address.port, address.addr, method, path, body, tls_context=tls,
                                extra_headers={"anthropic-version": ANTHROPIC_VERSION, "x-api-key": key})
        return self._completed(call_id, reply, key)

    def _completed(self, call_id: str, reply: Exchange, key: str) -> Exchange:
        """The reply without the key, after its row is completed. A row that cannot be completed stays unknown, and the
        reply, which is paid for, still goes back."""
        if reply.close_reason == "response-too-large" and reply.head_status is not None:
            # It was answered and paid for. As a `response-too-large` the gateway would ask again; an answer that cannot be
            # read is final.
            reply = reply._replace(close_reason="completed", status=reply.head_status, body=b"")
            self.log(f"a hosted reply over the size limit was dropped (HTTP {reply.status})")
        elif reply.close_reason != "completed":
            return reply  # no whole answer: the row stays unknown
        content_type = reply.content_type
        if content_type is not None:
            content_type = _without_key(content_type.encode("latin-1", "replace"), key).decode("latin-1")
        body = _clean_body(reply.body or b"", key)
        answer = _json_object(body) if 200 <= reply.status < 300 else None
        try:
            self._record.finish(call_id, reply.status, None if answer is None else read_figures(answer))
        except NotRecorded as exc:
            self.log(f"the spending record stays unknown for one call: {exc}")
        return reply._replace(content_type=content_type, body=body)
