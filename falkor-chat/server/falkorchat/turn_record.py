"""The record of a measured run: what happened in each turn of the shop's agent, one JSON
object per line (docs/plans/cyber-storefront.md §3.10).

Off unless `FALKORCHAT_TURN_RECORD` names a file. A line is written when its event happens, and
whole, so a turn that fails leaves what came before. The current turn is kept in a
`ContextVar`: whoever writes a line, the transport wrapper below included, needs no parameter
to say which turn it belongs to.

Every line has `event` (its kind) and `time` (UTC milliseconds); a line of a turn also has
`turnId`, `threadId` and `messageId`, the id of the visitor's message. Outside a turn these
three are absent. The kinds and their values are the table of §3.10.

**Writing never raises.** A line that cannot be written is an error in the log, and whoever
reads the record notices that it is missing.

The file holds chat texts: only its owner can read it, and it cannot be inside the repository.
It never holds a header, a key or an address of a provider.
"""

from __future__ import annotations

import json
import logging
import os
import stat
import threading
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .spend import (
    NANOS_PER_USD,
    Outcome,
    PaidCallBlockedError,
    TokenPrice,
    answered_outcome,
    failed_outcome,
    now_ms,
)

_log = logging.getLogger(__name__)

_REPOSITORY = Path(__file__).resolve().parents[3]


def _same_file(a: str | Path, b: str | Path) -> bool:
    try:
        return os.path.samefile(a, b)
    except OSError:  # one does not exist yet
        return os.path.realpath(a) == os.path.realpath(b)


@dataclass(frozen=True)
class _Turn:
    recorder: TurnRecorder
    ids: dict[str, Any]


_current: ContextVar[_Turn | None] = ContextVar("falkorchat_recorded_turn", default=None)


class TurnRecorder:
    """Writes to one file, from any thread. The file is opened for each line, so nothing is
    held back, and a fault that has gone away does not last."""

    def __init__(self, path: str | Path, *, spending_record: str | Path | None = None) -> None:
        self.path = str(path)
        if not os.path.isabs(self.path):
            raise ValueError(f"FALKORCHAT_TURN_RECORD must be an absolute path: {self.path!r}")
        if (_REPOSITORY / ".git").exists() and Path(
            os.path.realpath(self.path)
        ).is_relative_to(_REPOSITORY):
            raise ValueError(
                f"FALKORCHAT_TURN_RECORD holds chat texts and must be outside the repository: "
                f"{self.path!r}"
            )
        if spending_record is not None and _same_file(self.path, spending_record):
            raise ValueError(
                f"FALKORCHAT_TURN_RECORD must not be the spending record: {self.path!r}"
            )
        self._lock = threading.Lock()

    @contextmanager
    def turn(self, *, turn_id: str, thread_id: str, message_id: str) -> Iterator[None]:
        """Every line written inside belongs to this turn. Reset at the end, however it ends:
        turns run on reused threads."""
        ids = {"turnId": turn_id, "threadId": thread_id, "messageId": message_id}
        token = _current.set(_Turn(self, ids))
        try:
            yield
        finally:
            _current.reset(token)

    def write(self, line: str, **values: Any) -> None:
        """Append one line of the kind `line`. Never raises."""
        try:
            turn = _current.get()
            own = {"event": line, "time": now_ms(), **(turn.ids if turn else {})}
            # `own` twice: first in the line, and not to be replaced. ASCII only, so any text
            # a model can produce is written, half a character included.
            self._append(json.dumps({**own, **values, **own}).encode("ascii") + b"\n")
        except Exception as exc:  # noqa: BLE001 - the shop never stops because of the record
            _log.error(
                "a %s line is missing from the turn record %s: %s: %s",
                line, self.path, type(exc).__name__, exc,
            )

    def _append(self, data: bytes) -> None:
        with self._lock:
            os.makedirs(os.path.dirname(self.path), mode=0o700, exist_ok=True)
            # O_NONBLOCK: opening a named pipe would wait for its reader
            fd = os.open(
                self.path,
                os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_NONBLOCK | os.O_CLOEXEC, 0o600,
            )
            try:
                info = os.fstat(fd)
                if not stat.S_ISREG(info.st_mode):
                    raise OSError("not a regular file")
                if info.st_mode & 0o077:
                    os.fchmod(fd, 0o600)
                if info.st_size and os.pread(fd, 1, info.st_size - 1) != b"\n":
                    data = b"\n" + data  # a line cut off earlier must not swallow this one
                while data:
                    data = data[os.write(fd, data):]
            finally:
                os.close(fd)


def record(line: str, **values: Any) -> None:
    """Write a line to the recorder of the current turn; outside a turn do nothing."""
    turn = _current.get()
    if turn is not None:
        turn.recorder.write(line, **values)


def recording_transport(
    transport: Callable[[str, dict[str, Any]], dict[str, Any]],
    *,
    recorder: TurnRecorder | None,
    model: str,
    price: TokenPrice | None,
) -> Callable[[str, dict[str, Any]], dict[str, Any]]:
    """`transport`, with one `answer` line for each call, to any address. What it sends, returns
    and raises is unchanged. The line goes to the recorder of the current turn, or to
    `recorder` for a call outside one."""

    def _write(outcome: Outcome, **values: Any) -> None:
        turn = _current.get()
        target = turn.recorder if turn is not None else recorder
        if target is None:
            return
        cost = None if outcome.status == "unknown" else (outcome.cost or 0) / NANOS_PER_USD
        target.write("answer", **{
            "model": None, "reportedModel": None, "inputTokens": outcome.input_tokens,
            "outputTokens": outcome.output_tokens, "cost": cost, "status": outcome.status,
            "failure": None, **values,
        })

    def _recorded(url: str, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            body = transport(url, payload)
        except BaseException as exc:
            refused = {"status": "refused"} if isinstance(exc, PaidCallBlockedError) else {}
            _write(failed_outcome(exc), failure=_failure(exc), **refused)
            raise
        reported = body.get("model") if isinstance(body, Mapping) else None
        _write(
            answered_outcome(body, price), model=model,
            reportedModel=reported if isinstance(reported, str) else None,
        )
        return body

    return _recorded


def _failure(exc: BaseException) -> str:
    """The kind of the failure, never its message: that names the address, and can quote what
    was sent."""
    kind, status = getattr(exc, "kind", None), getattr(exc, "status", None)
    if kind is None:
        return type(exc).__name__
    return f"{kind} {status}" if isinstance(status, int) else str(kind)
