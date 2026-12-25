"""How `stop` reaches other programs. Asking `claude` and `ss` goes through `run`, the docker commands
that save and end the main database through `docker`, and a signal through `Handle`; the test runner wraps
all three."""

from __future__ import annotations

import os
import select
import signal
import subprocess
from collections.abc import Mapping, Sequence

from devenv.text import shown


class NoAnswer(RuntimeError):
    """Nothing can be said: never the same as "nothing there"."""


def run(argv: Sequence[str], env: Mapping[str, str], limit_s: float) -> str:
    """Its standard output, or NoAnswer. In a session of its own, so that it cannot reach the
    terminal, and in `/`, so that no project's settings apply."""
    try:
        p = subprocess.run(list(argv), env=dict(env), cwd="/", stdin=subprocess.DEVNULL, capture_output=True,
                           text=True, errors="replace", timeout=limit_s, start_new_session=True)
    except subprocess.TimeoutExpired:
        raise NoAnswer(f"{argv[0]} did not answer within {limit_s:.0f} s") from None
    except OSError as exc:
        raise NoAnswer(f"{argv[0]}: {exc.strerror}") from None
    if p.returncode:
        said = p.stderr.strip().splitlines() or [f"exit status {p.returncode}"]
        raise NoAnswer(f"{argv[0]}: {shown(said[-1], 200)}")
    return p.stdout


def docker(argv: Sequence[str], env: Mapping[str, str]) -> subprocess.Popen:
    """Starts one of the docker commands that save or end the main database, with its output for us. In a
    session of its own: Ctrl-C reaches `dev-env`, which reads what it has printed before it ends it."""
    return subprocess.Popen(list(argv), env=dict(env), cwd="/", stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, errors="replace", start_new_session=True)


def end(p: subprocess.Popen) -> None:
    """Our own child, and all of its session."""
    if p.poll() is None:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        p.wait()


class Handle:
    """One process, whatever becomes of its number: the kernel's handle, taken before `still_it` has
    looked at the process again."""

    def __init__(self, pid: int):
        self.pid, self.fd = pid, os.pidfd_open(pid)  # ProcessLookupError: it has ended

    def __enter__(self) -> Handle:
        return self

    def __exit__(self, *_) -> None:
        os.close(self.fd)

    def send(self, number: int) -> None:
        try:
            signal.pidfd_send_signal(self.fd, number)
        except ProcessLookupError:
            pass

    def ended(self, limit_s: float) -> bool:
        return bool(select.select([self.fd], [], [], limit_s)[0])
