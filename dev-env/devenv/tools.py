"""The other programs that `stop` asks: `claude` and `ss`. `run` is the only place that runs one, and
the test runner wraps it."""

from __future__ import annotations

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
