"""How the main database last ended (plan 3.3), read from its ended container, which stays until the next start.

Exit code 0 alone proves nothing: a shutdown without a save has it too. The log of the last run has to show the
save that belongs to the shutdown. It is never called a loss: whether anything is missing is not known.
"""

from __future__ import annotations

import calendar
import re
import subprocess
import time
from collections.abc import Mapping
from dataclasses import dataclass

from devenv.config import Config
from devenv.identity import Container

MISSING = "ended without `dev-env stop`; writes since its last save may be missing"
UNKNOWN = "how it last ended is not known"
READ_S = 30

# From the main process ("1:M"): a background save is a child's ("71:C").
_MAIN = r"(?m)^\d+:M .*[*#] "
_REQUEST = re.compile(_MAIN + r"User requested shutdown")
_SAVED = re.compile(_MAIN + r"DB saved on disk\r?$")
_READY = re.compile(_MAIN + r".*ready to exit")


@dataclass(frozen=True)
class LastEnd:
    saved: bool
    text: str
    log: str         # the command that shows it

    def __str__(self) -> str:
        return self.text if self.saved else f"{self.text}; its log: {self.log}"


def proves(log: str) -> bool:
    """Whether its last shutdown saved before it was ready to exit. An earlier save proves nothing."""
    requests = list(_REQUEST.finditer(log))
    saved = requests and _SAVED.search(log, requests[-1].end())
    return bool(saved and _READY.search(log, saved.end()))


def read(cfg: Config, env: Mapping[str, str], ended: Container) -> LastEnd:
    at = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(
        calendar.timegm(time.strptime(ended.finished[:19], "%Y-%m-%dT%H:%M:%S"))))
    log = f"docker logs {ended.id[:12]}"
    if ended.code == 0 and proves(_last_run(cfg, env, ended)):
        return LastEnd(True, f"saved when it ended, at {at}", log)
    return LastEnd(False, f"{MISSING} (exit code {ended.code}, at {at})", log)


def kept_file(cfg: Config, ended: Container):
    """Where start_falkordb.sh keeps its log when it replaces the container."""
    return cfg.db_log_dir / f"{ended.finished.replace(':', '')}-{ended.id[:12]}-{ended.code}.log"


def _last_run(cfg: Config, env: Mapping[str, str], ended: Container) -> str:
    """One container can have run several times. "" when it cannot be read."""
    try:
        done = subprocess.run([cfg.docker, "logs", "--since", ended.started, ended.id], env=dict(env), timeout=READ_S,
                              stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return "" if done.returncode else done.stdout.decode(errors="replace")
