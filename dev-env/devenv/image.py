"""Fetching the image of the two databases when it is not on this machine (plan 3.2).

The download runs in a unit of its own, so it outlives the `start` that asked for it: that one waits
for it as long as it can, and a later one waits for the same.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping

from devenv import identity, launch, lock, units
from devenv.clock import LOOK_S
from devenv.config import Config


class Missing(RuntimeError):
    """It is not there yet. `later`: its download goes on."""

    def __init__(self, reason: str, later: bool = False):
        super().__init__(reason)
        self.later = later


asked_for = False    # whether this command waits for a download that runs in its unit


def goes_on(cfg: Config, environ: Mapping[str, str]) -> bool:
    """For a command that is interrupted: a download that it waited for does not end with it."""
    return asked_for and running(cfg, launch.kept_environment(environ), cfg.systemctl_limit_s) is not False


def fetch(cfg: Config, environ: Mapping[str, str], image: str, left: Callable[[], float]) -> None:
    """Returns when the image is there; Missing otherwise. `left`: the seconds that it may take."""
    global asked_for
    env = launch.kept_environment(environ)

    def there() -> bool:
        return identity.has_image(cfg, env, max(LOOK_S, left()), image)

    what = launch.image_pull(cfg, environ, image)
    child, tried, refused = None, False, 0
    while not there():
        while (state := running(cfg, env, max(LOOK_S, left()))) or (child and child.poll() is None):
            tried = asked_for = True
            if left() < 1:
                raise Missing("its image is still being downloaded, which goes on in the background", later=True)
            time.sleep(cfg.poll_s)
        if state is None:
            raise Missing("its image is not on this machine, and the user manager does not answer, so nothing "
                          "is downloaded")
        if tried:
            if there():  # it came between the two looks
                return
            said = launch.last_lines(what.log)[-1:] or ["no reason given"]
            raise Missing(f"its image could not be downloaded: {said[0]}")
        if left() < 1:
            raise Missing("its image is not on this machine, and there was no time left to download it", later=True)
        launch.open_log(what.log, f"start downloads {image}")
        if not units.has_manager(env):
            child, tried = launch.detached(launch.without_a_unit(cfg, what)), True
            continue
        asked = launch.in_unit(cfg, what, left())
        if asked.returncode:  # refused because the name is still loaded is no failure: look again
            refused += 1
            if refused == 5:
                said = asked.stderr.strip().splitlines() or [f"exit status {asked.returncode}"]
                raise Missing(f"its image is not on this machine, and systemd-run refused the download: {said[-1]}")
            time.sleep(cfg.poll_s)
        else:
            tried = asked_for = True


def running(cfg: Config, env: Mapping[str, str], limit_s: float) -> bool | None:
    """Whether a download runs; None: systemd does not answer."""
    state = units.state(cfg, env, cfg.unit(launch.IMAGE_PULL), limit_s)
    if state is units.SILENT:
        return None
    return state.alive or lock.is_held(cfg.fallback_lock_file(launch.IMAGE_PULL))


def note(cfg: Config, env: Mapping[str, str], needed: bool) -> list[dict]:
    """For `status`. A failed download is of interest only while a database is `needed`."""
    unit, log = cfg.unit(launch.IMAGE_PULL), cfg.log_file(launch.IMAGE_PULL)
    entry = {"kind": "image-pull", "unit": unit, "log": str(log)}
    if running(cfg, env, cfg.systemctl_limit_s):
        return [entry | {"state": "running", "text": "the image of the databases is being downloaded; "
                         "`dev-env start` waits for it"}]
    ends = units.read_ends(cfg.ends_file(unit))
    if not needed or not ends or ends[-1].result == "success":
        return []
    said = launch.last_lines(log)[-1:] or [f"it ended{ends[-1].how}"]
    return [entry | {"state": "failed", "text": f"the last download of the databases' image failed: {said[0]}; "
                     "`dev-env start` tries it again"}]
