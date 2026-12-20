"""`python -m dashboard`: wires config, checks, scheduler, server and watchdog (plan 3.6).

Journal-friendly: every line goes to stderr as `LEVEL logger: message` (journald stamps the
time); a startup refusal prints one `dashboard: refusing to start: <why>` line and exits non-zero
(2 for a refused configuration or registry, 1 when the port cannot be bound).

Wiring facts the reviews pinned: one `Scheduler` per process; the scheduler, the server and the
watchdog all read one clock (`time.monotonic`); the watchdog's `start` is taken before the
scheduler starts, so a slow first cycle never loops restarts.
"""

from __future__ import annotations

import logging
import signal
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence

from dashboard.compose import compose
from dashboard.config import Config, ConfigError, load
from dashboard.registry import RegistryError, build_checks
from dashboard.scheduler import Scheduler
from dashboard.server import DashboardServer, Watchdog

log = logging.getLogger("dashboard")

EXIT_BIND = 1
EXIT_REFUSED = 2


def _refuse(why: str) -> int:
    print(f"dashboard: refusing to start: {why}", file=sys.stderr, flush=True)
    return EXIT_REFUSED


def serve(cfg: Config, *, stop: threading.Event | None = None) -> int:
    """Run until `stop` is set or the process is signalled. Returns the exit status."""
    started = time.monotonic()  # before the scheduler: the watchdog's grace for a first cycle
    clock = time.monotonic
    try:
        checks = build_checks(cfg)
    except (RegistryError, ConfigError) as exc:
        return _refuse(str(exc))
    except Exception as exc:  # noqa: BLE001 - e.g. the pinned wilib check; the cause is in the log
        log.exception("cannot build the checks")
        return _refuse(f"cannot build the checks ({type(exc).__name__}); see the log above")

    scheduler = Scheduler(checks, cfg.cycle_s, clock=clock)
    try:
        server = DashboardServer(
            (cfg.bind, cfg.port),
            scheduler,
            compose,
            allowed_hosts=cfg.allowed_hosts,
            max_connections=cfg.max_connections,
            clock=clock,
        )
    except OSError as exc:
        print(f"dashboard: cannot listen on {cfg.bind}:{cfg.port}: {exc}", file=sys.stderr)
        return EXIT_BIND

    stop = stop or threading.Event()
    watchdog = Watchdog(scheduler, start=started, clock=clock)
    scheduler.start()
    watchdog.start_thread()
    serving = threading.Thread(target=server.serve_forever, name="dashboard-server", daemon=True)
    serving.start()
    log.info(
        "serving on %s:%s with %d checks: %s",
        cfg.bind,
        server.server_address[1],
        len(checks),
        ", ".join(c.source for c in checks),
    )
    try:
        stop.wait()
    finally:
        log.info("stopping")
        watchdog.stop()
        server.shutdown()
        server.server_close()
        scheduler.stop()
    return 0


def main(argv: Sequence[str] | None = None, env: Mapping[str, str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO, stream=sys.stderr, format="%(levelname)s %(name)s: %(message)s"
    )
    if argv:
        print(f"dashboard: takes no arguments (got {list(argv)}); configure with DASHBOARD_*",
              file=sys.stderr)  # fmt: skip
        return EXIT_REFUSED
    try:
        cfg = load(env)
    except ConfigError as exc:
        return _refuse(str(exc))
    stop = threading.Event()
    _stop_on_signals(stop)
    return serve(cfg, stop=stop)


def _stop_on_signals(stop: threading.Event) -> None:
    handler: Callable[[int, object], None] = lambda *_: stop.set()  # noqa: E731
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, handler)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
