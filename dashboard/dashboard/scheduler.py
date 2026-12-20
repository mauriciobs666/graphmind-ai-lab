"""Poller: runs each check on its own worker thread, keeps the last result per source.

Plan 3.5: a hung probe never leaves a stale all-clear. On timeout the check's result is
*replaced* by a freshly stamped unreadable one (never carried over), the stuck worker is
abandoned (its late result is discarded) and a check is single-flight: while a previous
worker is still alive the cycle records the timeout without spawning another.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace

from dashboard.model import Check, CheckResult, ReasonClass

log = logging.getLogger("dashboard.scheduler")


class _Worker:
    """One run of one check on its own daemon thread; the outcome stays in `box`."""

    def __init__(self, check: Check, clock: Callable[[], float]) -> None:
        self.check = check
        self._clock = clock
        self.done = threading.Event()
        self.outcome: CheckResult | ReasonClass | None = None
        self.finished_at: float | None = None
        self.thread = threading.Thread(
            target=self._run, name=f"dashboard-check-{check.source}", daemon=True
        )

    def start(self) -> None:
        self.thread.start()

    def is_alive(self) -> bool:
        return self.thread.is_alive()

    def _run(self) -> None:
        try:
            out = self.check.run()
            if isinstance(out, CheckResult):
                self.outcome = out
            else:
                log.error("check %s returned %s, not a CheckResult", self.check.source, type(out))
                self.outcome = "unexpected"
        except Exception:  # raw text goes to the log only, never into the result
            log.exception("check %s raised", self.check.source)
            self.outcome = "unexpected"
        finally:
            self.finished_at = self._clock()
            self.done.set()


class Scheduler:
    """Implements `ResultStore`."""

    def __init__(
        self,
        checks: Sequence[Check],
        cycle_s: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not cycle_s > 0:
            raise ValueError("cycle_s must be positive")
        self._checks = {c.source: c for c in checks}
        self._cycle_s = cycle_s
        self._clock = clock
        self._lock = threading.Lock()
        self._results: dict[str, CheckResult] = {}
        self._workers: dict[str, _Worker] = {}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # ResultStore -------------------------------------------------------------
    def latest(self) -> Mapping[str, CheckResult]:
        with self._lock:
            return dict(self._results)

    def sources(self) -> Mapping[str, Check]:
        return dict(self._checks)

    # one cycle ---------------------------------------------------------------
    def _store(
        self, source: str, outcome: CheckResult | ReasonClass, at: float | None = None
    ) -> None:
        at = self._clock() if at is None else at
        if isinstance(outcome, CheckResult):
            res = replace(outcome, source=source, observed_at=at)
        else:
            res = CheckResult(source, at, (), outcome)
        with self._lock:
            self._results[source] = res

    def run_cycle(self) -> None:
        started: list[tuple[Check, _Worker]] = []
        for source, check in self._checks.items():
            prev = self._workers.get(source)
            if prev is not None and prev.is_alive():
                log.warning("check %s still running from an earlier cycle", source)
                self._store(source, "timeout")
                continue
            worker = _Worker(check, self._clock)
            self._workers[source] = worker
            worker.start()
            started.append((check, worker))
        t0 = time.monotonic()
        for check, worker in started:
            remaining = max(0.0, check.timeout_s - (time.monotonic() - t0))
            if worker.done.wait(remaining) and worker.outcome is not None:
                self._store(check.source, worker.outcome, worker.finished_at)
            else:
                log.warning("check %s timed out after %ss", check.source, check.timeout_s)
                self._store(check.source, "timeout")

    # poller ------------------------------------------------------------------
    def _loop(self) -> None:
        while not self._stop.is_set():
            began = time.monotonic()
            try:
                self.run_cycle()
            except Exception:
                log.exception("poller cycle failed; continuing")
            self._stop.wait(max(0.0, self._cycle_s - (time.monotonic() - began)))

    @property
    def alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self.alive:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="dashboard-poller", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self._cycle_s + 5)
