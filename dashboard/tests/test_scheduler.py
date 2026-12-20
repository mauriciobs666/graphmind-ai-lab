"""Scheduler: one worker per check, timeouts replace results, the poller never dies silently."""

from __future__ import annotations

import threading
import time

import pytest
from fakes import FakeCheck, finding, result

from dashboard.compose import compose
from dashboard.scheduler import Scheduler


class Clock:
    def __init__(self, t: float = 1000.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


def wait_until(pred, limit=3.0):
    end = time.monotonic() + limit
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.005)
    return False


def hanging(release: threading.Event, started: threading.Event | None = None):
    def run():
        if started:
            started.set()
        release.wait(5)
        return result("x", 0.0, finding("x"))

    return run


def test_run_cycle_stores_each_result_stamped_with_the_scheduler_clock():
    clock = Clock(500.0)
    a = FakeCheck("a", behaviour=lambda: result("a", 1.0, finding("a")))
    b = FakeCheck("b")
    s = Scheduler([a, b], cycle_s=15, clock=clock)
    s.run_cycle()
    latest = s.latest()
    assert set(latest) == {"a", "b"}
    assert latest["a"].observed_at == 500.0  # not the check's own stamp
    assert latest["a"].findings[0].source == "a"
    assert latest["a"].unreadable is None


def test_sources_maps_source_to_check():
    a = FakeCheck("a")
    assert Scheduler([a], cycle_s=15).sources() == {"a": a}


def test_latest_is_empty_before_first_cycle_and_returns_a_copy():
    s = Scheduler([FakeCheck("a")], cycle_s=15)
    assert dict(s.latest()) == {}
    s.run_cycle()
    snap = s.latest()
    try:
        snap["zzz"] = None  # type: ignore[index]
    except TypeError:
        pass
    assert "zzz" not in s.latest()


def test_timed_out_check_is_replaced_by_fresh_unreadable_never_carried_over():
    clock = Clock(100.0)
    release = threading.Event()
    state = {"hang": False}

    def behaviour():
        if state["hang"]:
            return hanging(release)()
        return result("a", 0.0, finding("a"))

    a = FakeCheck("a", timeout_s=0.1, behaviour=behaviour)
    s = Scheduler([a], cycle_s=15, clock=clock)
    s.run_cycle()
    assert s.latest()["a"].findings  # healthy-looking previous result
    state["hang"] = True
    clock.t = 120.0
    s.run_cycle()
    r = s.latest()["a"]
    release.set()
    assert r.unreadable == "timeout"
    assert r.findings == ()
    assert r.observed_at == 120.0  # re-stamped fresh, so it ages normally
    assert r.source == "a"


def test_timed_out_result_is_shown_unreadable_by_compose_not_clear():
    clock = Clock(100.0)
    release = threading.Event()
    a = FakeCheck("a", timeout_s=0.05, behaviour=hanging(release))
    s = Scheduler([a], cycle_s=15, clock=clock)
    s.run_cycle()
    release.set()
    snap = compose(s.latest(), s.sources(), clock())
    h = next(x for x in snap["areas"] if x["id"] == "health")
    assert h["state"] == "unreadable"
    assert "timeout" in h["notices"][0]["text"]


def test_run_cycle_returns_after_about_the_timeout_not_the_hang():
    release = threading.Event()
    a = FakeCheck("a", timeout_s=0.2, behaviour=hanging(release))
    s = Scheduler([a], cycle_s=15)
    t0 = time.monotonic()
    s.run_cycle()
    elapsed = time.monotonic() - t0
    release.set()
    assert 0.15 <= elapsed < 1.5


def test_single_flight_no_second_worker_while_previous_is_stuck():
    release = threading.Event()
    started = threading.Event()
    a = FakeCheck("a", timeout_s=0.05, behaviour=hanging(release, started))
    s = Scheduler([a], cycle_s=15)
    s.run_cycle()
    assert started.is_set() and a.calls == 1
    clock_before = s.latest()["a"].observed_at
    s.run_cycle()
    s.run_cycle()
    assert a.calls == 1  # no new worker spawned
    assert s.latest()["a"].unreadable == "timeout"
    assert s.latest()["a"].observed_at >= clock_before
    release.set()


def test_single_flight_timeout_is_restamped_each_cycle():
    clock = Clock(10.0)
    release = threading.Event()
    a = FakeCheck("a", timeout_s=0.05, behaviour=hanging(release))
    s = Scheduler([a], cycle_s=15, clock=clock)
    s.run_cycle()
    clock.t = 25.0
    s.run_cycle()
    release.set()
    assert s.latest()["a"].observed_at == 25.0


def test_check_runs_again_once_the_stuck_worker_has_finished():
    release = threading.Event()
    a = FakeCheck("a", timeout_s=0.05, behaviour=hanging(release))
    s = Scheduler([a], cycle_s=15)
    s.run_cycle()
    release.set()
    a.behaviour = None
    assert wait_until(lambda: not s._workers["a"].is_alive())  # noqa: SLF001
    s.run_cycle()
    assert a.calls == 2
    assert s.latest()["a"].unreadable is None


def test_late_result_of_an_abandoned_worker_does_not_overwrite_the_timeout():
    release = threading.Event()
    a = FakeCheck("a", timeout_s=0.05, behaviour=hanging(release))
    s = Scheduler([a], cycle_s=15)
    s.run_cycle()
    release.set()
    assert wait_until(lambda: not s._workers["a"].is_alive())  # noqa: SLF001
    assert s.latest()["a"].unreadable == "timeout"


def test_exception_becomes_unexpected_unreadable_naming_the_source_without_raw_text():
    def boom():
        raise RuntimeError("secret /home/x/.docker/config.json")

    clock = Clock(7.0)
    a = FakeCheck("a", behaviour=boom)
    b = FakeCheck("b")
    s = Scheduler([a, b], cycle_s=15, clock=clock)
    s.run_cycle()
    r = s.latest()["a"]
    assert (r.source, r.unreadable, r.findings, r.observed_at) == ("a", "unexpected", (), 7.0)
    assert "secret" not in repr(r)
    assert s.latest()["b"].unreadable is None  # other checks unaffected


def test_non_result_return_value_is_unexpected():
    a = FakeCheck("a", behaviour=lambda: "oops")  # type: ignore[arg-type,return-value]
    s = Scheduler([a], cycle_s=15)
    s.run_cycle()
    assert s.latest()["a"].unreadable == "unexpected"


def test_checks_run_concurrently_one_worker_each():
    def slow():
        time.sleep(0.3)
        return result("x", 0.0)

    checks = [FakeCheck(n, timeout_s=2.0, behaviour=slow) for n in "abcd"]
    s = Scheduler(checks, cycle_s=15)
    t0 = time.monotonic()
    s.run_cycle()
    assert time.monotonic() - t0 < 0.9  # serial would be 1.2 s
    assert all(c.calls == 1 for c in checks)


def test_a_hanging_check_does_not_delay_a_quick_one_beyond_its_own_timeout():
    release = threading.Event()
    slow = FakeCheck("slow", timeout_s=0.3, behaviour=hanging(release))
    quick = FakeCheck("quick")
    s = Scheduler([slow, quick], cycle_s=15)
    s.run_cycle()
    release.set()
    assert s.latest()["quick"].unreadable is None
    assert s.latest()["slow"].unreadable == "timeout"


def test_poller_survives_an_exception_in_a_cycle():
    class Flaky(Scheduler):
        n = 0

        def run_cycle(self):
            Flaky.n += 1
            if Flaky.n == 1:
                raise RuntimeError("cycle blew up")
            super().run_cycle()

    s = Flaky([FakeCheck("a")], cycle_s=0.02)
    s.start()
    try:
        assert wait_until(lambda: "a" in s.latest())
        assert Flaky.n >= 2
        assert s.alive
    finally:
        s.stop()
    assert not s.alive


def test_poller_repeats_cycles():
    a = FakeCheck("a")
    s = Scheduler([a], cycle_s=0.02)
    s.start()
    try:
        assert wait_until(lambda: a.calls >= 3)
    finally:
        s.stop()


def test_dead_poller_yields_stale_not_clear():
    clock = Clock(1000.0)
    a = FakeCheck("a")
    s = Scheduler([a], cycle_s=0.02, clock=clock)
    s.start()
    assert wait_until(lambda: "a" in s.latest())
    s.stop()
    clock.t += 46.0
    snap = compose(s.latest(), s.sources(), clock())
    h = next(x for x in snap["areas"] if x["id"] == "health")
    assert snap["stale"] is True
    assert h["state"] == "unreadable"


def test_start_twice_does_not_spawn_a_second_poller():
    a = FakeCheck("a")
    s = Scheduler([a], cycle_s=0.05)
    s.start()
    s.start()
    try:
        time.sleep(0.12)
        pollers = [t for t in threading.enumerate() if t.name == "dashboard-poller"]
        assert len(pollers) == 1
    finally:
        s.stop()


@pytest.mark.parametrize("cycle_s", [0, -1])
def test_non_positive_cycle_is_refused(cycle_s):
    with pytest.raises(ValueError):
        Scheduler([FakeCheck("a")], cycle_s=cycle_s)


def test_cycle_with_several_hung_checks_returns_in_about_one_timeout():
    release = threading.Event()
    checks = [FakeCheck(n, timeout_s=0.3, behaviour=hanging(release)) for n in "abcde"]
    s = Scheduler(checks, cycle_s=15)
    t0 = time.monotonic()
    s.run_cycle()
    elapsed = time.monotonic() - t0
    release.set()
    assert 0.25 <= elapsed < 0.7  # shared budget; per-check waits would be 1.5 s
    assert {r.unreadable for r in s.latest().values()} == {"timeout"}


def test_workers_are_daemon_threads_so_a_hang_cannot_block_exit():
    release = threading.Event()
    started = threading.Event()
    a = FakeCheck("a", timeout_s=0.05, behaviour=hanging(release, started))
    s = Scheduler([a], cycle_s=15)
    s.run_cycle()
    try:
        worker = [t for t in threading.enumerate() if t.name == "dashboard-check-a"]
        assert worker and worker[0].daemon
    finally:
        release.set()


def test_poller_thread_is_a_daemon():
    s = Scheduler([FakeCheck("a")], cycle_s=0.05)
    s.start()
    try:
        poller = [t for t in threading.enumerate() if t.name == "dashboard-poller"]
        assert poller and poller[0].daemon
    finally:
        s.stop()


def test_stored_source_is_the_checks_even_if_the_result_names_another():
    a = FakeCheck("a", behaviour=lambda: result("somebody-else", 0.0))
    s = Scheduler([a], cycle_s=15)
    s.run_cycle()
    assert s.latest()["a"].source == "a"
    assert "somebody-else" not in s.latest()


def test_observed_at_is_when_the_check_finished_not_when_the_cycle_collected_it():
    clock = Clock(100.0)

    def fast():
        clock.t = 150.0
        return result("fast", 0.0)

    def slow():
        time.sleep(0.15)
        clock.t = 160.0
        return result("slow", 0.0)

    s = Scheduler(
        [
            FakeCheck("slow", timeout_s=2, behaviour=slow),  # collected first
            FakeCheck("fast", timeout_s=2, behaviour=fast),
        ],
        cycle_s=15,
        clock=clock,
    )
    s.run_cycle()
    assert s.latest()["fast"].observed_at == 150.0
    assert s.latest()["slow"].observed_at == 160.0
