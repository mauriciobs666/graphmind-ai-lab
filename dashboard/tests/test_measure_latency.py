"""The pure parts of `tests/e2e/measure_latency.py` offline, and the whole run as a live test."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent / "e2e"))
import measure_latency as ml  # noqa: E402

from dashboard.model import POLL_S  # noqa: E402


def state(*, question=False, unhealthy=(), notices=False) -> dict:
    waiting = [{"kind": "question", "title": ml.QUESTION, "detail": {}, "source": "coordination"}]
    health = [{"kind": "service-unhealthy", "source": s, "detail": {}} for s in unhealthy]
    return {
        "areas": [
            {"id": "waiting", "findings": waiting if question else [], "notices": []},
            {"id": "execution", "findings": [], "notices": [{"s": 1}] if notices else []},
            {"id": "health", "findings": health, "notices": []},
        ]
    }


def test_the_state_predicates():
    assert ml.has_question(state(question=True)) and not ml.has_question(state())
    assert ml.is_unhealthy(state(unhealthy=["falkordb-dev"]), "falkordb-dev")
    assert not ml.is_unhealthy(state(unhealthy=["falkor-chat"]), "falkordb-dev")
    assert ml.is_complete(state()) and not ml.is_complete(state(notices=True))


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


def test_poll_until_reports_the_elapsed_time_from_t0_and_gives_up_at_the_limit():
    clock = Clock()
    seen = iter([state(), state(), state(question=True)])
    got = ml.poll_until(
        lambda: next(seen), ml.has_question, 90.0, interval_s=2.0, clock=clock, sleep=clock.sleep
    )
    assert got == 14.0  # t0 = 90, third fetch at 104
    clock = Clock()
    assert (
        ml.poll_until(
            lambda: state(), ml.has_question, 100.0, limit_s=10, interval_s=3.0,
            clock=clock, sleep=clock.sleep,
        )  # fmt: skip
        is None
    )


def test_poll_until_survives_an_unreachable_api():
    clock = Clock()
    calls = iter([OSError, OSError, None])

    def fetch():
        if next(calls) is OSError:
            raise OSError("refused")
        return state(question=True)

    assert ml.poll_until(fetch, ml.has_question, 100.0, clock=clock, sleep=clock.sleep) == 2.0


def test_judge_adds_the_page_poll_and_render_and_fails_on_a_miss():
    rows = ml.judge({"fast": 20.0, "edge": 60.0 - POLL_S - 1.0, "slow": 55.0, "never": None})
    assert rows["fast"] == {"api_s": 20.0, "displayed_s": 31.0, "budget_s": 60.0, "pass": True}
    assert rows["edge"]["pass"] is False  # displayed == 60 is not under 60
    assert rows["slow"]["pass"] is False and rows["slow"]["displayed_s"] == 66.0
    assert rows["never"] == {"api_s": None, "displayed_s": None, "budget_s": 60.0, "pass": False}


def test_the_ledger_helper_pauses_a_unit_with_the_probe_question():
    assert ml.QUESTION not in ml.ledger_text(paused=False)
    assert f'"{ml.QUESTION}"' in ml.ledger_text(paused=True)


@pytest.mark.live
def test_the_whole_measurement_runs_and_stays_under_the_budget(tmp_path):
    out = tmp_path / "latency.json"
    assert ml.main(["--out", str(out)]) == 0
    report = json.loads(out.read_text())
    assert len(report["results"]) == 4
    assert all(r["pass"] for r in report["results"].values())
