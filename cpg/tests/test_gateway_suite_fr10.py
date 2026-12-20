"""Plan 5.2, FR-10 suite (AC-6): the hosted token ceilings executed through the real holder, the real service and the real broker.

One real `Holder` (in this process, injected clock, its real Unix socket and SQLite ledger) is called by both callers: a real
service subprocess, and the ccg path (Gateway -> `BrokerTransport` -> a real `Broker` -> a real `HolderClient`). The provider is a
logging HTTPS stand-in whose log is "what reached the provider". Arithmetic follows the holder's rule: a call reserves
`limit + len(body)` before it is sent, and a completed 2xx settles to the reported usage (a fixed 100 tokens here, `U`).
Numbers in the test names follow docs/plans/llm-gateway.md section 5.2 (FR-10 items 1-7). Mutants: in-memory ledger (items 1, 5),
no reservation (items 1, 2), no window (item 4)."""
from __future__ import annotations

import pathlib
import threading
import time

import pytest

import gateway_suite_helpers as H
from gateway_suite_helpers import HolderStack
from holder_harness import anthropic_ok, make_cert
from gwstandin import StandIn as LocalHttp
from gwstandin import write_config
from llmgateway.engine import Gateway
from llmgateway.policy import PolicyRefused
from llmgateway.records import RecordStore
from llmgateway.transport import DirectTransport
from llmgateway.types import Request

U = 100  # tokens a stand-in reply reports (input 60 + output 40)


def usage_reply(_seen):
    return anthropic_ok(60, 40, 0, 0)


@pytest.fixture(scope="module")
def cert(tmp_path_factory):
    return make_cert(tmp_path_factory.mktemp("tls"))


@pytest.fixture
def make(tmp_path, cert):
    made = []

    def build(**kw):
        s = HolderStack(tmp_path / f"h{len(made)}", cert, **kw)
        s.standin.responder = usage_reply
        made.append(s)
        return s

    yield build
    for s in made:
        s.close()


def calibrate(s: HolderStack) -> tuple[int, int]:
    """One call from each caller under the generous `eval-*` bound: the reservation each path makes (`limit + len(body)`)."""
    assert s.outcome_via_broker("eval-cal-b") == "ok" and s.outcome_via_service("eval-cal-s") == "ok"
    rb = 64 + len(s.standin.seen[-2].body)       # the ccg call site's max_tokens is 64
    rs = 100 + len(s.standin.seen[-1].body)      # the service call site's max_tokens is 100
    assert s.ledger.run_total("eval-cal-b") == s.ledger.run_total("eval-cal-s") == U
    assert 0 < abs(rb - rs) < U <= min(rb, rs)   # the arithmetic below needs both
    return rb, rs


def bounded(run: str, tokens: int) -> list[dict]:
    return [{"match": run, "max_tokens": tokens}, {"match": "eval-*", "max_tokens": 1_000_000}]


# ---------------------------------------------------------------- (1) a bound N: both callers accumulate on one ledger


def test_item1_service_and_broker_calls_accumulate_and_the_call_whose_reservation_exceeds_is_refused_unsent(make):
    s = make()
    rb, rs = calibrate(s)
    n = 2 * U + max(rb, rs)                       # calls 1-3 fit under any order of the two paths; the 4th cannot
    s.configure(run_bounds=bounded("acc-*", n))
    sent_before = s.sent
    got = [s.outcome_via_broker("acc-1"), s.outcome_via_service("acc-1"), s.outcome_via_broker("acc-1"),
           s.outcome_via_service("acc-1"), s.outcome_via_broker("acc-1")]
    assert got == ["ok", "ok", "ok", "run_bound_reached", "run_bound_reached"]
    assert s.sent - sent_before == 3                                   # the refused calls never reached the provider
    assert s.ledger.run_total("acc-1") == 3 * U <= n                   # settled usage, the ledger's own total


# ---------------------------------------------------------------- (2) eight concurrent calls near the bound


def test_item2_eight_concurrent_calls_from_both_callers_near_the_bound_settle_to_at_most_n(make):
    s = make()
    rb, rs = calibrate(s)
    rmax, rmin = max(rb, rs), min(rb, rs)
    n = 3 * rmax
    s.configure(run_bounds=bounded("acc-*", n))
    s.standin.responder = lambda seen: (time.sleep(0.4), anthropic_ok(60, 40, 0, 0))[1]   # reservations overlap
    sent_before, out, barrier = s.sent, [], threading.Barrier(8)

    def go(i):
        barrier.wait()
        out.append(s.outcome_via_broker("acc-2") if i % 2 else s.outcome_via_service("acc-2"))

    threads = [threading.Thread(target=go, args=(i,)) for i in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    ok = out.count("ok")
    assert n // rmax <= ok <= n // rmin < 8                            # admission is by reservation, not by settled total
    assert sorted(set(out) - {"ok"}) == ["run_bound_reached"] and len(out) == 8
    assert s.sent - sent_before == ok
    assert s.ledger.run_total("acc-2") == ok * U <= n


# ---------------------------------------------------------------- (3) no run id, a fresh id per call, straight at both sockets


def test_item3_a_missing_run_id_is_refused_from_both_callers_and_a_fresh_id_per_call_is_refused_unmatched(make):
    s = make()                                                          # unmatched = refuse
    base = s.sent
    assert s.outcome_via_broker(None) == s.outcome_via_service(None) == "run_id_missing"
    assert {s.outcome_via_broker(f"fresh-{i}") for i in range(5)} == {s.outcome_via_service(f"fresh-{i}") for i in range(5)} == {"run_unmatched"}
    assert s.sent == base


def test_item3_under_cap_a_fresh_id_per_call_and_a_missing_id_share_one_bucket_across_both_callers(make):
    s = make()
    rb, rs = calibrate(s)
    s.configure(holder={"unmatched": "cap", "default_bound": 2 * U + max(rb, rs)}, run_bounds=[{"match": "eval-*", "max_tokens": 1_000_000}])
    got = [s.outcome_via_broker("fresh-1"), s.outcome_via_service("fresh-2"), s.outcome_via_broker(None),
           s.outcome_via_service("fresh-4"), s.outcome_via_broker("fresh-5")]
    assert got == ["ok", "ok", "ok", "run_bound_reached", "run_bound_reached"]
    assert s.ledger.run_total("fresh-1") == 0                           # the bucket, not the ids, is what is counted


# ---------------------------------------------------------------- (4) 100 fresh eval-N ids stop at the window ceiling


def test_item4_100_fresh_run_ids_stop_at_the_window_ceiling_which_rolls_off_after_window_seconds(make):
    s = make(with_service=False)
    assert s.outcome_via_broker("eval-cal") == "ok"
    rb = 64 + len(s.standin.seen[-1].body)
    base = s.ledger.window_total(3600)
    assert base == U
    s.configure(holder={"window_max_tokens": base + 20 * U + rb, "window_max_released": 1000})
    out = [s.outcome_via_broker(f"eval-{n}") for n in range(100)]
    assert out.count("ok") == 21 and set(out[21:]) == {"window_ceiling_reached"}
    assert s.ledger.window_total(3600) == base + 21 * U
    assert s.sent == 1 + 21
    s.clock.offset += 3601                                              # the injected clock: everything rolls off
    assert s.ledger.window_total(3600) == 0
    assert s.outcome_via_broker("eval-after") == "ok"


# ---------------------------------------------------------------- (5) the ledger survives a holder restart


def test_item5_the_ledger_survives_a_holder_restart_and_deleting_the_callers_records_changes_nothing(make):
    s = make()
    rb, rs = calibrate(s)
    s.configure(run_bounds=bounded("acc-*", 2 * U + max(rb, rs)))
    assert [s.outcome_via_broker("acc-5"), s.outcome_via_service("acc-5"), s.outcome_via_broker("acc-5")] == ["ok"] * 3
    s.restart_holder()
    s.svc.stop_service()
    deleted = s.ccg.reset_records()                                     # the callers delete their own records
    for f in pathlib.Path(s.svc.state_dir).glob("records.sqlite3*"):
        f.unlink()
        deleted.append(f.name)
    assert deleted.count("records.sqlite3") == 2
    s.svc.start_service()
    assert s.ledger.run_total("acc-5") == 3 * U
    sent = s.sent
    assert s.outcome_via_broker("acc-5") == "run_bound_reached" and s.outcome_via_service("acc-5") == "run_bound_reached"
    assert s.sent == sent


# ---------------------------------------------------------------- (6) release by outcome


def test_item6_repeated_429s_leave_the_window_unchanged_until_the_release_cap_then_refuse_before_send(make):
    s = make(with_service=False, holder={"window_max_released": 3})
    s.standin.responder = lambda seen: (429, {"Content-Type": "application/json"}, b'{"type":"error","error":{"type":"rate_limit_error","message":"slow"}}')
    out = [s.outcome_via_broker("eval-r") for _ in range(4)]
    assert out == ["rate_limit"] * 3 + ["release_cap_reached"]
    assert s.sent == 3 and s.ledger.window_total(3600) == 0 and s.ledger.run_total("eval-r") == 0
    s.clock.offset += 3601                                              # the release count rolls off
    assert s.outcome_via_broker("eval-r") == "rate_limit" and s.sent == 4


@pytest.mark.parametrize("what", ["504", "hang", "2xx without usage"])
def test_item6_a_504_a_hang_or_an_unparseable_2xx_keeps_the_reservation_and_it_recovers_after_the_window(make, what):
    s = make(with_service=False, upstream_timeout=1)
    assert s.outcome_via_broker("eval-cal") == "ok"
    rb = 64 + len(s.standin.seen[-1].body)
    base = s.ledger.window_total(3600)
    s.standin.responder = {
        "504": lambda seen: (504, {"Content-Type": "text/html"}, b"<html>gateway timeout</html>"),
        "hang": lambda seen: (time.sleep(2.5), anthropic_ok())[1],
        "2xx without usage": lambda seen: (200, {"Content-Type": "application/json"}, b'{"content":[]}'),
    }[what]
    s.outcome_via_broker("eval-k")
    sent = s.sent - 1                                                   # every attempt the gateway made (retries included)
    assert sent >= 1 and s.ledger.run_total("eval-k") == sent * rb      # kept at the reservation, once per attempt
    assert s.ledger.window_total(3600) == base + sent * rb
    s.clock.offset += 3601
    assert s.ledger.window_total(3600) == 0                             # recovers after window_seconds


def test_item6_usage_above_the_reservation_is_recorded_as_reported_and_the_next_call_is_refused(make):
    s = make()
    s.standin.responder = lambda seen: anthropic_ok(3000, 2000, 0, 0)
    s.configure(run_bounds=bounded("acc-*", 1000))
    assert s.outcome_via_broker("acc-6") == "ok"
    assert s.ledger.run_total("acc-6") == 5000                          # above both the reservation and the bound: recorded
    sent = s.sent
    assert s.outcome_via_broker("acc-6") == s.outcome_via_service("acc-6") == "run_bound_reached" and s.sent == sent


def test_item6_a_limit_that_becomes_invalid_fails_closed_per_call_and_recovers_when_fixed(make):
    s = make(with_service=False)
    assert s.outcome_via_broker("eval-1") == "ok"
    s.configure(holder={"window_max_tokens": 0})
    sent = s.sent
    # the per-call reload refuses the invalid limit and the holder fails closed; the name `endpoint_unknown` is the holder's, a misleading one for a configuration fault
    assert s.outcome_via_broker("eval-1") == "endpoint_unknown" and s.sent == sent
    s.configure(holder={"window_max_tokens": -5})
    assert s.outcome_via_broker("eval-1") == "endpoint_unknown" and s.sent == sent
    s.configure(holder={"window_max_tokens": 100_000})
    assert s.outcome_via_broker("eval-1") == "ok"


# ---------------------------------------------------------------- (7) local calls are unaffected; the library check refuses a matching local run


def test_item7_local_calls_without_a_run_id_are_unaffected_through_the_service_and_the_broker(make):
    s = make()
    s.configure(run_bounds=bounded("eval-*", 1))                        # a bound no hosted call could meet
    for _ in range(3):
        assert s.svc.client().call("local", s.sh.MSGS).provider == "lm"
        assert s.ccg.call("local", "docs").provider == "lm"
    assert len(s.local.chats) == 3 and s.ccg.sent_local == 3 and s.sent == 0


def test_item7_the_library_check_refuses_a_matching_local_run_and_leaves_other_runs_alone(tmp_path):
    local = LocalHttp()
    try:
        cfg = write_config(tmp_path / "root", f'''
[deployment]
local_endpoints = ["{local.url}"]

[providers.lm]
kind = "lmstudio"
base_url = "{local.url}"
model = "m"

[call_sites.c]
component = "answer.local"
chain = ["lm"]

[[run_bounds]]
match = "eval-*"
max_tokens = 8
''')
        gw = Gateway(cfg, DirectTransport(cfg.get), RecordStore(tmp_path / "state"))
        msgs = ({"role": "user", "content": "hi"},)
        assert gw.call(Request("c", msgs, run_id="eval-1")).hosted is False      # 5 tokens used
        assert gw.call(Request("c", msgs, run_id="eval-1")).hosted is False      # 10 tokens used: at the bound
        sent = len(local.received)
        with pytest.raises(PolicyRefused) as e:
            gw.call(Request("c", msgs, run_id="eval-1"))
        assert e.value.reason == "run_bound_reached" and len(local.received) == sent
        for rid in ("eval-2", "interactive", None):
            assert gw.call(Request("c", msgs, **({} if rid is None else {"run_id": rid}))).provider == "lm"
    finally:
        local.close()
