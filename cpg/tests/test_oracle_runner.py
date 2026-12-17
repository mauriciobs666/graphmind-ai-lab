"""oracle_runner.py guards: the fence is re-asserted before every phase, and port 16390 is never used or removed.
Everything that could reach docker, a socket or a server is faked."""
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval" / "tools"))
import oracle_runner as RN  # noqa: E402

PHASES = ["prep", "session", "entry", "suites", "post"]


def _run_phases(tmp_path, monkeypatch, refuse_at=None):
    events = []

    def fence():
        events.append("fence")
        if events.count("fence") == refuse_at:
            raise RN.OC.FenceRefused("changed under the run")

    monkeypatch.setattr(RN.OC, "check_fence", fence)
    monkeypatch.setattr(RN, "prepare_export", lambda c: None)
    for ph in PHASES:
        monkeypatch.setattr(RN, f"phase_{ph}", lambda *a, ph=ph: events.append(ph) or 0)
    return RN.main(["--external", "--root", str(tmp_path)]), events


def test_fence_is_asserted_up_front_and_again_before_every_phase(tmp_path, monkeypatch):
    assert _run_phases(tmp_path, monkeypatch) == (0, ["fence"] + [e for ph in PHASES for e in ("fence", ph)])


def test_a_refusal_between_phases_exits_3_and_runs_no_later_phase(tmp_path, monkeypatch):
    assert _run_phases(tmp_path, monkeypatch, refuse_at=3) == (3, ["fence", "fence", "prep", "fence"])


def test_throwaway_removal_skips_the_16390_container_only():
    removed = []
    for name in ("ccg-falkordb-tw-16390", "ccg-falkordb-tw-16401"):
        RN.remove_throwaway(name, lambda cmd, **k: removed.append(cmd[-1]))
    assert removed == ["ccg-falkordb-tw-16401"]


def test_own_throwaway_port_is_searched_from_16400_so_16390_is_never_dialled(monkeypatch):
    dialled = []
    free = types.SimpleNamespace(connect_ex=lambda address: dialled.append(address[1]) or 1)
    monkeypatch.setattr(RN.socket, "socket", lambda: free)
    monkeypatch.setattr(RN, "verify_started", lambda *a: None)
    fake = lambda cmd, **k: types.SimpleNamespace(returncode=0, stdout="PONG", stderr="")  # noqa: E731
    assert RN.start_throwaway("r1", fake) == ("ccg-falkordb-tw-16400", 16400)
    assert dialled == [16400]
