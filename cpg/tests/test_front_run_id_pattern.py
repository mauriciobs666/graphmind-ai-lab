"""The front's private copy of the gateway run-id pattern (``ccg/front/interpret.py``) cannot drift from the broker's (``ccg.broker.policy``), and importing the front
does not load the broker's policy or its outbound-exchange module into the front process.

This file sits outside the scanned scope of ``test_no_network.py``, so it may import the broker: the copy exists so the front never does.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from ccg.broker import policy
from ccg.front import interpret

CPG = Path(__file__).resolve().parent.parent


def test_the_fronts_copy_is_the_brokers_pattern_with_the_same_flags():
    assert interpret.GATEWAY_RUN_ID_RE.pattern == policy.GATEWAY_RUN_ID_RE.pattern
    assert interpret.GATEWAY_RUN_ID_RE.flags == policy.GATEWAY_RUN_ID_RE.flags


@pytest.mark.parametrize("value,accepted", [
    ("a", True), ("A9", True), ("0run", True), ("a" * 127, True), ("a" * 128, True), ("a" * 129, False),
    ("a.b_c:d-e", True), ("run-1", True),
    (".a", False), (":a", False), ("-a", False), ("_a", False), ("", False),
    ("a b", False), ("a/b", False), ("a\n", False), ("\u0661a", False), ("a\u0661", False),
])
def test_both_patterns_agree_on_each_boundary_probe(value, accepted):
    assert bool(interpret.GATEWAY_RUN_ID_RE.fullmatch(value)) is accepted
    assert bool(policy.GATEWAY_RUN_ID_RE.fullmatch(value)) is accepted


def test_importing_the_front_interpreter_leaves_the_broker_policy_and_exchange_out_of_the_process():
    code = (f"import sys; sys.path.insert(0, {str(CPG)!r}); import ccg.front.interpret; "
            "print(sorted(m for m in ('ccg.broker.policy', 'ccg.broker.structured') if m in sys.modules))")
    out = subprocess.run([sys.executable, "-I", "-c", code], cwd=CPG, capture_output=True, text=True, timeout=60,
                         env={"PATH": "/usr/bin:/bin"})
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "[]"
