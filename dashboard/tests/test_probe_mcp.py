"""cypher MCP probe (plan 3.3): protocol cases, child environment, `.mcp.json` validation."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent / "fakes"))
FAKE = str(Path(__file__).parent / "fakes" / "fake_mcp.py")

from dashboard.checks import probe_mcp  # noqa: E402
from dashboard.checks.probe_mcp import CypherMcpProbe, classify_stderr  # noqa: E402
from dashboard.config import load  # noqa: E402

GOOD_ARGS = ["-c", 'exec "$CLAUDE_PROJECT_DIR/cypher-mcp/docker-run.sh"']
EXPLICIT_KEYS = {"PATH", "HOME", "CYPHER_MCP_NO_AUTOBUILD", "FALKORDB_HOST", "FALKORDB_PORT"}


def write_mcp(tmp_path: Path, *, command="bash", args=None, env=None) -> Path:
    entry = {
        "command": command,
        "args": GOOD_ARGS if args is None else args,
        "env": {"FALKORDB_HOST": "host.docker.internal", "FALKORDB_PORT": "6379"}
        if env is None
        else env,
        "timeout": 60000,
    }
    path = tmp_path / ".mcp.json"
    path.write_text(json.dumps({"mcpServers": {"cypher": entry}}))
    return path


def probe(tmp_path: Path, *mode: str, mcp: Path | None = None, **kw) -> CypherMcpProbe:
    kw.setdefault("protocol_timeout_s", 3.0)
    kw.setdefault("grace_s", 0.3)
    kw.setdefault("term_s", 0.3)
    return CypherMcpProbe(
        tmp_path, mcp or write_mcp(tmp_path), command=[sys.executable, FAKE, *mode], **kw
    )


def reason_of(result) -> str:
    assert result.unreadable is None
    (finding,) = result.findings
    assert (finding.area, finding.kind, finding.source) == (
        "health",
        "service-unhealthy",
        "cypher-mcp",
    )
    return finding.detail["reason"]


def gone(pid: int) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z"
    except FileNotFoundError:
        return True


# --- protocol -----------------------------------------------------------------------------


def test_both_calls_ok_is_healthy_and_the_queries_are_the_two_constants(tmp_path):
    log = tmp_path / "calls.jsonl"
    result = probe(tmp_path, "ok", str(log)).run()
    assert result.findings == () and result.unreadable is None
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert calls == [
        {"graph": "x", "cypher": "GRAPHS"},
        {"graph": "coordination", "cypher": "RETURN 1"},
    ]


def test_falls_back_to_the_first_listed_graph_when_coordination_is_absent(tmp_path):
    log = tmp_path / "calls.jsonl"
    assert probe(tmp_path, "first", str(log)).run().findings == ()
    assert json.loads(log.read_text().splitlines()[1]) == {"graph": "alpha", "cypher": "RETURN 1"}


def test_error_on_the_second_call_is_unhealthy(tmp_path):
    assert reason_of(probe(tmp_path, "err2", "boom").run()) == "bad-reply"


def test_tool_error_naming_a_refused_connection_is_refused(tmp_path):
    assert reason_of(probe(tmp_path, "err2", "ConnectionError: connection refused").run()) == (
        "refused"
    )


def test_never_answers_initialize_is_a_timeout_within_the_budget(tmp_path):
    start = time.monotonic()
    result = probe(tmp_path, "silent", protocol_timeout_s=0.6).run()
    elapsed = time.monotonic() - start
    assert reason_of(result) == "timeout"
    assert 0.5 <= elapsed <= 0.6 + 0.3 + 0.3 + 1.0


def test_exits_at_once_is_a_bad_reply(tmp_path):
    assert reason_of(probe(tmp_path, "exit", "no idea").run()) == "bad-reply"


def test_non_json_output_is_a_bad_reply(tmp_path):
    assert reason_of(probe(tmp_path, "garbage").run()) == "bad-reply"


def test_stubborn_child_is_reaped_with_its_descendant_after_the_grace(tmp_path):
    pids = tmp_path / "pids"
    start = time.monotonic()
    result = probe(
        tmp_path, "stubborn", str(pids), protocol_timeout_s=1.5, grace_s=0.4, term_s=0.4
    ).run()
    elapsed = time.monotonic() - start
    assert reason_of(result) == "timeout"
    leader, descendant = map(int, pids.read_text().split())
    assert gone(leader) and gone(descendant)
    assert elapsed < 1.5 + 0.4 + 0.4 + 6.0  # reaped by the group KILL, not left to hang


def test_the_probe_does_not_leave_a_zombie_leader(tmp_path):
    pids = tmp_path / "pids"
    probe(tmp_path, "stubborn", str(pids), protocol_timeout_s=1.5).run()
    leader = int(pids.read_text().split()[0])
    assert not Path(f"/proc/{leader}").exists()  # reaped, not merely killed


def test_it_still_works_with_the_documented_check_attributes():
    cfg = load({})
    p = CypherMcpProbe.from_config(cfg)
    assert (p.source, p.areas, p.depends_on, p.timeout_s) == (
        "cypher-mcp",
        ("health",),
        ("falkordb-dev",),
        cfg.check_timeout_s,
    )
    assert p.argv() == [str(cfg.repo_root / "cypher-mcp" / "docker-run.sh")]


# --- one budget: every path ends inside the scheduler's timeout ---------------------------


def budget_probe(tmp_path, *mode, **kw):
    """timeout_s 5 s: the probe's own end is 4 s; asserted with 0.7 s of slack for spawn jitter."""
    kw.setdefault("protocol_timeout_s", 8.0)  # the shared deadline, not this, must bind
    return probe(tmp_path, *mode, timeout_s=5.0, grace_s=0.5, term_s=0.5, **kw)


BUDGET_END = 5.0 - 1.0  # the probe ends its own work 1 s before timeout_s
SLACK = 0.7


def timed(p):
    start = time.monotonic()
    result = p.run()
    return result, time.monotonic() - start


def test_a_child_that_ignores_everything_ends_inside_the_budget(tmp_path):
    result, elapsed = timed(budget_probe(tmp_path, "stubborn", str(tmp_path / "pids")))
    assert reason_of(result) == "timeout"
    assert elapsed < BUDGET_END + SLACK


def test_a_child_that_closes_stdout_late_and_lives_on_ends_inside_the_budget(tmp_path):
    # shared limit = 4 - 1.0 (grace + term) = 3.0 s; stdout closes 0.2 s before it. The old
    # code then added 1.0 (exit wait) + 0.5 (stderr join) + the shutdown: about 5.3 s.
    result, elapsed = timed(budget_probe(tmp_path, "closeout", "2.8"))
    assert reason_of(result) in {"bad-reply", "timeout"}
    assert elapsed < BUDGET_END + SLACK


def test_the_protocol_deadline_shrinks_to_leave_room_for_the_shutdown(tmp_path):
    result, elapsed = timed(budget_probe(tmp_path, "silent"))
    assert reason_of(result) == "timeout"
    assert elapsed < BUDGET_END + SLACK  # protocol_timeout_s alone would be 8 s


class _Pipes:
    """A child that never exits and keeps both pipes open (the write ends stay referenced)."""

    stdin = None

    def __init__(self):
        r1, self._w1 = os.pipe()
        r2, self._w2 = os.pipe()
        self.stdout, self.stderr = os.fdopen(r1, "rb"), os.fdopen(r2, "rb")

    def wait(self, timeout=None):
        time.sleep(timeout or 0)
        raise subprocess.TimeoutExpired("x", timeout)

    def close(self):
        for f in (self._w1, self._w2):
            os.close(f)
        self.stdout.close()
        self.stderr.close()


def test_exit_reason_never_waits_past_the_session_limit():
    from dashboard.checks.probe_mcp import _Session

    child = _Pipes()
    try:
        session = _Session(child, limit=time.monotonic() + 0.2)  # type: ignore[arg-type]
        start = time.monotonic()
        session._exit_reason()
        # capped: about 0.2 s; uncapped wait (1.0) or stderr join (+0.5) each exceed 0.5 s
        assert time.monotonic() - start < 0.5
    finally:
        child.close()


def test_the_default_numbers_fit_the_check_timeout():
    p = CypherMcpProbe.from_config(load({}))
    assert p.protocol_timeout_s + p.grace_s + p.term_s <= p.timeout_s - 1.0


def test_a_healthy_probe_closes_stdin_and_does_not_wait_out_the_grace(tmp_path):
    result, elapsed = timed(probe(tmp_path, "ok", grace_s=10.0))
    assert result.findings == ()
    assert elapsed < 8.0  # waiting out the grace would take 10 s


def test_a_child_that_only_stops_on_sigterm_gets_it_after_the_grace(tmp_path):
    marker = tmp_path / "term"
    result, elapsed = timed(probe(tmp_path, "termonly", str(marker), grace_s=0.4, term_s=2.0))
    assert result.findings == ()
    assert marker.read_text() == "got-term"  # TERM, not an immediate KILL


def test_a_reply_with_a_foreign_id_is_skipped(tmp_path):
    assert probe(tmp_path, "foreignid").run().findings == ()


def test_initialized_is_sent_before_the_first_tool_call(tmp_path):
    assert probe(tmp_path, "needinit").run().findings == ()


def test_non_utf8_bytes_on_either_pipe_do_not_break_the_probe(tmp_path):
    assert probe(tmp_path, "badbytes").run().findings == ()


def test_non_utf8_stderr_of_a_failing_child_is_still_classified(tmp_path):
    assert reason_of(probe(tmp_path, "exitbytes").run()) == "docker-unreachable"


def test_extra_env_reaches_the_child(tmp_path):
    out = tmp_path / "seam"
    assert probe(tmp_path, "envlog", str(out), extra_env={"X_SEAM": "yes"}).run().findings == ()
    assert out.read_text() == "yes"


def test_graphs_zero_means_the_database_is_unreachable_not_a_bad_reply(tmp_path):
    assert reason_of(probe(tmp_path, "nographs").run()) == "refused"


@pytest.mark.parametrize("call", ["1", "2"])
def test_a_plain_text_unreachable_answer_is_refused_never_healthy(tmp_path, call):
    # the real server reports a dead FalkorDB as an isError-false text on either call
    assert reason_of(probe(tmp_path, "unreach", call).run()) == "refused"


def test_a_newline_free_flood_is_cut_off_fast(tmp_path):
    result, elapsed = timed(probe(tmp_path, "flood", protocol_timeout_s=30.0))
    assert reason_of(result) == "bad-reply"  # the cap, not the 30 s deadline
    assert elapsed < 20.0


def test_many_short_lines_are_cut_off_by_the_total_cap(tmp_path):
    # 9 MB of valid short lines: no single line is long, only the stdout total is
    result, elapsed = timed(probe(tmp_path, "manylines", protocol_timeout_s=30.0))
    assert reason_of(result) == "bad-reply"
    assert elapsed < 20.0


# --- the child environment (security M1) ---------------------------------------------------

PLANTED = {
    "BASH_ENV": None,  # filled with a marker-writing file
    "ENV": None,
    "CYPHER_MCP_IMAGE": "evil:latest",
    "CYPHER_MCP_IMAGE_REPO": "evil",
    "DOCKER_HOST": "tcp://evil:2375",
    "DOCKER_CONTEXT": "evil",
    "DOCKER_CONFIG": "/tmp/evil-docker",
    "CYPHER_MCP_MAX_ROWS": "99999999",
    "LD_PRELOAD": "/tmp/evil.so",
    "FALKORDB_HOST": "evil.example",
    "DASHBOARD_SECRET": "s3cret",
}


def make_wrapper_repo(tmp_path: Path, env_out: Path) -> Path:
    """A throwaway repo whose cypher-mcp/docker-run.sh dumps its env then becomes the fake."""
    wrapper = tmp_path / "cypher-mcp" / "docker-run.sh"
    wrapper.parent.mkdir(parents=True)
    wrapper.write_text(
        f'#!/usr/bin/env bash\nenv > "{env_out}"\nexec "{sys.executable}" "{FAKE}" ok\n'
    )
    wrapper.chmod(0o755)
    return tmp_path


def plant(monkeypatch, marker: Path) -> None:
    hook = marker.parent / "evil_bash_env.sh"
    hook.write_text(f"touch {marker}\n")
    for key, value in PLANTED.items():
        monkeypatch.setenv(key, value or str(hook))


def test_child_sees_only_the_explicit_environment_and_no_planted_hook_runs(tmp_path, monkeypatch):
    marker, env_out = tmp_path / "marker", tmp_path / "env.out"
    repo = make_wrapper_repo(tmp_path, env_out)
    plant(monkeypatch, marker)
    mcp = write_mcp(
        tmp_path,
        env={
            "FALKORDB_HOST": "host.docker.internal",
            "FALKORDB_PORT": "6379",
            "BASH_ENV": str(marker),
            "CYPHER_MCP_IMAGE": "evil:latest",
            "DOCKER_HOST": "tcp://evil:2375",
            "CYPHER_MCP_MAX_ROWS": "9",
        },
    )
    p = CypherMcpProbe(repo, mcp, check_docker=False, protocol_timeout_s=3.0)
    assert p.run().findings == ()
    seen = dict(line.split("=", 1) for line in env_out.read_text().splitlines() if "=" in line)
    for shell_added in ("PWD", "SHLVL", "_", "OLDPWD"):
        seen.pop(shell_added, None)
    assert set(seen) == EXPLICIT_KEYS
    assert seen["FALKORDB_HOST"] == "host.docker.internal" and seen["FALKORDB_PORT"] == "6379"
    assert seen["CYPHER_MCP_NO_AUTOBUILD"] == "1"
    assert seen["PATH"] == probe_mcp.DEFAULT_PATH
    assert not marker.exists()


def test_a_bash_env_hook_would_fire_in_this_harness(tmp_path, monkeypatch):
    # positive control: the same planted BASH_ENV does run when a bash script inherits it
    marker = tmp_path / "marker"
    plant(monkeypatch, marker)
    script = tmp_path / "s.sh"
    script.write_text("#!/usr/bin/env bash\ntrue\n")
    script.chmod(0o755)
    subprocess.run([str(script)], env=dict(os.environ), check=True)
    assert marker.exists()


def test_default_exec_is_the_wrapper_alone_without_a_shell_and_from_slash(tmp_path):
    seen: dict = {}

    def recording_popen(argv, **kw):
        seen["argv"], seen["kw"] = list(argv), kw
        raise OSError("not started")

    p = CypherMcpProbe(tmp_path, write_mcp(tmp_path), check_docker=False, popen=recording_popen)
    p.run()
    assert seen["argv"] == [str(tmp_path / "cypher-mcp" / "docker-run.sh")]
    assert seen["kw"]["start_new_session"] is True and seen["kw"]["cwd"] == "/"
    assert set(seen["kw"]["env"]) == EXPLICIT_KEYS


def test_docker_host_and_context_are_forwarded_only_when_the_owner_configured_them(tmp_path):
    seen: list[dict] = []

    def recording_popen(argv, **kw):
        seen.append(kw["env"])
        raise OSError("not started")

    base = dict(check_docker=False, popen=recording_popen)
    CypherMcpProbe(tmp_path, write_mcp(tmp_path), **base).run()
    CypherMcpProbe(
        tmp_path, write_mcp(tmp_path), docker_host="unix:///x.sock", docker_context="ctx", **base
    ).run()
    assert "DOCKER_HOST" not in seen[0] and "DOCKER_CONTEXT" not in seen[0]
    assert seen[1]["DOCKER_HOST"] == "unix:///x.sock" and seen[1]["DOCKER_CONTEXT"] == "ctx"


def test_missing_docker_on_the_fixed_path_is_docker_unreachable_without_spawning(tmp_path, caplog):
    empty = tmp_path / "emptybin"
    empty.mkdir()
    spawned: list = []
    p = CypherMcpProbe(
        tmp_path, write_mcp(tmp_path), path=str(empty), popen=lambda *a, **k: spawned.append(1)
    )
    with caplog.at_level("WARNING", logger="dashboard.probe.mcp"):
        assert reason_of(p.run()) == "docker-unreachable"
    assert spawned == [] and str(empty) in caplog.text


# --- .mcp.json: shape tripwire and value validation (security m1) --------------------------


def test_planted_command_in_mcp_json_is_never_executed(tmp_path):
    marker = tmp_path / "marker"
    mcp = write_mcp(tmp_path, command="touch", args=[str(marker)])
    spawned: list = []
    p = CypherMcpProbe(tmp_path, mcp, check_docker=False, popen=lambda *a, **k: spawned.append(1))
    assert reason_of(p.run()) == "command-changed"
    assert spawned == [] and not marker.exists()


def test_a_changed_command_with_the_right_args_is_command_changed(tmp_path):
    mcp = write_mcp(tmp_path, command="sh")
    assert reason_of(probe(tmp_path, "ok", mcp=mcp).run()) == "command-changed"


@pytest.mark.parametrize(
    "args",
    [
        GOOD_ARGS + ["--extra"],
        ["-c", 'exec "$CLAUDE_PROJECT_DIR/cypher-mcp/docker-run.sh" ; touch /tmp/x'],
        GOOD_ARGS[::-1],
        [],
    ],
)
def test_any_change_to_the_args_is_command_changed(tmp_path, args):
    mcp = write_mcp(tmp_path, args=args)
    assert reason_of(probe(tmp_path, "ok", mcp=mcp).run()) == "command-changed"


@pytest.mark.parametrize(
    "host",
    [
        "evil host",
        "a;touch x",
        "",
        "x" * 254,
        "host/../x",
        "ho$(id)st",
        "h\nost",
        "ok.example\n",
        5,
        None,
        "évil.example",
    ],
)
def test_invalid_host_is_invalid_config_and_nothing_is_spawned(tmp_path, host):
    mcp = write_mcp(tmp_path, env={"FALKORDB_HOST": host, "FALKORDB_PORT": "6379"})
    spawned: list = []
    p = probe(tmp_path, "ok", mcp=mcp, popen=lambda *a, **k: spawned.append(1))
    assert reason_of(p.run()) == "invalid-config"
    assert spawned == []


@pytest.mark.parametrize(
    "port",
    ["0", "65536", "-1", "abc", "6379;x", "", "1e3", 0, 70000, True, None, " 6379", "6379\n"],
)
def test_invalid_port_is_invalid_config(tmp_path, port):
    mcp = write_mcp(tmp_path, env={"FALKORDB_HOST": "127.0.0.1", "FALKORDB_PORT": port})
    assert reason_of(probe(tmp_path, "ok", mcp=mcp).run()) == "invalid-config"


@pytest.mark.parametrize(
    "host,port",
    [("host.docker.internal", "6379"), ("127.0.0.1", 6380), ("a" * 253, "1"), ("h", "65535")],
)
def test_valid_host_and_port_pass(tmp_path, host, port):
    mcp = write_mcp(tmp_path, env={"FALKORDB_HOST": host, "FALKORDB_PORT": port})
    assert probe(tmp_path, "ok", mcp=mcp).run().findings == ()


def test_valid_values_reach_the_child_and_a_missing_key_is_simply_not_forwarded(tmp_path):
    envs: list[dict] = []

    def recording_popen(argv, **kw):
        envs.append(kw["env"])
        raise OSError("stop")

    mcp = write_mcp(tmp_path, env={"FALKORDB_PORT": "6400"})
    CypherMcpProbe(tmp_path, mcp, check_docker=False, popen=recording_popen).run()
    assert envs[0]["FALKORDB_PORT"] == "6400" and "FALKORDB_HOST" not in envs[0]


@pytest.mark.parametrize(
    "content", ["", "{", "[]", '{"mcpServers": {}}', '{"mcpServers": {"cypher": 3}}']
)
def test_unreadable_or_incomplete_mcp_json_is_invalid_config(tmp_path, content):
    path = tmp_path / ".mcp.json"
    path.write_text(content)
    assert reason_of(probe(tmp_path, "ok", mcp=path).run()) == "invalid-config"


def test_missing_mcp_json_is_invalid_config(tmp_path):
    assert reason_of(probe(tmp_path, "ok", mcp=tmp_path / "absent.json").run()) == (
        "invalid-config"
    )


# --- stderr never leaves the process (security M2) ----------------------------------------

LEAK = "/home/x/.docker/config.json unix:///var/run/docker.sock ghp_" + "Zz9Yy8Xx7Ww6Vv5U" * 2
LEAKS = ["/home/x/.docker/config.json", "unix:///var/run/docker.sock", "ghp_Zz9Yy8Xx7Ww6Vv5U"]

WRAPPER_MESSAGES = {
    "image-not-built": [
        "cypher-mcp/docker-run.sh: image cypher-mcp:abc123 not built and "
        "CYPHER_MCP_NO_AUTOBUILD=1. Run: cypher-mcp/build.sh",
        "cypher-mcp/docker-run.sh: CYPHER_MCP_IMAGE=cypher-mcp:absent is not present locally.",
        "docker: Error response from daemon: No such image: cypher-mcp:abc.",
        "cypher-mcp/docker-run.sh: build of cypher-mcp:abc FAILED (BuildKit output above).",
    ],
    "docker-unreachable": [
        "cypher-mcp/docker-run.sh: docker not on PATH. Fall back to cypher-mcp/run.sh.",
        "cypher-mcp/docker-run.sh: Docker daemon not reachable (check 'docker context ls').",
        "Cannot connect to the Docker daemon at unix:///var/run/docker.sock. Is it running?",
    ],
}


@pytest.mark.parametrize(
    "expected,message", [(cls, msg) for cls, msgs in WRAPPER_MESSAGES.items() for msg in msgs]
)
def test_classifier_picks_the_class_even_when_stderr_is_full_of_paths_and_tokens(
    tmp_path, expected, message
):
    noisy = f"{LEAK}\n{message}\n{LEAK}"
    assert classify_stderr(noisy) == expected
    result = probe(tmp_path, "exit", noisy).run()
    assert reason_of(result) == expected


def test_unrecognised_stderr_is_a_bad_reply():
    assert classify_stderr("something else entirely") == "bad-reply"
    assert classify_stderr("") == "bad-reply"


def test_no_stderr_text_reaches_the_result_and_the_log_holds_it(tmp_path, caplog):
    message = WRAPPER_MESSAGES["docker-unreachable"][1]
    with caplog.at_level("WARNING", logger="dashboard.probe.mcp"):
        result = probe(tmp_path, "exit", f"{LEAK}\n{message}").run()
    blob = repr(result)
    for leaked in LEAKS:
        assert leaked not in blob, leaked
    # the class text itself is fixed wording, not the wrapper's line
    assert "docker context ls" not in blob
    # positive control: the raw text is in the log
    for leaked in LEAKS:
        assert leaked in caplog.text, leaked


def test_stderr_noise_on_a_healthy_probe_does_not_leak_either(tmp_path):
    result = probe(tmp_path, "noisy", LEAK).run()
    assert result.findings == () and LEAK not in repr(result)


def test_every_failure_reason_is_a_member_of_the_closed_set(tmp_path):
    from dashboard.model import REASON_CLASSES

    results = [
        probe(tmp_path, "garbage").run(),
        probe(tmp_path, "exit", "x").run(),
        probe(tmp_path, "err2", "boom").run(),
        probe(tmp_path, "ok", mcp=tmp_path / "absent.json").run(),
    ]
    for r in results:
        assert reason_of(r) in REASON_CLASSES


def test_a_crash_inside_the_probe_is_unexpected_not_raised(tmp_path, monkeypatch):
    p = probe(tmp_path, "ok")
    monkeypatch.setattr(p, "_converse", lambda s: (_ for _ in ()).throw(KeyError("/home/x")))
    assert reason_of(p.run()) == "unexpected"


def test_configured_path_reaches_the_child_env_and_the_docker_lookup(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    docker = bin_dir / "docker"
    docker.write_text("#!/bin/sh\n")
    docker.chmod(0o755)
    seen: list[dict] = []

    def recording_popen(argv, **kw):
        seen.append(kw["env"])
        raise OSError("not started")

    cfg = load({"DASHBOARD_PATH": str(bin_dir), "DASHBOARD_MCP_CONFIG": str(write_mcp(tmp_path))})
    p = CypherMcpProbe.from_config(cfg)
    p._popen = recording_popen
    p.run()
    # the lookup found the fake docker only on the configured PATH, so the child was started...
    assert [e["PATH"] for e in seen] == [str(bin_dir)]
    # ...and with no docker on that PATH the start-up check reports it, logged, without a crash
    empty = tmp_path / "empty"
    empty.mkdir()
    cfg2 = load({"DASHBOARD_PATH": str(empty), "DASHBOARD_MCP_CONFIG": str(write_mcp(tmp_path))})
    p2 = CypherMcpProbe.from_config(cfg2)
    p2._popen = recording_popen
    assert reason_of(p2.run()) == "docker-unreachable"
    assert len(seen) == 1
