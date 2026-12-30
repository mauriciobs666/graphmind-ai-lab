"""``ccg.broker.server`` in the simple key mode: the options, the status operation, the shared shutdown limit, the hardened process and the refusal in
an agent's session (docs/plans/simple-hosted-key.md §3.5, §3.6). The processes run in a private home, with stand-ins on 127.0.0.1 only."""
from __future__ import annotations

import inspect
import ipaddress
import json
import os
import pwd
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import pytest

import no_real_model
from broker_helpers import Harness, Upstream, hosted_call, hosted_egress, http_reply, model_call, write_manifest
from ccg.broker import client as client_mod
from ccg.broker import addr, framing, server, simplekey, structured
from ccg.broker.client import BrokerClient
from ccg.broker.server import BrokerServer
from simple_key_helpers import (  # noqa: F401
    CASES, CPG, OWNER, PUBLIC, StandIn, cert, home, messages_reply, private_dir_block, question_body, random_key, real_private_folder_untouched,
    rows, save_key, save_limits, summary_body)

# pytest's fixtures are used by their argument names
# ruff: noqa: F811
LAUNCHER = Path(__file__).resolve().parent / "simple_key_launcher.py"
ENDPOINT = "https://api.anthropic.com:443"
ME = os.getuid()


# ------------------------------------------------------------------ the status operation


def exchanger(key_file, **kw):
    return simplekey.SimpleKeyExchanger(key_path=key_file, environ=OWNER, record_path=key_file.parent / "never", **kw)


def status(hh):
    return hh.broker.handle({"op": "status"})


def test_status_says_whether_a_hosted_call_would_be_sent_and_why_not(tmp_path, home):
    key_file = save_key(home, random_key())
    save_limits(home)
    hh = Harness(tmp_path, hosted_exchanger=exchanger(key_file))
    assert status(hh) == {"ok": True, "hosted": True, "reason": None, "detail": None, "openCalls": 0}
    key_file.chmod(0o644)
    got = status(hh)
    assert (got["hosted"], got["reason"]) == (False, "unsafe-key") and "chmod 600" in got["detail"]
    save_key(home, CASES["test_key"]["prefix"] + "x")
    assert (status(hh)["reason"], status(hh)["detail"][:26]) == ("test-key", "only the test key is saved")
    key_file.unlink()
    assert status(hh)["reason"] == "no-key"
    assert hh.records() == [] and hh.hosted._record._path.exists() is False  # it leaves no trace


def test_status_names_the_cause_of_a_pause_before_the_state_of_the_key(tmp_path, home):
    hh = Harness(tmp_path, hosted_exchanger=exchanger(home / "none", paused=lambda: "hosted use is paused: because"))
    assert status(hh) == {"ok": True, "hosted": False, "reason": "code-changed", "detail": "hosted use is paused: because", "openCalls": 0}


def test_status_without_hosted_use_with_a_key_holder_and_with_a_latched_audit(tmp_path):
    (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir()
    off, holder = Harness(tmp_path / "a", hosted_exchanger=None), Harness(tmp_path / "b")
    assert (status(off)["hosted"], status(off)["reason"]) == (False, "not-enabled")
    assert (status(holder)["hosted"], status(holder)["reason"]) == (True, None)
    holder.audit.latch()
    assert (status(holder)["hosted"], status(holder)["reason"]) == (False, "audit-unwritable")


class Gate:
    """A `structured.exchange` stand-in that waits until it is let go, or fails."""

    def __init__(self, fail=False):
        self.entered, self.go, self.fail = threading.Semaphore(0), threading.Event(), fail

    def __call__(self, *args, **kw):
        self.entered.release()
        self.go.wait(20)
        if self.fail:
            raise RuntimeError
        return structured.Exchange("completed", 200, "application/json", b"{}", 1, 1)


@pytest.fixture
def served(tmp_path):
    started = []

    def start(gate, **kw):
        hh = Harness(tmp_path, exchanger=gate, **kw)
        folder = tmp_path / "s"
        folder.mkdir(mode=0o700)
        srv = BrokerServer(hh.broker, folder / "b.sock", log=hh.logs.append)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        started.append((srv, gate))
        return hh, srv, BrokerClient(str(folder / "b.sock"), timeout=30)

    yield start
    for srv, gate in started:
        gate.go.set()
        srv.shutdown()


def ask_in_threads(client, count):
    grant = client.open_run("answer", "shop", "*")

    def ask():
        try:
            client.request(grant.token, model_call(), {"m": 1})
        except client_mod.BrokerUnavailable:
            pass

    threads = [threading.Thread(target=ask, daemon=True) for _ in range(count)]
    for t in threads:
        t.start()
    return threads


@pytest.mark.parametrize("fail", [False, True])
def test_status_over_the_socket_counts_the_open_calls(served, fail):
    gate = Gate(fail)
    hh, srv, client = served(gate)
    assert client.status() == {"hosted": True, "reason": None, "detail": None, "openCalls": 0}
    threads = ask_in_threads(client, 2)
    for _ in threads:
        assert gate.entered.acquire(timeout=20)
    assert client.status()["openCalls"] == 2
    gate.go.set()
    for t in threads:
        t.join(20)
    assert client.status()["openCalls"] == 0


# ------------------------------------------------------------------ the shutdown limit


def test_the_limit_is_eight_seconds():
    assert server.SHUTDOWN_LIMIT_S == 8


def test_all_open_calls_share_one_limit_and_the_log_counts_those_cut_off(served, monkeypatch):
    monkeypatch.setattr(server, "SHUTDOWN_LIMIT_S", 1.5)
    gate = Gate()
    hh, srv, client = served(gate)
    for _ in ask_in_threads(client, 4):
        assert gate.entered.acquire(timeout=20)
    started = time.monotonic()
    srv.shutdown()
    took = time.monotonic() - started
    assert 1.4 < took < 2.9  # one limit, not one for each call: that would be 6 s
    assert "stopping with 4 open call(s) cut off" in hh.logs


def test_a_stop_without_open_calls_does_not_wait_and_says_nothing(served):
    gate = Gate()
    gate.go.set()
    hh, srv, client = served(gate)
    for t in ask_in_threads(client, 2):
        t.join(20)
    started = time.monotonic()
    srv.shutdown()
    assert time.monotonic() - started < 2 and not any("cut off" in m for m in hh.logs)


def test_a_connection_that_sends_no_question_does_not_hold_a_stop(served):
    """Silent, and half a question; an open call beside them still gets its reply."""
    gate = Gate()
    hh, srv, client = served(gate)
    idle = [socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) for _ in range(2)]
    for conn in idle:
        conn.connect(client.socket_path)
    idle[1].sendall(framing.encode({"op": "status"})[:7])
    grant, replies = client.open_run("answer", "shop", "*"), []
    asker = threading.Thread(target=lambda: replies.append(client.request(grant.token, model_call(), {"m": 1})), daemon=True)
    asker.start()
    assert gate.entered.acquire(timeout=20)
    threading.Timer(1, gate.go.set).start()
    started = time.monotonic()
    srv.shutdown()
    assert 0.5 < time.monotonic() - started < 6  # the call's second, not the limit's 8
    asker.join(20)
    assert replies[0][1].status == 200 and not any("cut off" in m for m in hh.logs)
    wait_for(lambda: not srv._unasked)  # and none is kept
    for conn in idle:
        conn.close()


# ------------------------------------------------------------------ the options


@pytest.mark.parametrize("extra", [["--key-holder-socket", "/h", "--holder-uid", str(ME + 1), "--require-owner-protected"], ["--holder-uid", "5"],
                                   ["--holder-cred", "/c"]])
def test_simple_key_excludes_the_key_holders_options(extra, capsys):
    assert server.main(["--system", "/none", "--simple-key", *extra]) == 64
    assert "--key-holder-socket" in capsys.readouterr().err


def test_the_defaults_of_the_seams_cannot_be_reached_by_an_option():
    known = inspect.signature(server.main).parameters
    assert known["simple_key"].default is None and known["code_check"].default is server.uncommitted_code
    assert known["trusted_uids"].default == {0} and known["check_hosted_entries"].default is True


# ------------------------------------------------------------------ as a process


@pytest.fixture
def box():
    """A private home that the broker's own folder checks accept: no ancestor is writable by others."""
    base = Path.home() / ".cache" / "ccg-simple-key-tests"
    base.mkdir(parents=True, exist_ok=True)
    base.chmod(0o700)
    made = Box(Path(tempfile.mkdtemp(dir=base)))
    yield made
    made.close()
    shutil.rmtree(made.root, ignore_errors=True)


class Box:
    def __init__(self, root: Path):
        self.root, self.home, self.started = root, root / "home", []
        self.home.mkdir()
        self.record = self.home / CASES["paths"]["record"]
        self.sock = root / "b" / "s"  # a socket's path has room for about 100 characters
        self.err = root / "stderr"

    def manifest(self, local_port=45678, mode=0o644) -> Path:
        eg = hosted_egress(ENDPOINT, port=local_port, paths=["/v1/messages"])
        no_real_model.assert_argv_off_model_port(["--system", str(path := write_manifest(self.root, repos=(("a", "hosted"),), eg=eg))])
        path.chmod(mode)
        return path

    def command(self, spec):
        return [sys.executable, "-I", str(LAUNCHER), json.dumps({"home": str(self.home), **spec})]

    def start(self, *args, port=0, ca="", manifest=None, env=(), wait=True, **spec):
        argv = ["--system", str(manifest or self.manifest()), "--socket", str(self.sock), *args]
        environ = {"PATH": "/usr/bin:/bin", "CCG_AUDIT_DIR": str(self.root / "audit"), **dict(env)}
        process = subprocess.Popen(self.command({"argv": argv, "port": port, "ca": ca, **spec}), env=environ, cwd=self.root,
                                   stdout=subprocess.DEVNULL, stderr=self.err.open("wb"))
        self.started.append(process)
        deadline = time.monotonic() + 60
        while wait and time.monotonic() < deadline:
            assert process.poll() is None, self.err.read_text()
            if self.sock.exists():
                try:
                    self.client().status()
                    break
                except client_mod.BrokerUnavailable:
                    pass
            time.sleep(0.05)
        return process

    def client(self, timeout=60):
        return BrokerClient(str(self.sock), timeout=timeout)

    def close(self):
        for process in self.started:
            if process.poll() is None:
                process.kill()
                process.wait()

    def ask(self, body, endpoint=ENDPOINT, path="/v1/messages"):
        client = self.client()
        grant = client.open_run("answer", "shop", ["a"])
        return client.request(grant.token, hosted_call(endpoint=endpoint, codebases=["a"], target={"method": "POST", "path": path}), body)


def stop(process) -> int:
    process.send_signal(signal.SIGTERM)
    return process.wait(30)


def test_the_real_private_folder_is_blocked_in_the_child(box):
    done = subprocess.run(box.command({"touch": True}), capture_output=True, text=True, timeout=60)
    assert done.returncode == private_dir_block.CHILD_EXIT == 97 and "real private folder" in done.stderr


def test_the_broker_starts_with_no_key_and_serves_a_local_model(box):
    model = Upstream(http_reply(200, b'{"local": 1}'))
    try:
        process = box.start("--simple-key", manifest=box.manifest(model.port))
        assert box.client().status()["reason"] == "no-key"
        decision, reply = box.ask({"m": 1}, f"http://127.0.0.1:{model.port}", "/v1/chat/completions")
        assert decision.allowed and (reply.status, reply.body) == (200, b'{"local": 1}')
        decision, reply = box.ask(question_body())
        assert reply.status == 499 and json.loads(reply.body)["simpleKeyReason"] == "no-key"
        assert "ccg-broker: hosted call refused: no-key: " in box.err.read_text()
        assert stop(process) == 0 and not box.sock.exists() and not box.record.exists()
    finally:
        model.close()


def test_the_manifests_local_addresses_reach_the_exchanger(box, monkeypatch, capsys):
    """`main` in this process, on a machine that seems to own the provider's public address. The exchanger is told of no such
    interface, so only the manifest's local entry can stop the call."""
    save_key(box.home, random_key())
    save_limits(box.home)
    real = pwd.getpwuid(os.getuid())
    entry = pwd.struct_passwd((*real[:5], str(box.home), real[6]))
    monkeypatch.setattr(simplekey.pwd, "getpwuid", lambda uid: entry)  # in process: the limits are the box's
    monkeypatch.delenv(simplekey.AGENT_SESSION, raising=False)
    monkeypatch.setenv("CCG_AUDIT_DIR", str(box.root / "audit"))
    monkeypatch.setattr(simplekey, "harden", lambda: None)
    monkeypatch.setattr(addr, "read_interfaces", lambda: addr.IfaceData(addresses=(ipaddress.ip_address(PUBLIC),)))
    asked = []

    def ask_once(srv):
        asked.append(srv.broker.hosted_exchanger(ENDPOINT, "POST", "/v1/messages", structured.serialize_body(question_body()), None))

    monkeypatch.setattr(BrokerServer, "serve_forever", ask_once)
    options = {"key_path": box.home / CASES["paths"]["key"], "record_path": box.record, "environ": OWNER, "resolver": lambda name: [PUBLIC],
               "iface": lambda: addr.IfaceData(), "exchanger": lambda *a, **kw: structured.Exchange("completed", 200, None, b"{}", 1, 1)}
    for local, reason in ((f"http://{PUBLIC}:45678", "upstream-error"), ("http://127.0.0.1:45678", "completed")):
        eg = hosted_egress(ENDPOINT, paths=["/v1/messages"])
        eg["local"][0]["endpoint"] = local
        manifest = write_manifest(box.root, repos=(("a", "hosted"),), eg=eg)
        manifest.chmod(0o600)
        assert server.main(["--system", str(manifest), "--socket", str(box.root / reason / "s"), "--simple-key"], simple_key=options, code_check=lambda: None) == 0
        assert asked.pop().close_reason == reason
        assert ("hosted call not sent: forbidden-address" in capsys.readouterr().err) == (reason == "upstream-error")


def files_with(root: Path, text: str) -> list[str]:
    """Every file below that holds the text, or its hexadecimal or base64 form."""
    from llmgateway.keyholder import key_forms
    return sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file() and any(f in p.read_bytes() for f in key_forms(text)))


def test_question_summary_and_failures_are_recorded_and_the_key_is_nowhere_but_in_its_file(box, cert):
    key = random_key()
    save_key(box.home, key)
    save_limits(box.home)
    replies = [http_reply(200, messages_reply()), http_reply(200, messages_reply("s")),
               http_reply(401, json.dumps({"error": {"type": "authentication_error", "message": f"bad key {key}"}}).encode()), lambda conn: conn.close()]
    standin = StandIn(cert, lambda conn: replies[len(standin.requests) - 1](conn))
    try:
        process = box.start("--simple-key", port=standin.port, ca=cert[0])
        assert box.client().status() == {"hosted": True, "reason": None, "detail": None, "openCalls": 0}
        got = [box.ask(body)[1] for body in (question_body(), summary_body(), question_body(), question_body())]
        cmdline = Path(f"/proc/{process.pid}/cmdline").read_bytes()
        assert stop(process) == 0
    finally:
        standin.close()
    assert [g and g.status for g in got] == [200, 200, 401, None] and standin.connections == 4
    assert [(r["component"], r["http_status"], r["cost_nanousd"]) for r in rows(box.record)] == [
        ("ccg", 200, 15000), ("ccg", 200, 15000), ("ccg", 401, None), ("ccg", None, None)]
    assert key.encode() not in cmdline and key.encode() not in b"".join(g.body for g in got if g)
    assert (box.root / "audit" / "egress.jsonl").stat().st_size and b"listening" in box.err.read_bytes()
    assert files_with(box.root, key) == ["home/" + CASES["paths"]["key"]]
    in_repo = lambda text: subprocess.run(["git", "-C", str(CPG.parent), "grep", "-lF", "--untracked", "-e", text],  # noqa: E731
                                          capture_output=True, text=True, timeout=300).stdout.split()
    assert in_repo(key) == [] and "cpg/tests/" + Path(__file__).name in in_repo("and_the_key_is_nowhere_but_in_its_file(")
    (box.root / "audit" / "planted").write_bytes(b"x" + key.encode().hex().encode())
    assert files_with(box.root, key) == ["audit/planted", "home/" + CASES["paths"]["key"]]  # the search finds a copy


def raw_question(box) -> bytes:
    grant = box.client().open_run("answer", "shop", ["a"])
    request = hosted_call(endpoint=ENDPOINT, codebases=["a"], target={"method": "POST", "path": "/v1/messages"})
    return framing.encode({"op": "request", "token": grant.token, "request": request, "body": question_body()})


def send_and_go_away(box, standin):
    """An asker without the front that is gone while its call is open."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as asker:
        asker.connect(str(box.sock))
        asker.sendall(raw_question(box))
        wait_for(lambda: standin.requests)


def wait_for(what, seconds=30):
    deadline = time.monotonic() + seconds
    while not (got := what()):
        assert time.monotonic() < deadline, "waited too long"
        time.sleep(0.02)
    return got


def test_a_call_whose_asker_went_away_is_still_completed_in_the_record(box, cert):
    save_key(box.home, random_key())
    save_limits(box.home)
    go = threading.Event()

    def reply(conn):
        go.wait(30)
        http_reply(200, messages_reply())(conn)

    standin = StandIn(cert, reply)
    try:
        process = box.start("--simple-key", port=standin.port, ca=cert[0])
        send_and_go_away(box, standin)
        assert [r["http_status"] for r in rows(box.record)] == [None] and box.client().status()["openCalls"] == 1
        go.set()
        wait_for(lambda: rows(box.record)[0]["http_status"] == 200)
        assert rows(box.record)[0]["cost_nanousd"] == 15000 and stop(process) == 0
    finally:
        go.set()
        standin.close()


def test_a_stop_during_a_call_ends_within_the_limit_and_leaves_the_call_unknown(box, cert):
    save_key(box.home, random_key())
    save_limits(box.home)
    go = threading.Event()
    standin = StandIn(cert, lambda conn: go.wait(60))
    try:
        process = box.start("--simple-key", port=standin.port, ca=cert[0])
        send_and_go_away(box, standin)
        started = time.monotonic()
        assert stop(process) == 0
        assert 7.5 < time.monotonic() - started < 10  # 8 s for the call; `stop` of the entry point gives the process 10 s
        assert [r["http_status"] for r in rows(box.record)] == [None]
        assert "stopping with 1 open call(s) cut off" in box.err.read_text()
    finally:
        go.set()
        standin.close()


@pytest.mark.parametrize("simple", [True, False])
def test_no_core_file_and_no_other_process_reads_the_memory(box, simple):
    """Without the option nothing changes, which is also the control: the parent may then read its child's memory."""
    process = box.start(*["--simple-key"] * simple)
    proc = Path(f"/proc/{process.pid}")
    core = [line.split()[4:6] for line in (proc / "limits").read_text().splitlines() if line.startswith("Max core file size")]
    assert (proc / "cmdline").stat().st_uid == (0 if simple else ME) and proc.stat().st_uid == ME
    if simple:
        assert core == [["0", "0"]]
        with pytest.raises(PermissionError):
            (proc / "mem").open("rb")
    else:
        (proc / "mem").open("rb").close()
    # what the entry point's `stop` reads stays readable
    assert b"simple_key_launcher.py" in (proc / "cmdline").read_bytes()
    assert f"Uid:\t{ME}\t" in (proc / "status").read_text()


def test_the_manifest_may_be_the_accounts_own_but_not_writable_by_others(box):
    process = box.start("--simple-key", manifest=box.manifest(mode=0o664), wait=False)
    assert process.wait(60) == 69 and "not owner-protected" in box.err.read_text()
    assert not box.sock.exists()
    process = box.start("--simple-key", manifest=box.manifest(mode=0o600))
    assert stop(process) == 0


def test_a_link_to_a_manifest_is_refused_with_simple_key_only(box):
    link = box.root / "link.yaml"
    link.symlink_to(box.manifest())
    process = box.start("--simple-key", manifest=link, wait=False)
    assert process.wait(60) == 69 and "symlink" in box.err.read_text()
    assert stop(box.start(manifest=link)) == 0


# ------------------------------------------------------------------ an agent's session

AGENT_ENV = {"CLAUDE_CODE_CHILD_SESSION": "1"}


@pytest.mark.parametrize("option", ["--simple-key", "--simple", "--si"])
def test_a_direct_start_in_an_agents_session_is_refused_before_the_environment_is_closed(box, option):
    """The product's own entry. Its manifest does not exist, so that no broker could start here whatever this test finds."""
    env = {**server.closed_environment(None), "HOME": str(box.home)}
    argv = ["--system", str(box.root / "none.yaml")]
    run = lambda options, extra: subprocess.run(box.command({"module": True, "argv": argv + options}), env={**env, **extra},  # noqa: E731
                                                capture_output=True, text=True, timeout=60)
    refused = run([option], AGENT_ENV)
    assert refused.returncode == 69 and "agent's session" in refused.stderr and "cpg/infra/ccg-broker.sh start" in refused.stderr
    for near in (run([option], {}), run([], AGENT_ENV)):  # the owner's; and an agent's start without the key
        assert near.returncode in (64, 69) and "none.yaml" in near.stderr and "agent" not in near.stderr


def test_main_itself_refuses_in_an_agents_session(box):
    process = box.start("--simple-key", env=AGENT_ENV, wait=False)
    assert process.wait(60) == 69 and "agent's session" in box.err.read_text() and not box.sock.exists()
    assert stop(box.start(env=AGENT_ENV)) == 0


def test_the_closed_environment_in_which_the_entry_point_starts_the_broker_passes(box):
    assert not server.refused_in_agent_session(["--simple-key"], server.closed_environment(None))
    assert server.refused_in_agent_session(["--simple-key"], AGENT_ENV)
