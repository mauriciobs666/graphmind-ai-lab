"""The parts of the broker's entry point that a whole run cannot show (docs/plans/simple-hosted-key.md §3.6): each condition of the identity check before
the stop signal, and what counts as a missing guard. Whole runs are in ``test_broker_entry_point.py``."""
from __future__ import annotations

import contextlib
import fcntl
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from ccg.broker import codecheck, control, framing, server
from simple_key_helpers import home  # noqa: F401

# pytest's fixtures are used by their argument names
# ruff: noqa: F811
ME = os.getuid()
SLEEP = "import time; print(1, flush=True); time.sleep(600)"


@pytest.fixture
def process(tmp_path):
    started = []

    def start(*words, name=None):
        """A process whose command line is ``words``, whatever it does."""
        started.append(subprocess.Popen([name or sys.executable, *words], executable=sys.executable, stdout=subprocess.PIPE, cwd=tmp_path,
                                        env={"PATH": "/usr/bin:/bin"}))
        started[-1].stdout.readline()
        return started[-1].pid

    yield start
    for p in started:
        p.kill()
        p.wait()
        p.stdout.close()


@pytest.fixture
def stand_in(tmp_path):
    """The folder of a module that is called as the broker is, and does nothing."""
    (tmp_path / "ccg/broker").mkdir(parents=True)
    (tmp_path / "ccg/broker/server.py").write_text(SLEEP)
    (tmp_path / "ccg/broker/serverx.py").write_text(SLEEP)
    return tmp_path


def test_the_command_line_of_a_broker_and_of_its_near_misses(process, stand_in):
    assert control.is_broker(process("-B", "-m", "ccg.broker.server", "--system", "x"))
    assert control.is_broker(process("-m", "ccg.broker.server"))
    assert not control.is_broker(process("-m", "ccg.broker.serverx"))
    assert not control.is_broker(process("-c", SLEEP, "-m", "ccg.broker.server"))  # an argument of another program
    assert not control.is_broker(process("ccg/broker/server.py", "-m", "ccg.broker.server"))
    assert not control.is_broker(process("-m", "ccg.broker.server", name="grep"))
    assert not control.is_broker(process("ccg/broker/server.py"))
    dead = subprocess.Popen(["/bin/true"])
    dead.wait()
    assert not control.is_broker(dead.pid)


def test_a_handle_is_given_only_for_this_users_broker(process, stand_in, monkeypatch):
    mine, other = process("-m", "ccg.broker.server"), process("-c", SLEEP)
    handle = control._handle_on_broker(mine, ME)
    assert handle is not None
    os.close(handle)
    assert control._handle_on_broker(mine, ME + 1) is None  # another account's
    assert control._handle_on_broker(other, ME) is None
    asked = []
    monkeypatch.setattr(os, "pidfd_open", lambda pid: asked.append(pid))
    assert control._handle_on_broker(0, ME) is None and control._handle_on_broker(-1, ME) is None and asked == []  # 0 would be our own group


def test_a_number_that_was_used_again_is_looked_at_through_the_handle(process, stand_in, monkeypatch):
    """The handle is taken first. Were the command line read first, the process could change in between."""
    mine, order = process("-m", "ccg.broker.server"), []
    real_open, real_is = os.pidfd_open, control.is_broker
    monkeypatch.setattr(os, "pidfd_open", lambda pid: order.append("handle") or real_open(pid))
    monkeypatch.setattr(control, "is_broker", lambda pid: order.append("look") or real_is(pid))
    os.close(control._handle_on_broker(mine, ME))
    assert order == ["handle", "look"]


@pytest.fixture
def listening(tmp_path):
    path = tmp_path / "s"
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.bind(str(path))
    sock.listen(4)
    replies = []

    def serve():
        while True:
            try:
                conn, _ = sock.accept()
            except OSError:
                return
            with conn, contextlib.suppress(EOFError):  # a look at another program asks nothing
                framing.read_frame(conn.recv, 1 << 20)
                conn.sendall(framing.encode(replies[0]))

    threading.Thread(target=serve, daemon=True).start()
    yield path, replies
    sock.shutdown(socket.SHUT_RDWR)
    sock.close()


def test_who_listens_is_read_from_the_socket_and_an_odd_answer_is_none(listening, monkeypatch):
    path, replies = listening
    good = {"ok": True, "hosted": False, "reason": "no-key", "detail": "d", "openCalls": 3}
    replies.append(good)
    seen = control.look(path, 30)
    assert (seen.listening, seen.pid, seen.process, seen.reply, seen.other) == (True, os.getpid(), None, None, True)  # pytest is no broker
    monkeypatch.setattr(control, "is_broker", lambda pid: pid == os.getpid())
    seen = control.look(path, 30)
    assert seen.reply == good and seen.process is not None and not seen.other
    seen.close()
    for odd in ({"ok": False, "error": "x"}, [], {**good, "openCalls": "3"}, {**good, "openCalls": True}, {**good, "hosted": "no"}):
        replies[0] = odd
        seen = control.look(path, 30)
        assert seen.process is not None and seen.reply is None, odd
        seen.close()
    monkeypatch.setattr(control, "_peer", lambda conn: (os.getpid(), ME + 1))
    assert control.look(path, 30).other
    ended = subprocess.Popen(["/bin/true"])
    ended.wait()
    monkeypatch.setattr(control, "_peer", lambda conn: (ended.pid, ME))
    assert control.look(path, 30) == control.Seen()  # it ended between the two looks
    assert control.look(path.parent / "none", 30) == control.Seen()


def test_a_broker_that_ends_instead_of_answering_is_no_longer_there(listening, monkeypatch):
    path, replies = listening
    ending = subprocess.Popen(["/bin/cat"], stdin=subprocess.PIPE)
    monkeypatch.setattr(control, "_peer", lambda conn: (ending.pid, ME))
    monkeypatch.setattr(control, "is_broker", lambda pid: True)
    monkeypatch.setattr(control, "_ask_status", lambda conn: None)
    seen = control.look(path, 30)
    assert seen.listening and seen.process is not None and seen.reply is None  # silent, and still there
    seen.close()
    monkeypatch.setattr(control, "_ask_status", lambda conn: ending.communicate() and None)
    assert control.look(path, 30) == control.Seen()


def test_a_held_lock_is_seen_without_touching_it(tmp_path):
    lock = tmp_path / "lock"
    assert not control._flock_held(lock)
    lock.touch()
    assert not control._flock_held(lock)
    with lock.open() as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        assert control._flock_held(lock)
        before = os.stat(lock)
        assert not control._flock_held(tmp_path) and os.stat(lock) == before
    assert not control._flock_held(lock)


def test_the_launch_lock_is_seen_and_a_start_that_meets_a_look_tries_again(home, monkeypatch):
    places = control.Places()
    places.folder.mkdir(parents=True)
    assert not control._launch_held(places.launch_lock) and not places.launch_lock.exists()  # `status` makes no file
    launched = []
    monkeypatch.setattr(control, "_spawn", lambda _places, fd: launched.append((fd, control._launch_held(places.launch_lock))) or "child")
    starter = control.Control(places, print)
    with open(places.launch_lock, "w") as looker:
        fcntl.flock(looker, fcntl.LOCK_SH)
        assert not control._launch_held(places.launch_lock)  # two that only look do not mislead each other
        assert starter._launch() is None and not launched
    saved = [os.dup(n) for n in (0, 1)]
    try:
        os.close(0), os.close(1)  # as a caller may do: those numbers would be overwritten in the broker
        assert starter._launch() == "child"
    finally:
        for number, copy in enumerate(saved):
            os.dup2(copy, number), os.close(copy)
    assert launched[0][0] > 2 and launched[0][1] is True
    assert not control._launch_held(places.launch_lock)  # here nobody inherited it


def test_the_environment_is_exactly_the_one_that_the_broker_wants(home):
    places = control.Places()
    assert control.broker_environment(places) == server.closed_environment(None) == {"PATH": "/usr/bin:/bin", "HOME": str(home), "LANG": "C.UTF-8"}
    assert not server.reexec_if_needed([], control.broker_environment(places), isolated=1, execve=None)


def test_the_places_are_the_brokers_own(home):
    from simple_key_helpers import CASES
    places = control.Places()
    assert places.socket == home.joinpath(*server.STATE_REL, "broker.sock") and places.broker_lock == places.folder / "broker.lock"
    assert places.applied == (home / CASES["paths"]["key"]).with_name("ccg-system.yaml")
    assert control.STOP_LIMIT_S > server.SHUTDOWN_LIMIT_S and control.LOCK_LIMIT_S > control.START_LIMIT_S + control.STOP_LIMIT_S


# ------------------------------------------------------------------ the guard


@pytest.fixture
def guard(home, monkeypatch):
    """Installed as the gateway installs it."""
    from llmgateway.simplekey_cli import guard_settings_entries
    path = home / ".claude/hooks/hosted_guard.py"
    path.parent.mkdir(parents=True)
    path.write_text("# the guard\n")
    settings = json.loads(json.dumps(guard_settings_entries(path)))
    (home / ".claude/settings.json").write_text(json.dumps(settings))
    then = codecheck.hashlib.sha1(b"blob 12\0# the guard\n").hexdigest()
    monkeypatch.setattr(codecheck, "committed", lambda root, paths, timeout: {control.GUARD_SOURCE: then} if list(paths) == [control.GUARD_SOURCE] else {})
    return path, settings


def state(settings=None):
    places = control.Places()
    if settings is not None:
        places.claude_settings.write_text(json.dumps(settings))
    return control.guard_state(places)


def test_the_guard_as_the_gateway_installs_it_is_ok_beside_the_owners_own_entries(guard):
    path, settings = guard
    assert state() == "ok"
    settings["hooks"]["PreToolUse"].insert(0, {"matcher": "Bash", "hooks": [{"type": "command", "command": "other 'x"}]})
    settings["hooks"]["Stop"] = [{"hooks": [{"type": "command", "command": "bell"}]}]
    settings["model"] = "x"
    assert state(settings) == "ok"


@pytest.mark.parametrize("event, index", [("PreToolUse", 0), ("PreToolUse", 1), ("PreSkillShellCommand", 0)])
def test_each_hook_entry_is_needed_and_must_block_when_it_fails(guard, event, index):
    path, settings = guard

    def broken(change):
        copy = json.loads(json.dumps(settings))
        change(copy["hooks"][event][index])
        return state(copy)

    assert broken(lambda group: group.update(hooks=[])) == "missing"
    assert broken(lambda group: group["hooks"][0].pop("onFailure")) == "missing"
    assert broken(lambda group: group["hooks"][0].update(command=f"/usr/bin/python3 -I {path}.old")) == "missing"
    assert broken(lambda group: group["hooks"][0].update(type="prompt")) == "missing"
    assert broken(lambda group: group.update(matcher="Edit")) == "missing"
    assert broken(lambda group: None) == "ok"


def test_a_matcher_without_the_file_tools_and_hooks_switched_off_count_as_missing(guard):
    path, settings = guard
    settings["hooks"]["PreToolUse"][0]["matcher"] = "Bash"
    assert state(settings) == "missing"
    settings["hooks"]["PreToolUse"][0]["matcher"] = "Read|Edit"
    assert state(settings) == "missing"
    settings["hooks"]["PreToolUse"][0]["matcher"] = "Bash|Read"
    assert state(settings) == "ok" and state({**settings, "disableAllHooks": True}) == "missing"


@pytest.mark.parametrize("text", ["", "[]", "{}", '{"hooks": []}', '{"hooks": {"PreToolUse": {}}}', '{"hooks": {"PreToolUse": [1]}}', "[" * 100000])
def test_settings_without_a_guard_or_with_an_odd_shape_count_as_missing(guard, text, home):
    (home / ".claude/settings.json").write_text(text)
    assert state() == "missing"


def test_the_guards_file_is_looked_at_too(guard, monkeypatch, home):
    path, _ = guard
    path.write_text("# another\n")
    assert state() == "changed"
    path.rename(home / "x")
    assert state() == "missing"
    path.symlink_to(home / "x")
    assert state() == "missing"
    path.unlink(), path.write_text("# the guard\n")
    (home / ".claude/settings.json").unlink()
    assert state() == "missing"


def test_when_git_cannot_say_the_guard_is_unknown(guard, monkeypatch):
    monkeypatch.setattr(codecheck, "committed", lambda *a: (_ for _ in ()).throw(subprocess.CalledProcessError(128, "git")))
    assert state() == "unknown"
    monkeypatch.setattr(codecheck, "committed", lambda *a: {})
    assert state() == "unknown"


def test_a_missing_and_a_changed_guard_name_the_owners_command(guard, home, capfd):
    path, _ = guard
    places = control.Places()
    places.applied.parent.mkdir(parents=True)
    shutil.copy(places.tracked, places.applied)
    places.applied.chmod(0o600)
    os.chmod(home, 0o700)

    def second():
        made = control.Control(places, print)
        made._about = ("applied", "", control.guard_state(places))
        return made.lines("status", control.Outcome(0, "running", {"hosted": True, "openCalls": 0, "reason": None}))[1:]

    assert second() == []
    path.write_text("# another\n")
    assert second() == ["the installed guard of the saved key is not the one of the last commit: the owner runs `llm-gateway/bin/simple-key guard`."]
    path.unlink()
    assert second() == ["the guard of the saved key is not installed: the owner runs `llm-gateway/bin/simple-key guard`."]


# ------------------------------------------------------------------ the output


def test_a_space_or_another_odd_character_never_breaks_the_first_line(home, monkeypatch):
    places = control.Places()
    places.socket = Path("/a b/ç\n/s")
    lines = control.Control(places, print).lines("stop", control.Outcome(0, "stopped", reason="a b\nc", todo="one\ntwo\x1b[0m"))
    assert lines == ["state=stopped socket=/a%20b/%C3%A7%0A/s hosted=off reason=a?b?c open=0 cut=0 settings=- guard=-", "one two?[0m"]


def test_an_audit_file_that_cannot_be_written_needs_a_restart(home):
    made = control.Control(control.Places(), print)
    made._about = ("applied", "", "ok")
    reply = {"hosted": False, "reason": "audit-unwritable", "detail": "x", "openCalls": 0}
    first, second = made.lines("status", control.Outcome(0, "running", reply))
    assert "reason=audit-unwritable" in first and second.endswith("run `cpg/infra/ccg-broker.sh restart`.")
