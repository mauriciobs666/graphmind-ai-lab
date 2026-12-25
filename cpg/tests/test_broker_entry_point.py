"""``cpg/infra/ccg-broker.sh start|stop|restart|status`` (docs/plans/simple-hosted-key.md §3.6): each case is run as a process, by the shipped script, in
a repository and a home of its own (``broker_tree.py``). Never the account's real broker, socket or state folder.

Some cases put another program in the broker's place (`Tree.stub`), to have it die, hang or stay silent on demand."""
from __future__ import annotations

import contextlib
import fcntl
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

import no_real_model
from broker_helpers import Upstream, model_call
from broker_tree import CPG, ENV, Done, new_tree, wait_for
from simple_key_helpers import random_key

ME = os.getuid()
SETUP = "not set up: the owner runs `llm-gateway/bin/simple-key setup`."
AGAIN = "run `cpg/infra/ccg-broker.sh start` again"


@pytest.fixture
def make_tree():
    made = []

    def make(**kw):
        made.append(new_tree(**kw))
        return made[-1]

    yield make
    for tree in made:
        tree.close()


@pytest.fixture
def tree(make_tree):
    return make_tree()


def status_field(pid, name) -> str:
    return re.search(rf"(?m)^{name}:\s*(\S+)", Path(f"/proc/{pid}/status").read_text())[1]


def unheard(done) -> bool:
    """Nothing is claimed about a broker that was not heard."""
    return (done["hosted"], done["open"]) == ("unknown", "unknown")


def none_runs(done) -> bool:
    return (done["hosted"], done["open"]) == ("off", "0")


def alive(pid) -> bool:
    return os.path.exists(f"/proc/{pid}") and status_field(pid, "State") != "Z"


# ------------------------------------------------------------------ the plan's figures, and wrong use


def test_the_limits_are_the_plans():
    text = (CPG / "ccg/broker/control.py").read_text()
    assert [re.search(rf"(?m)^{name} = ([0-9.]+)", text)[1] for name in ("LOCK_LIMIT_S", "START_LIMIT_S", "STOP_LIMIT_S")] == ["25.0", "10.0", "10.0"]


@pytest.mark.parametrize("args", [[], ["start", "x"], ["Start"], ["--help"], [""], ["start --simple-key"], ["status", "--system"], ["kill"]])
def test_anything_but_one_verb_is_wrong_use_and_starts_nothing(tree, args):
    for command in ([str(tree.script)], [str(tree.cpg / ".venv/bin/python"), "-I", str(tree.cpg / "ccg/broker/control.py")]):
        done = subprocess.run([*command, *args], env=ENV, capture_output=True, text=True, timeout=120)
        assert (done.returncode, done.stdout) == (64, "") and "usage: ccg-broker.sh start|stop|restart|status" in done.stderr
    assert not tree.state.exists() and not tree.processes()


# ------------------------------------------------------------------ the ordinary life


def test_without_setup_the_broker_runs_with_no_hosted_use_through_all_verbs(tree):
    where = f"socket={tree.sock}"
    first = tree.run("status")
    assert first.code == 3 and first.out.splitlines()[0] == (
        f"state=not-running {where} hosted=off reason=- open=0 cut=0 settings=not-set-up guard=missing")
    assert first.todo == "not running: run `cpg/infra/ccg-broker.sh start`. " + SETUP
    assert not tree.state.exists()  # status makes nothing
    assert tree.run("stop").code == 0 and not tree.state.exists()

    started = tree.run("start")
    line = f"{where} hosted=off reason=not-enabled open=0 cut=0 settings=not-set-up guard=missing\n{SETUP}\n"
    assert (started.code, started.out, started.err) == (0, f"state=started {line}", "")
    pid = tree.listener()
    command = Path(f"/proc/{pid}/cmdline").read_bytes().decode().split("\0")[:-1]
    assert command == [str(tree.cpg / ".venv/bin/python"), "-I", "-m", "ccg.broker.server", "--system", str(tree.cpg / "ccg/system.yaml")]
    assert tree.traced("begin", pid) == [1]  # started right at once: with another environment or without -I it would start itself again
    assert (tree.log.stat().st_mode & 0o777, tree.state.stat().st_mode & 0o777) == (0o600, 0o700)

    again = tree.run("start")
    assert (again.code, again.out) == (0, f"state=already-running {line}") and tree.listener() == pid
    assert (seen := tree.run("status")).code == 0 and seen.out == f"state=running {line}"

    new = tree.run("restart")
    assert (new.code, new.out) == (0, f"state=started {line}") and tree.listener() not in (None, pid) and not alive(pid)

    pid = tree.listener()
    stopped = tree.run("stop")
    assert (stopped.code, stopped.out) == (0, f"state=stopped {where} hosted=off reason=- open=0 cut=0 settings=- guard=-\n")
    assert not alive(pid) and not tree.sock.exists() and not tree.processes()
    stopped = tree.run("stop")
    assert (stopped.code, stopped["state"], stopped.todo) == (0, "not-running", "")
    assert (new := tree.run("restart")).code == 0 and new["state"] == "started"  # there was nothing to stop


def test_with_setup_the_key_decides_whether_hosted_use_is_on_and_none_is_needed_to_start(tree):
    tree.set_up(), tree.install_guard()
    done = tree.run("start")
    assert (done.code, done["hosted"], done["reason"], done["settings"], done["guard"]) == (0, "off", "no-key", "applied", "ok")
    assert done.todo == "no key is saved. The owner saves a key with `llm-gateway/bin/simple-key key`."
    command = Path(f"/proc/{tree.listener()}/cmdline").read_bytes().decode().split("\0")[:-1]
    assert command[2:] == ["-m", "ccg.broker.server", "--system", str(tree.applied), "--simple-key"]

    key = random_key()
    tree.save_key(key)
    assert tree.run("status").out == f"state=running socket={tree.sock} hosted=on reason=- open=0 cut=0 settings=applied guard=ok\n"
    tree.key.chmod(0o644)
    done = tree.run("status")
    assert (done.code, done["hosted"], done["reason"]) == (0, "off", "unsafe-key") and "chmod 600" in done.todo and key not in done.out
    tree.save_key("simple-mode-test-key-" + random_key())
    done = tree.run("start")
    assert (done.code, done["state"], done["reason"]) == (0, "already-running", "test-key") and done.todo.startswith("only the test key is saved. The owner")


def test_settings_that_came_after_the_start_need_a_restart(tree):
    tree.run("start")
    tree.set_up(), tree.install_guard()
    done = tree.run("start")
    assert (done.code, done["reason"], done["settings"]) == (0, "not-enabled", "applied")
    assert done.todo == "the broker was started before the settings were applied: run `cpg/infra/ccg-broker.sh restart`."
    assert tree.run("restart")["reason"] == "no-key"


# ------------------------------------------------------------------ the settings


def test_settings_that_moved_on_are_told_and_the_applied_ones_stay_in_use(tree):
    tree.set_up(), tree.install_guard()
    tree.run("start")
    tracked = tree.cpg / "ccg/system.yaml"
    before = yaml.safe_load(tracked.read_text())

    def with_change(change):
        doc = yaml.safe_load(yaml.safe_dump(before))
        change(doc)
        tracked.write_text(yaml.safe_dump(doc))
        return tree.run("status")

    def tell(done):
        assert done.code == 0 and "ccg settings changed; the owner has not applied them: `llm-gateway/bin/simple-key setup`." in done.todo
        return done["settings"]

    assert tell(with_change(lambda d: d["egress"]["local"][0].update(note="other"))) == "not-applied"
    assert tell(with_change(lambda d: d["repos"][0]["policy"].update(egress="local-only"))) == "not-applied"
    assert tell(with_change(lambda d: d["repos"][0].update(repoId="other"))) == "not-applied"
    assert tell(with_change(lambda d: d["repos"].append({"repoId": "b", "path": "b", "policy": {"egress": "hosted"}}))) == "not-applied"
    done = with_change(lambda d: (d["repos"][0].pop("exclusions"), d.pop("promptBearingMarkdown"), d["repos"][0].update(path="cpg")))
    assert done["settings"] == "applied" and "settings changed" not in done.todo
    tracked.write_text("a: [")
    assert tree.run("status")["settings"] == "unknown"


@pytest.mark.parametrize("make, reason, word", [
    (lambda t: t.set_up(mode=0o664), "settings-unsafe", "group- or other-writable"),
    (lambda t: (t.set_up(), t.applied.rename(t.home / "x"), t.applied.symlink_to(t.home / "x")), "settings-unsafe", "symlink"),
    (lambda t: (t.applied.parent.mkdir(parents=True), t.applied.symlink_to("/nowhere")), "settings-unsafe", "symlink"),
    (lambda t: t.applied.mkdir(parents=True), "settings-unsafe", "not a regular file"),
    (lambda t: (t.set_up(), t.applied.parent.chmod(0o777)), "settings-unsafe", "group- or other-writable"),
    (lambda t: t.set_up("egress: [marker-of-the-owner"), "settings-invalid", "cannot be read as a manifest"),
    (lambda t: t.set_up("schemaVersion: 1\nsystem: s\nrepos: []\negress: marker-of-the-owner\n"), "configuration", "exit code 64"),
], ids=["writable", "link", "dangling", "folder", "open-folder", "no-yaml", "wrong-shape"])
def test_unsafe_or_broken_settings_are_an_error_and_never_a_reason_to_use_the_others(tree, make, reason, word):
    make(tree)
    done = tree.run("start")
    assert (done.code, done["state"], done["hosted"], done["reason"]) == (4, "not-ready", "off", reason) and word in done.todo
    assert "marker-of-the-owner" not in done.out + done.err
    assert "`llm-gateway/bin/simple-key setup`" in done.todo and (str(tree.log) in done.todo) == (reason == "configuration")
    assert tree.listener() is None and not tree.processes()
    done = tree.run("status")
    assert done.code == 3 and done["settings"] == {"settings-unsafe": "unsafe", "settings-invalid": "invalid"}.get(reason, "not-applied")


def test_a_restart_with_unsafe_settings_stops_nothing(tree):
    tree.set_up()
    tree.run("start")
    pid = tree.listener()
    tree.applied.chmod(0o664)
    done = tree.run("restart")
    assert (done.code, done["state"], done["reason"]) == (4, "not-ready", "settings-unsafe") and done.todo.count("Nothing was stopped.") == 1
    assert unheard(done)
    assert tree.listener() == pid
    done = tree.run("start")  # the broker goes on with the settings that it read when they were safe
    assert (done.code, done["state"], done["settings"]) == (0, "already-running", "unsafe") and "group- or other-writable" in done.todo


# ------------------------------------------------------------------ detached, and nothing taken from the caller

PRELOAD = """
#include <fcntl.h>
#include <unistd.h>
__attribute__((constructor)) static void in(void) {
    char b[4096]; int f = open("/proc/self/cmdline", O_RDONLY), n = read(f, b, sizeof b); close(f);
    f = open(MARK, O_WRONLY | O_CREAT | O_APPEND, 0600); write(f, b, n); write(f, "\\n", 1); close(f);
}
"""
PLANTED_MODULE = "import os\nos.write(os.open({mark!r}, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600), {name!r}.encode() + b' ')\nraise ImportError\n"


@pytest.mark.parametrize("set_up", [False, True])
def test_nothing_of_a_hostile_caller_reaches_the_broker(tree, set_up):
    plant, marks = tree.root / "plant", tree.root / "marks"
    plant.mkdir(), marks.mkdir()
    for name in ("json", "yaml", "jsonschema", "ccg", "ctypes", "sitecustomize", "usercustomize"):
        (plant / f"{name}.py").write_text(PLANTED_MODULE.format(mark=str(marks / "module"), name=name))
    for name in ("python", "python3", "bash", "git", "ip", "readlink", "env", "dirname"):
        (plant / name).write_text(f"#!/bin/sh\necho {name} >> {marks}/path\nexit 1\n")
        (plant / name).chmod(0o755)
    (plant / "bash_env").write_text(f"echo x >> {marks}/bash_env\n")
    (tree.root / "p.c").write_text(PRELOAD)
    subprocess.run(["gcc", "-shared", "-fPIC", "-w", f'-DMARK="{marks}/preload"', "-o", plant / "p.so", tree.root / "p.c"], check=True, timeout=120)
    env = {"PYTHONPATH": plant, "LD_PRELOAD": plant / "p.so", "BASH_ENV": plant / "bash_env", "ENV": plant / "bash_env", "PATH": f"{plant}:/usr/bin:/bin",
           "CCG_AUDIT_DIR": tree.root / "audit", "CCG_BROKER_SOCKET": tree.root / "other.sock", "HOME": plant, "PYTHONHOME": plant,
           "PYTHONSTARTUP": plant / "json.py", "PYTHONUSERBASE": plant, "GIT_DIR": plant, "GIT_CONFIG_GLOBAL": plant / "g", "TMPDIR": plant,
           "CLAUDE_CODE_CHILD_SESSION": "1", "HTTPS_PROXY": "http://127.0.0.1:9", "SSL_CERT_FILE": plant / "c", "BASH_FUNC_exec%%": f"() {{ echo f >> {marks}/function; }}",
           "BASH_FUNC_echo%%": f"() {{ command echo f >> {marks}/function; }}", "SHELLOPTS": "noexec", "CDPATH": plant, "IFS": "/"}
    env = {k: str(v) for k, v in env.items()}
    # the plants work where nothing keeps them out
    subprocess.run(["/bin/bash", "-c", ":"], env={k: env[k] for k in ("BASH_ENV",)}, check=True)
    subprocess.run([sys.executable, "-c", "import json"], env={"PYTHONPATH": str(plant)}, capture_output=True)
    subprocess.run(["bash", "-c", "exec x; echo y"], env={k: env[k] for k in env if k.startswith("BASH_FUNC")}, capture_output=True)
    assert sorted(p.name for p in marks.iterdir()) == ["bash_env", "function", "module"]
    for path in marks.iterdir():
        path.unlink()

    if set_up:
        tree.set_up(), tree.save_key(random_key())
    done = tree.run("start", env=env, cwd=plant)
    assert (done.code, done["state"]) == (0, "started"), done
    assert done["reason"] == ("-" if set_up else "not-enabled")  # with the caller's git settings the check of the code would fail
    assert sorted(p.name for p in marks.iterdir()) == ["preload"]  # only in what the caller itself started: the shell and its readlink
    loaded = (marks / "preload").read_bytes()
    assert b"ccg-broker.sh" in loaded and b"control.py" not in loaded and b"ccg.broker.server" not in loaded
    pid = tree.listener()
    if not set_up:  # a hardened process does not show it
        environ = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
        assert sorted(filter(None, environ)) == sorted([b"PATH=/usr/bin:/bin", f"HOME={tree.home}".encode(), b"LANG=C.UTF-8"])
    assert "audit " + str(tree.cpg / ".audit") in tree.log.read_text() and not (tree.root / "audit").exists()
    assert not (tree.root / "other.sock").exists() and tree.run("stop", env=env, cwd=plant)["state"] == "stopped" and not alive(pid)


def unfriendly():
    """What a clean environment does not reset. It runs in the caller, before the script."""
    import resource
    os.umask(0)
    for number in signal.valid_signals() - {signal.SIGKILL, signal.SIGSTOP}:
        with contextlib.suppress(OSError, ValueError):
            signal.signal(number, signal.SIG_IGN)
    signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM, signal.SIGCHLD, signal.SIGINT, signal.SIGUSR1})
    resource.setrlimit(resource.RLIMIT_NOFILE, (40, resource.getrlimit(resource.RLIMIT_NOFILE)[1]))
    resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 22, resource.RLIM_INFINITY))
    resource.setrlimit(resource.RLIMIT_CPU, (300, resource.RLIM_INFINITY))
    resource.setrlimit(resource.RLIMIT_CORE, (resource.getrlimit(resource.RLIMIT_CORE)[1],) * 2)
    resource.setrlimit(resource.RLIMIT_STACK, (1 << 20, resource.getrlimit(resource.RLIMIT_STACK)[1]))


@pytest.mark.parametrize("hostile", [True, False])
def test_signals_mask_limits_descriptors_folder_and_session_are_set_whatever_the_caller_has(tree, hostile):
    ends = os.pipe()
    try:
        secret = (tree.root / "open").open("w")
        fds = (ends[1], secret.fileno())
        done = tree.run("start", cwd=tree.root, **({"preexec_fn": unfriendly, "pass_fds": fds} if hostile else {}))
    finally:
        os.close(ends[1])
    assert done.code == 0
    os.set_blocking(ends[0], False)
    assert os.read(ends[0], 1) == b""  # the other end is closed everywhere, so nobody waits for the broker
    pid = tree.listener()
    wait_for(lambda: status_field(pid, "SigBlk") == "0" * 16, 30)  # all are blocked for an instant whenever the broker starts a thread
    assert status_field(pid, "Umask") == "0077"
    ignored = {n for n in range(1, 65) if int(status_field(pid, "SigIgn"), 16) >> (n - 1) & 1}
    assert ignored == {signal.SIGPIPE, signal.SIGXFSZ}  # Python's own
    limits = {line[:25].strip(): line[25:].split()[:2] for line in Path(f"/proc/{pid}/limits").read_text().splitlines()}
    assert limits["Max core file size"][0] == "0" and limits["Max stack size"][0] == str(8 << 20) and limits["Max open files"][0] == "4096"
    assert limits["Max file size"] == limits["Max cpu time"] == ["unlimited", "unlimited"]
    assert os.readlink(f"/proc/{pid}/cwd") == "/"
    links = {int(p.name): os.readlink(p) for p in Path(f"/proc/{pid}/fd").iterdir()}
    assert links[0] == "/dev/null" and links[1] == links[2] == str(tree.log)
    others = {re.sub(r"\[\d+\]", "", link) for fd, link in links.items() if fd > 2}
    # `trace` is the test's; `launch.lock` is the one descriptor that the broker gets from the entry point
    assert others == {str(tree.trace), str(tree.state / "launch.lock"), str(tree.state / "broker.lock"), str(tree.cpg / ".audit/egress.jsonl"), "socket:"}
    assert list(links.values()).count(str(tree.state / "launch.lock")) == 1
    fields = Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()
    assert int(fields[2]) == int(fields[3]) == pid and fields[4] == "0"  # its own process group and session, no terminal
    assert (tree.state / "control.lock").stat().st_mode & 0o777 == 0o600 and (tree.cpg / ".audit").stat().st_mode & 0o777 == 0o700


def test_the_broker_outlives_the_process_group_and_the_session_that_started_it(tree):
    shell = subprocess.Popen(["/bin/bash", "-c", f"'{tree.script}' start > '{tree.root}/out'; echo done >> '{tree.root}/out'; exec sleep 600"],
                             env=ENV, start_new_session=True)
    wait_for(lambda: (tree.root / "out").exists() and "done" in (tree.root / "out").read_text())
    pid = tree.listener()
    os.killpg(shell.pid, signal.SIGHUP), os.killpg(shell.pid, signal.SIGTERM), os.killpg(shell.pid, signal.SIGKILL)
    assert shell.wait(60) < 0
    assert alive(pid) and tree.run("status")["state"] == "running" and tree.listener() == pid


def test_a_limit_that_cannot_be_lifted_is_an_error_and_not_a_broker_that_ends_later(tree):
    def limited():
        import resource
        resource.setrlimit(resource.RLIMIT_CPU, (500, 500))
    done = tree.run("start", preexec_fn=limited)
    assert (done.code, done["reason"]) == (4, "limits") and "ulimit" in done.todo and not tree.processes() and none_runs(done)


def test_closed_standard_files_are_no_obstacle(tree):
    done = tree.popen("start", stdin=None, stdout=None, stderr=None, preexec_fn=lambda: [os.close(n) for n in range(3)])
    assert done.wait(400) == 0
    pid = tree.listener()
    assert os.readlink(f"/proc/{pid}/fd/0") == "/dev/null" and os.readlink(f"/proc/{pid}/fd/1") == str(tree.log)
    assert str(tree.state / "launch.lock") in [os.readlink(p) for p in Path(f"/proc/{pid}/fd").iterdir()]  # not lost to one of the three


def test_nobody_reading_the_output_changes_nothing(tree):
    read, write = os.pipe()
    os.close(read)
    process = tree.popen("start", stdout=write, stderr=write)
    os.close(write)
    assert process.wait(400) == 0 and tree.run("status").code == 0


def test_the_script_works_through_links_and_from_any_folder(tree):
    (tree.root / "link").symlink_to(tree.script)
    (tree.root / "folder").symlink_to(tree.repo)
    assert tree.run("start", script=tree.root / "link")["state"] == "started"
    command = Path(f"/proc/{tree.listener()}/cmdline").read_bytes().decode().split("\0")
    assert command[0] == str(tree.cpg / ".venv/bin/python") and command[5] == str(tree.cpg / "ccg/system.yaml")
    assert tree.run("status", script="./ccg-broker.sh", cwd=tree.root / "folder/cpg/infra").code == 0
    assert tree.run("stop", script=tree.root / "folder/cpg/infra/ccg-broker.sh")["state"] == "stopped"


def test_a_missing_or_a_borrowed_python_environment_is_told(make_tree, tree):
    venv = tree.cpg / ".venv"
    venv.rename(tree.cpg / "away")
    codes = {verb: tree.run(verb) for verb in ("start", "restart", "stop", "status")}
    assert {verb: done.code for verb, done in codes.items()} == {"start": 4, "restart": 4, "stop": 5, "status": 3}
    assert all(done["reason"] == "no-python" and "cpg/README.md" in done.todo for done in codes.values())
    other = make_tree()
    venv.symlink_to(other.cpg / ".venv")
    done = tree.run("start")
    assert (done.code, done["reason"]) == (4, "no-python") and "another checkout" in done.todo and not other.processes()


@pytest.mark.parametrize("set_up", [False, True])
def test_the_file_modes_of_a_checkout_made_with_umask_002_are_fine(tree, set_up):
    """This machine's umask is 002, so every file of the real tree may be writable by the account's own group."""
    for folder, folders, files in os.walk(tree.repo):
        for name in (".", *folders, *files):
            path = Path(folder, name)
            if not path.is_symlink():
                path.chmod(path.stat().st_mode | 0o020)
    assert tree.script.stat().st_mode & 0o020 and (tree.cpg / "ccg/system.yaml").stat().st_mode & 0o020
    if set_up:
        tree.set_up(), tree.save_key(random_key())
    done = tree.run("start", preexec_fn=lambda: os.umask(0o002) and None)
    assert (done.code, done["hosted"]) == (0, "on" if set_up else "off"), done
    assert (tree.cpg / ".audit").stat().st_mode & 0o777 == 0o700 and tree.state.parent.stat().st_mode & 0o777 == 0o700


# ------------------------------------------------------------------ the state folder


@pytest.mark.parametrize("name", ["folder", "link", "mode"])
def test_a_state_folder_that_is_not_the_brokers_own_is_an_error_and_gets_no_file(tree, name):
    other = tree.root / "other"
    other.mkdir(mode=0o700)
    tree.state.parent.mkdir(parents=True)
    {"folder": lambda: tree.state.write_text(""), "link": lambda: tree.state.symlink_to(other), "mode": lambda: tree.state.mkdir(mode=0o755)}[name]()
    done = tree.run("start")
    assert (done.code, done["reason"]) == (4, "state-folder") and "mode 0700" in done.todo
    assert not list(other.iterdir()) and not tree.processes()


@pytest.mark.parametrize("plant", ["link", "fifo", "second-name", "folder"])
def test_the_log_is_a_plain_file_of_its_own_or_nothing_starts(tree, plant):
    tree.state.mkdir(parents=True, mode=0o700)
    tree.state.parent.chmod(0o700)
    victim = tree.root / "victim"
    victim.write_text("mine")
    {"link": lambda: tree.log.symlink_to(victim), "fifo": lambda: os.mkfifo(tree.log), "second-name": lambda: os.link(victim, tree.log),
     "folder": tree.log.mkdir}[plant]()
    done = tree.run("start")
    assert (done.code, done["reason"]) == (4, "log") and victim.read_text() == "mine" and not tree.processes() and none_runs(done)


def test_an_old_log_is_kept_and_made_private(tree):
    tree.run("start"), tree.run("stop")
    tree.log.write_text("old\n"), tree.log.chmod(0o644)
    tree.run("start")
    assert tree.log.read_text().startswith("old\nccg-broker: listening") and tree.log.stat().st_mode & 0o777 == 0o600


# ------------------------------------------------------------------ two callers at once


def locked_by_another(tree) -> bool:
    try:
        with (tree.state / "control.lock").open() as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    except OSError:
        pass
    return False


def test_two_starts_at_once_give_one_broker_and_the_later_says_that_it_waits(tree):
    tree.stub("while not os.path.exists(state + '/go'): time.sleep(.05)\nserve(listen(), OK)")
    first = tree.popen("start", text=True)
    wait_for(lambda: tree.log.exists() and "stub" in tree.log.read_text())
    second = tree.popen("start", text=True)
    assert second.stderr.readline() == "waiting for another start, stop or restart of the broker, for at most 25 s\n"
    (tree.state / "go").touch()
    out, err = first.communicate(timeout=300)
    assert (first.returncode, out.split()[0], err) == (0, "state=started", "")
    out, err = second.communicate(timeout=300)
    assert (second.returncode, out.split()[0], err) == (0, "state=already-running", "")
    assert tree.log.read_text().count("stub") == 1 and len(tree.processes()) == 1


def test_many_starts_of_the_real_broker_at_once_give_one(tree):
    callers = [tree.popen("start", text=True) for _ in range(4)]
    states = sorted(c.communicate(timeout=400)[0].split()[0] for c in callers)
    assert states == ["state=already-running"] * 3 + ["state=started"] and [c.returncode for c in callers] == [0] * 4
    assert tree.processes() == [tree.listener()]


def test_a_start_during_a_stop_waits_and_starts_a_new_broker(tree):
    tree.stub("signal.signal(signal.SIGTERM, lambda *_: end())\ndef end():\n    while not os.path.exists(state + '/go'): time.sleep(.05)\n"
              "    os.unlink(state + '/broker.sock'), os._exit(0)\nserve(listen(), OK)")
    tree.run("start")
    old = tree.listener()
    stopping = tree.popen("stop", text=True)
    wait_for(lambda: locked_by_another(tree))
    new = tree.popen("start", text=True)
    assert new.stderr.readline().startswith("waiting for another start, stop or restart")
    (tree.state / "go").touch()
    assert stopping.communicate(timeout=300)[0].startswith("state=stopped ") and stopping.returncode == 0
    assert new.communicate(timeout=300)[0].startswith("state=started ") and new.returncode == 0 and tree.listener() != old and not alive(old)


def test_a_lock_that_is_never_let_go_ends_the_wait_and_status_needs_no_lock(make_tree):
    tree = make_tree(limits={"LOCK_LIMIT_S": 2})
    tree.run("start")
    pid = tree.listener()
    with (tree.state / "control.lock").open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for verb, code, state in (("start", 4, "not-ready"), ("restart", 4, "not-ready"), ("stop", 5, "not-stopped")):
            done = tree.run(verb)
            assert (done.code, done["state"], done["reason"]) == (code, state, "busy") and "run the command again" in done.todo and unheard(done)
        assert tree.run("status")["state"] == "running" and tree.listener() == pid
    assert tree.run("stop").code == 0


# ------------------------------------------------------------------ a broker that does not come up


@pytest.mark.parametrize("end, code, reason", [("sys.exit(64)", "64", "configuration"), ("sys.exit(69)", "69", "precondition"), ("sys.exit(0)", "0", "ended"),
                                               ("raise RuntimeError('marker')", "1", "ended"), ("os.kill(os.getpid(), 9)", "-9", "ended")])
def test_a_broker_that_ends_while_starting_is_told_at_once_with_its_log(tree, end, code, reason):
    tree.stub(end)
    began = time.monotonic()
    done = tree.run("start")
    assert time.monotonic() - began < 100  # the limit of this tree is 120 s
    assert (done.code, done["state"], done["reason"]) == (4, "not-ready", reason) and none_runs(done)
    assert f"(exit code {code}): `tail -n 3 {tree.log}` shows the cause." in done.todo and "marker" not in done.out + done.err
    assert not tree.processes()


def test_the_exit_code_is_known_also_when_the_caller_ignores_the_end_of_its_children(tree):
    """While that signal is ignored, a program that failed looks like one that ended well: the broker's, and git's."""
    tree.stub("sys.exit(69)")
    done = tree.run("start", preexec_fn=lambda: signal.signal(signal.SIGCHLD, signal.SIG_IGN) and None)
    assert (done.code, done["reason"]) == (4, "precondition") and "(exit code 69)" in done.todo


def test_a_broker_that_is_too_slow_is_left_alone_and_a_later_start_does_not_launch_a_second(make_tree):
    tree = make_tree(limits={"START_LIMIT_S": 4})
    tree.stub("import fcntl\nlock = open(state + '/broker.lock', 'w')\nfcntl.flock(lock, fcntl.LOCK_EX)\nprint('locked', flush=True)\n"
              "while not os.path.exists(state + '/go'): time.sleep(.05)\nserve(listen(), OK)")
    done = tree.run("start")
    if done["reason"] == "still-starting" and "locked" not in tree.log.read_text():
        wait_for(lambda: "locked" in tree.log.read_text())  # a very slow machine
    assert (done.code, done["state"], done["reason"]) == (4, "not-ready", "still-starting") and AGAIN in done.todo and "within 4 s" in done.todo and unheard(done)
    [pid] = tree.processes()
    done = tree.run("start")
    assert (done.code, done["reason"]) == (4, "still-starting") and tree.processes() == [pid]
    done = tree.run("status")
    assert (done.code, done["state"], done["reason"]) == (3, "not-running", "starting") and unheard(done)
    (tree.state / "go").touch()
    wait_for(tree.listener)
    assert tree.run("start")["state"] == "already-running" and tree.listener() == pid


# Launched, and far from its own lock: the shipped broker, held at the start of its process (`Tree.gate`).


@pytest.mark.parametrize("end", ["caller killed", "limit reached"])
def test_a_launched_broker_is_starting_for_every_verb_until_it_answers(make_tree, end):
    tree = make_tree(limits={"START_LIMIT_S": 2, "STOP_LIMIT_S": 2})
    tree.gate.touch()
    caller = tree.popen("start", text=True)
    [pid] = wait_for(lambda: tree.trace.exists() and [p for p in tree.processes() if tree.traced("held", p)])
    if end == "caller killed":
        caller.kill()
    out, _ = caller.communicate(timeout=300)
    assert end == "caller killed" or (caller.returncode, "reason=still-starting" in out) == (4, True)
    assert not (tree.state / "broker.lock").exists()

    for verb, code, state, reason in (("status", 3, "not-running", "starting"), ("stop", 5, "not-stopped", "no-answer"),
                                      ("restart", 5, "still-stopping", "no-answer"), ("start", 4, "not-ready", "still-starting")):
        done = tree.run(verb)
        assert (done.code, done["state"], done["reason"]) == (code, state, reason) and unheard(done)
        assert f"run `cpg/infra/ccg-broker.sh {verb}` again" in done.todo and tree.processes() == [pid]

    tree.gate.unlink()
    while (done := tree.run("stop")).code != 0:
        assert done.code == 5
    assert not tree.processes()  # 0 only when it is gone


def test_a_start_killed_just_after_the_launch_leaves_a_broker_that_stop_finds(make_tree):
    """At the broker's own speed: whatever stage it has reached, it is stopped."""
    tree = make_tree(limits={"STOP_LIMIT_S": 120})
    caller = tree.popen("start")
    [pid] = wait_for(lambda: [p for p in tree.processes() if b"ccg.broker.server" in Path(f"/proc/{p}/cmdline").read_bytes()])
    caller.kill(), caller.communicate()
    done = tree.run("stop")
    assert (done.code, done["state"]) == (0, "stopped") and not alive(pid) and not tree.processes()


def test_a_broker_that_dies_before_it_answers_leaves_nothing_in_the_way(tree):
    tree.gate.touch()
    caller = tree.popen("start")
    [pid] = wait_for(lambda: tree.trace.exists() and [p for p in tree.processes() if tree.traced("held", p)])
    caller.kill(), caller.communicate()
    os.kill(pid, signal.SIGKILL)
    wait_for(lambda: not tree.processes())
    done = tree.run("status")
    assert (done.code, done["reason"]) == (3, "-") and none_runs(done) and tree.run("stop")["state"] == "not-running"
    tree.gate.unlink()
    assert tree.run("start")["state"] == "started"


def test_a_broker_that_was_started_in_another_way_is_waited_for(make_tree):
    """It has no `launch.lock`, only the broker's own."""
    tree = make_tree(limits={"STOP_LIMIT_S": 2})
    # the launched one ends, because another (here its own child, for the test's sake) holds the lock and answers a little later
    tree.stub("""
import fcntl
if os.fork():
    while not os.path.exists(state + "/locked"): time.sleep(.05)
    sys.exit(69)
for fd in os.listdir("/proc/self/fd"):
    if os.path.exists("/proc/self/fd/" + fd) and os.readlink("/proc/self/fd/" + fd).endswith("launch.lock"): os.close(int(fd))
lock = open(state + "/broker.lock", "w")
fcntl.flock(lock, fcntl.LOCK_EX)
open(state + "/locked", "w").close()
while not os.path.exists(state + "/go"): time.sleep(.05)
serve(listen(), OK)
""")
    starting = tree.popen("start", text=True)
    wait_for(lambda: (tree.state / "locked").exists() and len(tree.processes()) == 2)  # the start and the other broker
    time.sleep(1)  # were the start to give up, it would now
    assert starting.poll() is None
    starting.kill(), starting.communicate()
    done = tree.run("stop")
    assert (done.code, done["state"], done["reason"]) == (5, "not-stopped", "no-answer") and unheard(done)
    assert tree.run("status")["reason"] == "starting"
    later = tree.popen("start", text=True)
    wait_for(lambda: locked_by_another(tree))
    time.sleep(2)  # were it to launch a second one, it would now
    (tree.state / "go").touch()
    assert later.communicate(timeout=300)[0].startswith("state=already-running ") and tree.log.read_text().count("stub") == 1
    assert tree.run("stop")["state"] == "stopped" and not tree.processes()


def test_a_leftover_socket_is_no_broker_and_a_new_one_replaces_it(tree):
    tree.stub("serve(listen(), OK)")
    tree.run("start")
    os.kill(tree.listener(), signal.SIGKILL)
    wait_for(lambda: not tree.processes())
    assert tree.sock.is_socket()
    assert tree.run("status").code == 3 and tree.run("stop")["state"] == "not-running"
    shutil.copy2(CPG / "ccg/broker/server.py", tree.cpg / "ccg/broker/server.py")
    assert tree.run("start")["state"] == "started" and len(tree.processes()) == 1


def test_another_file_in_the_place_of_the_socket_is_told_and_left(tree):
    tree.run("start"), tree.run("stop")
    tree.sock.write_text("mine")
    done = tree.run("start")
    assert (done.code, done["reason"]) == (4, "precondition") and tree.sock.read_text() == "mine"
    assert "is not a socket" in tree.log.read_text()


# ------------------------------------------------------------------ silent, stubborn and foreign


def test_a_broker_that_does_not_answer_is_running_not_ready_and_can_be_stopped(make_tree):
    """So is an older broker, which does not know the question."""
    tree = make_tree(limits={"START_LIMIT_S": 3, "ANSWER_LIMIT_S": 2})
    tree.stub("serve(listen(), OK)")
    wait_for(lambda: tree.run("start").code == 0)
    os.kill(tree.listener(), signal.SIGSTOP)
    done = tree.run("status")
    assert (done.code, done["state"], done["hosted"], done["reason"], done["open"]) == (0, "running", "unknown", "no-answer", "unknown")
    assert "restart" in done.todo
    done = tree.run("start")
    assert (done.code, done["state"], done["reason"]) == (4, "not-ready", "no-answer") and "`cpg/infra/ccg-broker.sh restart`" in done.todo and unheard(done)
    assert len(tree.processes()) == 1
    os.kill(tree.listener(), signal.SIGCONT)
    assert tree.run("stop")["state"] == "stopped"

    tree.stub("serve(listen(), None)")
    assert tree.run("start")["reason"] == "no-answer" and tree.run("status")["reason"] == "no-answer"
    done = tree.run("stop")
    assert (done.code, done["state"], done["open"]) == (0, "stopped", "unknown") and not tree.processes()


def test_a_broker_that_does_not_end_is_never_forced_and_no_second_one_is_started(make_tree):
    tree = make_tree(limits={"STOP_LIMIT_S": 3})
    tree.stub("signal.signal(signal.SIGTERM, lambda *_: print('asked to stop', flush=True))\nserve(listen(), {**OK, 'openCalls': 2})")
    tree.run("start")
    pid = tree.listener()
    done = tree.run("stop")
    assert (done.code, done["state"], done["open"], done["hosted"]) == (5, "still-stopping", "2", "unknown")
    assert re.fullmatch(r"still stopping, [3-9] s waited: run `cpg/infra/ccg-broker.sh stop` again\.", done.todo)
    done = tree.run("restart")
    assert (done.code, done["state"]) == (5, "still-stopping")
    assert done.todo.startswith("the old one is still stopping and no new one was started: run `cpg/infra/ccg-broker.sh start` again.")
    assert tree.processes() == [pid] and tree.log.read_text().count("asked to stop") == 2


FOREIGN = """
import os, signal, socket, sys, time
signal.signal(signal.SIGTERM, lambda *_: open(sys.argv[1] + ".hit", "w"))
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM); s.bind(sys.argv[1]); s.listen(9)
while True:
    c, _ = s.accept(); c.close()
"""


@pytest.mark.parametrize("name", ["x.py", "ccg.broker.server"])
def test_another_program_on_the_socket_is_named_and_never_signalled(tree, name):
    tree.state.mkdir(parents=True, mode=0o700)
    tree.state.parent.chmod(0o700)
    (tree.root / name).write_text(FOREIGN)
    foreign = subprocess.Popen([sys.executable, "-I", str(tree.root / name), str(tree.sock), "-m", "ccg.broker.server"], env=ENV)
    try:
        wait_for(tree.listener)
        for verb, code, state in (("start", 4, "not-ready"), ("restart", 4, "not-ready"), ("stop", 5, "not-stopped"), ("status", 3, "not-running")):
            done = tree.run(verb)
            assert (done.code, done["state"], done["reason"]) == (code, state, "other-program") and f"process {foreign.pid} listens" in done.todo
            assert unheard(done)
        assert foreign.poll() is None and not Path(str(tree.sock) + ".hit").exists() and not tree.processes()
    finally:
        foreign.kill()
        foreign.wait()


# ------------------------------------------------------------------ open calls


def asks(tree) -> bool:
    """Whether the broker answers within a moment."""
    try:
        return tree.call({"op": "status"}, timeout=3)["ok"]
    except (OSError, EOFError):
        return False


def test_open_calls_are_shown_and_those_a_stop_cuts_off_are_counted(make_tree):
    tree = make_tree(limits={"ANSWER_LIMIT_S": 1, "STOP_LIMIT_S": 60})
    server = tree.cpg / "ccg/broker/server.py"
    server.write_text(server.read_text().replace("SHUTDOWN_LIMIT_S = 8 ", "SHUTDOWN_LIMIT_S = 20 "))  # time to look at it on a slow machine
    model = Upstream(lambda conn: time.sleep(300))
    askers = []
    try:
        manifest = tree.cpg / "ccg/system.yaml"
        doc = yaml.safe_load(manifest.read_text())
        doc["egress"]["local"][0]["endpoint"] = f"http://127.0.0.1:{model.port}"
        manifest.write_text(yaml.safe_dump(doc))
        no_real_model.assert_argv_off_model_port(["--system", str(manifest)])
        tree.run("start")
        grant = tree.call({"op": "open_run", "runKind": "answer", "systemId": doc["system"], "codebases": "*", "override": None})["grant"]
        request = model_call(endpoint=f"http://127.0.0.1:{model.port}", codebases=[doc["repos"][0]["repoId"]])
        from ccg.broker import framing
        for _ in range(2):
            askers.append(socket.socket(socket.AF_UNIX, socket.SOCK_STREAM))
            askers[-1].connect(str(tree.sock))
            askers[-1].sendall(framing.encode({"op": "request", "token": grant["token"], "request": request, "body": {"m": 1}}))
        wait_for(lambda: len(model.requests) == 2)
        assert tree.run("status")["open"] == "2" and tree.run("start")["open"] == "2"
        restart = tree.popen("restart", text=True)
        wait_for(lambda: not asks(tree))
        during = tree.run("status")  # a broker that is stopping answers nobody for up to 8 s: that is not "not running"
        assert (during.code, during["state"], during["hosted"], during["reason"], during["open"]) == (0, "running", "unknown", "no-answer", "unknown")
        assert "it may be stopping" in during.todo
        out, err = restart.communicate(timeout=400)
        done = Done(subprocess.CompletedProcess([], restart.returncode, out, err))
        assert (done.code, done["state"], done["open"], done["cut"]) == (0, "started", "0", "2")
        assert done.todo.startswith('calls cut off: 2. A hosted one stays "unknown" in the spending record: `python3 llm-gateway/bin/spend`. ')
        assert (done := tree.run("stop"))["cut"] == "0" and done.todo == ""  # the count is not taken from the stop before
    finally:
        for asker in askers:
            asker.close()
        model.close()


def test_calls_that_end_in_time_are_not_cut_off(tree):
    tree.stub("signal.signal(signal.SIGTERM, lambda *_: os._exit(0))\nserve(listen(), {**OK, 'openCalls': 3})")
    tree.run("start")
    done = tree.run("stop")
    assert (done.code, done["state"], done["open"], done["cut"], done.todo) == (0, "stopped", "3", "0", "")
