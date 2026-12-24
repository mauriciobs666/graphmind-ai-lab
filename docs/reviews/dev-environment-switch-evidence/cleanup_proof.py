#!/usr/bin/python3 -I
"""Shows that the other proofs clean up when they fail or are ended by signals.

  cleanup_proof.py [--out FILE]

Each row first shows that there was something to clean up. The control runs a copy of the scripts
without the protections of `throwaway.py`, sees that it leaves something, and removes that.
Exit: 0 every row held, 1 one did not.
"""

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.realpath(__file__))
sys.dont_write_bytecode = True
sys.path.insert(0, HERE)
import throwaway as t  # noqa: E402

OUT, FAILED = None, []


def row(name, ok, **facts):
    if not ok:
        FAILED.append(name)
    line = json.dumps({"row": name, "ok": bool(ok), **facts})
    print(line, flush=True)
    if OUT:
        with open(OUT, "a") as f:
            f.write(line + "\n")


def manager_env():
    return t.sh("systemctl", "--user", "show-environment").stdout


def of_run(pid):
    """Containers and volumes labelled by the proof with this process number (its token's start)."""
    fmt = '{{.Label "%s"}}' % t.LABEL
    found = []
    for args in (["ps", "-a"], ["volume", "ls"]):
        out = t.sh("docker", *args, "--filter", f"label={t.LABEL}", "--format", fmt).stdout
        found += [args[0] for v in out.split() if v.startswith(f"{pid}-")]
    return found


def proof(script, *args, where=HERE):
    # a session of its own, so that a signal to its group stands for Ctrl-C in a terminal
    return subprocess.Popen([sys.executable, "-I", f"{where}/{script}", *args], text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)


def until(fn, limit=40):
    end = time.monotonic() + limit
    while time.monotonic() < end:
        v = fn()
        if v:
            return v
        time.sleep(0.02)
    return None


def variable():
    before = manager_env()
    p = proof("transient_unit_proof.py", "--fail-after-plant")
    out, err = p.communicate(timeout=60)
    row("planted variable removed after a planted failure", p.returncode == 1 and "planted failure" in err
        and " gone;" in out and manager_env() == before, exit=p.returncode)
    p = proof("transient_unit_proof.py", "--hold-after-plant")
    name = p.stdout.readline().split()[1]
    there = name in manager_env()
    p.send_signal(signal.SIGTERM)
    p.communicate(timeout=60)
    row("planted variable removed after SIGTERM", there and p.returncode == 143
        and manager_env() == before, was_planted=there, exit=p.returncode)


def child_running(pid, *words):
    """True while the proof has a child with these words in its command line."""
    try:
        kids = open(f"/proc/{pid}/task/{pid}/children").read().split()
        return any(all(w in open(f"/proc/{k}/cmdline").read().split("\0") for w in words) for k in kids)
    except FileNotFoundError:
        return False


def under_load(where=HERE):
    p = proof("shutdown_save_proof.py", "--case", "2", "--reps2", "9", where=where)
    for ln in p.stdout:
        if '"2-normal"' in ln:
            return p
    raise RuntimeError(p.stderr.read())


def in_docker_run(delay, where=HERE):
    """SIGTERM while `docker run` works. Returns the process and whether `docker run` was still on."""
    p = proof("shutdown_save_proof.py", "--case", "2", "--reps2", "9", where=where)
    until(lambda: child_running(p.pid, "docker", "run"))
    time.sleep(delay)
    still = child_running(p.pid, "docker", "run")
    p.send_signal(signal.SIGTERM)
    p.communicate(timeout=150)
    time.sleep(1)
    return p, still


def twice(gap, where=HERE, group=False, sig=signal.SIGTERM):
    """The signal under load, and again after `gap` s. Returns the process, what there was to clean
    up, and whether the script was still at it when the second one came."""
    p = under_load(where)
    there = of_run(p.pid)
    send = (lambda: os.killpg(p.pid, sig)) if group else (lambda: p.send_signal(sig))
    send()
    time.sleep(gap)
    busy = p.poll() is None
    if busy:
        send()
    p.communicate(timeout=150)
    time.sleep(1)
    return p, there, busy


GAPS = (0.05, 0.3, 0.5, 0.8, 1.1, 1.4)


def database():
    for delay in (0, 0.05, 0.1, 0.2, 0.4):
        p, still = in_docker_run(delay)
        left = of_run(p.pid)
        row(f"SIGTERM {delay} s into `docker run`: nothing left", p.returncode == 143 and not left,
            docker_run_still_running=still, left=left, exit=p.returncode)
    cut = 0
    for gap in GAPS:
        p, there, busy = twice(gap)
        cut += busy
        left = of_run(p.pid)
        row(f"SIGTERM under load, again after {gap} s: nothing left",
            {"ps", "volume"} <= set(there) and p.returncode == 143 and not left,
            second_during_cleanup=busy, left=left, exit=p.returncode)
    row("most second signals did arrive during the cleanup", cut >= 4, of=len(GAPS), during=cut)
    p, there, busy = twice(0.4, group=True, sig=signal.SIGINT)
    left = of_run(p.pid)
    row("Ctrl-C twice (SIGINT to the whole group): nothing left", there and busy
        and p.returncode == 130 and not left, left=left, exit=p.returncode)
    p = under_load()
    n = 0
    while p.poll() is None and n < 600:
        p.send_signal((signal.SIGTERM, signal.SIGHUP, signal.SIGINT)[n % 3])
        n += 1
        time.sleep(0.05)
    p.communicate(timeout=150)
    left = of_run(p.pid)
    # after the cleanup Python hands signals back to the system, so a late one may end the last moment
    ended = (143, -signal.SIGTERM, -signal.SIGHUP, -signal.SIGINT)
    row("signals every 0.05 s until it ends: nothing left", p.returncode in ended and not left and n > 5,
        signals=n, left=left, exit=p.returncode)


def killable():
    """A cleanup that hangs is ended by its limit, signals or not."""
    code = ("import sys, time; sys.dont_write_bytecode = True; sys.path.insert(0, sys.argv[1]);"
            "import throwaway as t; t.exit_on_signals()\n"
            "with t.shielded(3): print('in', flush=True); time.sleep(60)")
    for signalled in (False, True):
        p = subprocess.Popen([sys.executable, "-I", "-c", code, HERE], stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True)
        p.stdout.readline()
        t0 = time.monotonic()
        if signalled:
            p.send_signal(signal.SIGTERM)
        _, err = p.communicate(timeout=30)
        took = time.monotonic() - t0
        row(f"a hanging cleanup ends at its limit (3 s here){', signalled' if signalled else ''}",
            p.returncode == 70 and 2 < took < 5 and "NOT FINISHED" in err,
            took_s=round(took, 1), exit=p.returncode)


# the protections that the control's copy lacks: each text must occur once in throwaway.py
PROTECTIONS = (
    ("        if not _shields:\n            _leave()", "        _leave()"),      # held-back first signal
    ("    if _first is None:\n        _first = sig", "    if True:\n        _first = sig"),  # later ones
    ("    atexit.register(again)", "    pass"),                                   # second attempt
    ('f"label={LABEL}={self.token}", check=False', 'f"label=none", check=False'),  # search by label
)


def remove_left(pid):
    """What the control left, by the proofs' own cleanup, found by the token on its label."""
    fmt = '{{.Label "%s"}}' % t.LABEL
    for token in {v for a in (["ps", "-a"], ["volume", "ls"]) for v in t.sh(
            "docker", *a, "--filter", f"label={t.LABEL}", "--format", fmt).stdout.split()
            if v.startswith(f"{pid}-")}:
        d = object.__new__(t.Docker)
        d.volume, d.token, d.ids, d.have_volume = f"devenv-u0b-vol-{token}", token, [], True
        d.cleanup()


def control():
    with tempfile.TemporaryDirectory(prefix="devenv-u0b-control-") as copy:
        for f in os.listdir(HERE):
            if f.endswith(".py"):
                shutil.copy(f"{HERE}/{f}", copy)
        text = open(f"{copy}/throwaway.py").read()
        for old, new in PROTECTIONS:
            assert text.count(old) == 1, old
            text = text.replace(old, new)
        with open(f"{copy}/throwaway.py", "w") as f:
            f.write(text)
        for what, tries in (
            ("SIGTERM during `docker run`", [lambda d=d: in_docker_run(d, copy)[0]
                                             for d in (0.1, 0.2, 0.3, 0.4)]),
            ("a second SIGTERM", [lambda g=g: twice(g, copy)[0] for g in GAPS]),
        ):
            left = []
            for attempt in tries:
                pid = attempt().pid
                left.append(of_run(pid))
                remove_left(pid)
                assert not of_run(pid)
            row(f"control, without the protections: {what} leaves something", any(left),
                left_in=sum(map(bool, left)), of=len(left), left=left)


def name_in_use():
    """The real Docker's answer: a second run with a name in use refuses and leaves the first alone."""
    d = t.Docker(*(f"devenv-u0b-{k}-{TOKEN}" for k in ("db", "vol")), TOKEN)
    try:
        d.create_volume()
        cid = d.start()
        for flag, name in (("--container", d.name), ("--volume", d.volume)):
            p = proof("shutdown_save_proof.py", "--case", "wait", flag, name)
            _, err = p.communicate(timeout=60)
            row(f"a {flag[2:]} name in use is refused, its owner untouched", p.returncode == 64
                and "already exists" in err and d.running(cid) and d.cli(cid, "PING").stdout == "PONG\n",
                exit=p.returncode)
    finally:
        d.cleanup()
    row("this script's own throwaway is gone", not of_run(os.getpid()))


TOKEN = t.new_token()


def main():
    global OUT
    a = argparse.ArgumentParser()
    a.add_argument("--out")
    OUT = a.parse_args().out
    t.exit_on_signals()
    row("header", True, **t.script_id(os.path.realpath(__file__)))
    variable()
    killable()
    database()
    name_in_use()
    control()
    print("RESULT:", "all expectations held" if not FAILED else f"FAILED {FAILED}", flush=True)
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
