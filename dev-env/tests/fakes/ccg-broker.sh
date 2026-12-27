#!/usr/bin/python3 -I
"""A stand-in for cpg/infra/ccg-broker.sh: the same output and exit codes (tests/unit/test_broker.py compares
them with cpg/ccg/broker/control.py), and a stub broker that is only a process.

In broker/ of the fake tree: `pid`, the process that has the socket; `open`, the number it says are open;
`calls`, one line per question. behaviour/broker.json changes the answers: {verb: [reply, ...]}, used up from
the front, the last one stays. A reply is {} for the usual one, or has: "when" (a path: only while it exists),
"sleep" (seconds before it does anything), "code", "fields" (over the usual ones), "second" (the second line),
"raw" (all of standard output), "more" (appended to it), "stderr", "after" (do the usual work all the same), "python"
(a start launches another checkout's broker)."""
import json
import os
import signal
import subprocess
import sys
import time

EXIT_OK, EXIT_NOT_RUNNING, EXIT_NOT_READY, EXIT_STILL_STOPPING, EXIT_USAGE = 0, 3, 4, 5, 64
FIELDS = ("state", "socket", "hosted", "reason", "open", "cut", "settings", "guard")
STATES = {"start": {0: ("started", "already-running"), 4: ("not-ready",)},
          "status": {0: ("running",), 3: ("not-running",)},
          "stop": {0: ("stopped", "not-running"), 5: ("still-stopping", "not-stopped")}}
SETUP = "not set up: the owner runs `llm-gateway/bin/simple-key setup`."

cpg = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
tree = os.path.dirname(cpg)
here = f"{tree}/broker"


def read(name, default=""):
    try:
        with open(f"{here}/{name}") as f:
            return f.read().strip()
    except OSError:
        return default


def write(name, text):
    with open(f"{here}/{name}", "w") as f:
        f.write(text)


def running():
    pid = int(read("pid", "0"))
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            return pid if b"ccg.broker.server" in f.read() else 0
    except OSError:
        return 0


def planned(verb):
    try:
        with open(f"{tree}/behaviour/broker.json") as f:
            replies = json.load(f).get(verb) or [{}]
    except OSError:
        return {}
    nth = sum(line == verb for line in read("calls").split("\n"))
    reply = replies[min(nth, len(replies)) - 1]
    return reply if os.path.exists(reply.get("when", "/")) else {}


def usual(verb):
    """(exit code, state, open, second line)"""
    pid = running()
    if verb == "status":
        if pid:
            return EXIT_OK, "running", read("open", "0"), SETUP
        return EXIT_NOT_RUNNING, "not-running", "0", f"not running: run `cpg/infra/ccg-broker.sh start`. {SETUP}"
    if verb == "start":
        if pid:
            return EXIT_OK, "already-running", read("open", "0"), SETUP
        broker = subprocess.Popen([plan.get("python", f"{cpg}/.venv/bin/python3"), "-I", "-m", "ccg.broker.server", "--system", "x.yaml",
                                   "--socket", f"{here}/broker sock"],
                                  env={"PATH": "/usr/bin:/bin"}, cwd="/", stdin=subprocess.DEVNULL,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        write("pid", str(broker.pid))
        return EXIT_OK, "started", "0", SETUP
    if not pid:
        return EXIT_OK, "not-running", "0", ""
    calls = read("open", "0")
    os.kill(pid, signal.SIGTERM)
    while running():
        time.sleep(0.02)
    write("pid", "0")
    return EXIT_OK, "stopped", calls, ""


verb = sys.argv[1] if len(sys.argv) == 2 else ""
if verb not in STATES:
    sys.exit(EXIT_USAGE)
os.makedirs(here, exist_ok=True)
with open(f"{here}/calls", "a") as log:
    log.write(f"{verb}\n")
with open(f"{here}/{verb}.cgroup", "w") as log, open("/proc/self/cgroup") as own:
    log.write(own.read())
with open(f"{here}/{verb}.env", "w") as log:
    log.write("\n".join(sorted(f"{k}={v}" for k, v in os.environ.items())))
plan = planned(verb)
time.sleep(plan.get("sleep", 0))
print(plan.get("stderr", ""), file=sys.stderr)
if plan.keys() & {"code", "raw"} and not plan.get("after"):
    code, state, calls, second = plan.get("code", 0), "-", "0", ""
else:
    code, state, calls, second = usual(verb)
fields = dict(zip(FIELDS, (state, f"{here}/broker%20sock", "off", "not-enabled" if code == 0 else "-", calls, "0",
                           "not-set-up", "ok")))
if verb == "stop":
    fields |= {"reason": "-", "settings": "-", "guard": "-"}
fields |= plan.get("fields", {})
second = plan.get("second", second)
text = " ".join(f"{k}={v}" for k, v in fields.items()) + "\n" + (f"{second}\n" if second else "")
sys.stdout.write(plan.get("raw", text) + plan.get("more", ""))
sys.stdout.flush()
sys.exit(plan.get("code", code))
