#!/usr/bin/python3 -I
"""Stub service of transient_unit_proof.py: stub_service.py <state-dir> polite|stubborn [child]

Writes who it is to <state-dir>/<role>.json, a heartbeat every 0.1 s, and every signal it gets.
`stubborn` ignores SIGTERM. With `child` it also starts a stubborn descendant in the same group.
"""

import json
import os
import signal
import subprocess
import sys
import time

state, mode = sys.argv[1:3]
role = "child" if os.environ.get("STUB_IS_CHILD") else "main"


def note(event):
    with open(f"{state}/{role}.log", "a") as f:
        f.write(f"{time.time():.3f} {event}\n")


def on_term(*_):
    note("SIGTERM")
    if mode == "polite":
        sys.exit(0)


signal.signal(signal.SIGTERM, on_term)
if role == "main" and "child" in sys.argv[3:]:
    subprocess.Popen([sys.executable, "-I", __file__, state, "stubborn"],
                     env={**os.environ, "STUB_IS_CHILD": "1"})
with open(f"{state}/{role}.json.tmp", "w") as f:
    json.dump({"pid": os.getpid(), "cgroup": open("/proc/self/cgroup").read().strip(),
               "cwd": os.getcwd(), "env": sorted(os.environ)}, f)
os.rename(f"{state}/{role}.json.tmp", f"{state}/{role}.json")
print(f"stub {role} started", flush=True)
while True:
    note("beat")
    time.sleep(0.1)
