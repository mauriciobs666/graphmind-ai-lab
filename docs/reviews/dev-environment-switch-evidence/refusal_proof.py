#!/usr/bin/python3 -I
"""Proves that the proofs refuse live names and ports BEFORE they change or launch anything.

`docker` is a stub on PATH that only logs its arguments, so a broken guard would show up in the log
and still could not reach a live container or volume. The positive control is a safe name: the same
stub must then log `volume create` and `run`.
Exit: 0 every row held, 1 otherwise.
"""

import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.realpath(__file__))
PROOF = os.path.join(HERE, "shutdown_save_proof.py")
SAFE = "devenv-u0b-selftest"
TAKEN = "devenv-u0b-taken"  # a permitted name that the stub `docker` says it already has
ROWS = [  # container, volume, must be refused
    ("falkordb-dev", SAFE, True),
    ("ccg-falkordb", SAFE, True),
    (SAFE, "falkordb-data", True),
    ("graphmind-main", SAFE, True),
    ("some-other-container", SAFE, True),
    (TAKEN, SAFE, True),
    (SAFE, TAKEN, True),
    (SAFE, SAFE, False),
]

bad = 0
with tempfile.TemporaryDirectory() as tmp:
    log = os.path.join(tmp, "log")
    stub = os.path.join(tmp, "docker")
    with open(stub, "w") as f:
        # inspect knows only TAKEN, so for every other name only the name guards can refuse
        f.write(f'#!/bin/sh\necho "$*" >>{log}\ncase "$2 $3" in "inspect {TAKEN}") exit 0;; inspect*) exit 1;; esac\n'
                '[ "$1" = run ] && echo not-an-id\nexit 0\n')
    os.chmod(stub, 0o755)
    for container, volume, refused in ROWS:
        open(log, "w").close()
        p = subprocess.run([sys.executable, "-I", PROOF, "--case", "1", "--container", container,
                            "--volume", volume], capture_output=True, text=True,
                           env={"PATH": f"{tmp}:/usr/bin:/bin", "HOME": tmp})
        calls = open(log).read().splitlines()
        changing = [c for c in calls if not c.split()[1:2] == ["inspect"]]
        ok = (p.returncode == 64 and not changing) if refused else (
            p.returncode != 64 and any(c.startswith("volume create") for c in changing)
            and any(c.startswith("run ") for c in changing))
        bad += not ok
        print(f"{'ok ' if ok else 'BAD'} container={container} volume={volume} exit={p.returncode} "
              f"changing_docker_calls={len(changing)} {p.stderr.strip().splitlines()[-1][:90]}")

    # the two unit proofs: `systemd-run` and `systemctl` are stubs in the same way
    for tool in ("systemd-run", "systemctl"):
        with open(f"{tmp}/{tool}", "w") as f:
            f.write(f'#!/bin/sh\necho "{tool} $*" >>{log}\nexit 1\n')
        os.chmod(f"{tmp}/{tool}", 0o755)
    for script, args, refused in (
        ("transient_unit_proof.py", ["--unit", "graphmind-dashboard"], True),
        ("transient_unit_proof.py", ["--unit", "devenv-u0b-ok"], False),
        ("dashboard_unit_proof.py", ["--only", "run", "--unit", "graphmind-dashboard"], True),
        ("dashboard_unit_proof.py", ["--only", "run", "--port", "8300"], True),
        ("dashboard_unit_proof.py", ["--only", "run", "--port", "6379"], True),
        ("dashboard_unit_proof.py", ["--only", "run", "--port", "18398"], False),
    ):
        open(log, "w").close()
        p = subprocess.run([sys.executable, "-I", os.path.join(HERE, script), *args],
                           capture_output=True, text=True,
                           env={"PATH": f"{tmp}:/usr/bin:/bin", "HOME": tmp})
        launches = [c for c in open(log).read().splitlines() if c.startswith("systemd-run")]
        ok = (p.returncode == 64 and not launches) if refused else (
            p.returncode != 64 and bool(launches))
        bad += not ok
        print(f"{'ok ' if ok else 'BAD'} {script} {' '.join(args)} exit={p.returncode} "
              f"launches={len(launches)} {(p.stderr.strip().splitlines() or [''])[-1][:80]}")
sys.exit(1 if bad else 0)
