#!/usr/bin/python3 -I
"""The real dashboard once with its unit's settings, as plan 3.2 launches it, on 127.0.0.1.

  dashboard_unit_proof.py [--out FILE] [--port N] [--unit NAME] [--only settings|run|supervise]

--port and --unit also serve to prove the refusal of live values. Reads the live services as the
everyday copy does (its probe starts one short-lived cypher-mcp container per cycle); writes nothing
but its own log in a temporary directory.
Exit: 0 every expectation held, 1 one did not, 64 refused to run.
"""

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.realpath(__file__))
sys.dont_write_bytecode = True
sys.path.insert(0, HERE)
import throwaway as t  # noqa: E402

REPO = os.path.realpath(f"{HERE}/../../..")
UNIT_FILE = f"{REPO}/dashboard/deploy/dashboard.service"
HARDENING = [
    "NoNewPrivileges=yes", "PrivateTmp=yes", "RestrictAddressFamilies=AF_UNIX AF_INET AF_INET6",
    "LockPersonality=yes", "ProtectKernelTunables=yes", "ProtectKernelModules=yes",
    "ProtectControlGroups=yes", "RestrictRealtime=yes", "RestrictNamespaces=yes", "UMask=0077",
    "SystemCallFilter=@system-service", "CapabilityBoundingSet=", "TasksMax=512", "MemoryMax=512M",
]
# Measured here (Ubuntu, kernel.apparmor_restrict_unprivileged_userns=1): the user manager cannot
# drop capabilities, so a unit with one of these never starts (exit 218/CAPABILITIES).
REFUSED = ["ProtectKernelModules=yes", "CapabilityBoundingSet="]
# ... and these are accepted without a word, but no mount namespace is made and nothing is protected.
NO_EFFECT = ["PrivateTmp=yes", "ProtectKernelTunables=yes", "ProtectControlGroups=yes"]
# plan 3.2: on-failure instead of always, and a start limit
SUPERVISION = [
    "KillMode=control-group", "Restart=on-failure", "RestartSec=5", "RestartPreventExitStatus=2",
    "StartLimitIntervalSec=300", "StartLimitBurst=5",
]
UNSET = "UnsetEnvironment=LD_PRELOAD BASH_ENV ENV PYTHONPATH"
TOKEN = t.new_token()
TMP = tempfile.mkdtemp(prefix="devenv-u0b-", dir="/tmp")
OUT, FAILED, UNITS = None, [], []


def row(name, ok, **facts):
    if ok is False:
        FAILED.append(name)
    line = json.dumps({"row": name, "ok": ok, **facts})
    print(line, flush=True)
    if OUT:
        with open(OUT, "a") as f:
            f.write(line + "\n")


def unit(kind, given=None):
    name = given or f"devenv-u0b-{kind}-{TOKEN}"
    t.check_name("unit", name)
    UNITS.append(name)
    return name


def ctl(*a):
    return t.sh("systemctl", "--user", *a, check=False)


def show(name, *props):
    out = ctl("show", name, *[f"-p{p}" for p in props]).stdout
    return dict(ln.split("=", 1) for ln in out.splitlines() if "=" in ln)


def settings_match_the_unit_file():
    if not os.path.exists(UNIT_FILE):
        return row("settings equal the unit file's", None, note="the unit file is gone (U7)")
    lines = {ln.strip() for ln in open(UNIT_FILE) if ln.strip() and ln[0] not in "#["}
    ours = set(HARDENING) | set(SUPERVISION)
    skipped = {ln for ln in lines - ours}
    row("settings equal the unit file's, but for the plan's changes",
        {s.split("=")[0] for s in skipped} == {
            "Description", "After", "Type", "ExecStart", "Environment", "Restart", "WantedBy"}
        and ours - lines == {"Restart=on-failure", "StartLimitIntervalSec=300", "StartLimitBurst=5"},
        only_in_file=sorted(s.split("=")[0] for s in skipped), only_in_plan=sorted(ours - lines))


def probe(props):
    name = unit(f"probe{len(UNITS)}")
    marker = f"{TMP}/host-file"
    open(marker, "w").close()
    p = subprocess.run(
        ["systemd-run", "--user", "--collect", "--wait", "--pipe", "--quiet", f"--unit={name}",
         f"--description={name}", *[f"-p{x}" for x in props], "/usr/bin/python3", "-I",
         f"{HERE}/hardening_probe.py", marker], capture_output=True, text=True, timeout=60)
    return json.loads(p.stdout) if p.returncode == 0 else {
        "refused": True, "exit": p.returncode, "said": why(name)}


def why(name):
    time.sleep(1)
    j = t.sh("journalctl", "--user", "--no-pager", "-o", "cat", "-u", name, check=False).stdout
    return [ln.replace(name, "<unit>") for ln in j.splitlines() if "ailed" in ln][:2]


def settings():
    """Each setting alone against a unit with none: is it accepted, and does it change anything."""
    settings_match_the_unit_file()
    control = probe([])
    row("control: no setting", "refused" not in control, sees=control)
    host_ns = os.readlink("/proc/self/ns/mnt")
    row("control runs in the host's mount namespace", control.get("mount_namespace") == host_ns)
    volatile = {"mount_namespace", "user_namespace"}
    for s in HARDENING:
        got = probe([s])
        if "refused" in got:
            row(f"setting {s}", s in REFUSED and got["exit"] == 218, accepted=False, **got)
            continue
        diff = {k: [control[k], v] for k, v in got.items() if v != control[k] and k not in volatile}
        protects = {k for k in diff if k not in ("no_new_privs", "seccomp_filters", "apparmor")}
        row(f"setting {s}", s not in REFUSED and (s not in NO_EFFECT or not protects),
            accepted=True, no_effect=s in NO_EFFECT, changes=diff,
            own_mount_namespace=got["mount_namespace"] != host_ns,
            own_user_namespace=got["user_namespace"] != control["user_namespace"])
    got = probe(HARDENING)
    row("all settings together: refused", got.get("exit") == 218, sees=got)
    got = probe([s for s in HARDENING if s not in REFUSED])
    row("all but the refused two: accepted", "refused" not in got, sees=got,
        own_mount_namespace=got.get("mount_namespace") != host_ns)


def launch(name, port, drop=REFUSED, **env):
    log = f"{TMP}/{name}.log"
    os.close(os.open(log, os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o600))
    keep = {k: os.environ[k] for k in ("HOME", "USER", "LOGNAME", "LANG", "XDG_RUNTIME_DIR")
            if k in os.environ}
    keep |= {"PATH": "/usr/local/bin:/usr/bin:/bin", "DASHBOARD_PORT": str(port),
             "DASHBOARD_BIND": "127.0.0.1", **env}
    props = [p for p in HARDENING + SUPERVISION if p not in drop]
    p = subprocess.run(
        ["systemd-run", "--user", "--collect", f"--unit={name}", f"--description={name}",
         f"--working-directory={REPO}/dashboard", *[f"-p{x}" for x in props], f"-p{UNSET}",
         "-pTimeoutStopSec=30", f"-pStandardOutput=append:{log}", f"-pStandardError=append:{log}",
         "/usr/bin/env", "-i", *[f"{k}={v}" for k, v in keep.items()],
         f"{REPO}/dashboard/run.sh"], capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError(p.stderr)
    return log


def get(port, path):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=5) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as exc:
        return exc.code, ""
    except OSError as exc:
        return 0, str(exc)


def until(fn, limit):
    end = time.monotonic() + limit
    while time.monotonic() < end:
        v = fn()
        if v:
            return v
        time.sleep(0.5)
    return None


def listeners(port):
    """Every address that has a listener on the port, whoever owns it."""
    return sorted(ln.split()[3] for ln in t.sh("ss", "-Hltn", f"sport = :{port}").stdout.splitlines())


def fresh_state(port):
    """The snapshot once every source has reported (a source with no result counts as 46 s old)."""
    def full():
        code, body = get(port, "/api/state")
        s = json.loads(body) if code == 200 else None
        return s if s and s["ageS"] < 45 else None
    return until(full, 60)


def health(state):
    area = next(a for a in state["areas"] if a["id"] == "health")
    return {"findings": [(f["source"], f["title"]) for f in area["findings"]],
            "notices": [(n["source"], n["text"]) for n in area["notices"]]}


def cypher_containers():
    return len(t.sh("docker", "ps", "-q", "--filter", "label=cypher-mcp=1").stdout.split())


def run(port, given):
    name = unit("full")
    launch(name, port, drop=())
    up = until(lambda: get(port, "/healthz")[0] == 200, 12)
    row("the dashboard with every setting of today's unit file never starts", not up, said=why(name))
    ctl("stop", name)

    before = cypher_containers()
    name = unit("dashboard", given)
    log = launch(name, port)
    ok = until(lambda: get(port, "/healthz")[0] == 200, 30)
    row("/healthz answers 200", bool(ok), log_tail=[] if ok else open(log).read().splitlines()[-5:])
    if not ok:
        return
    pid = int(show(name, "MainPID")["MainPID"])
    row("the main process is the worktree's dashboard",
        f"{REPO}/dashboard/.venv/bin/python" in open(f"/proc/{pid}/cmdline").read())
    row("127.0.0.1 is the only address listening on the port", listeners(port) == [f"127.0.0.1:{port}"],
        listeners=listeners(port))
    with socket.socket(socket.AF_INET6) as other:
        other.bind(("::1", port))
        other.listen()
        row("control: a second listener on ::1 is seen", listeners(port) != [f"127.0.0.1:{port}"],
            listeners=listeners(port))
    st = {ln.split(":")[0]: ln.split(":", 1)[1].strip() for ln in open(f"/proc/{pid}/status")}
    row("the running process carries the settings", st["NoNewPrivs"] == "1" and st["Seccomp"] == "2",
        cap_bounding=st["CapBnd"], cap_effective=st["CapEff"],
        apparmor=open(f"/proc/{pid}/attr/current").read().strip(), seccomp_filters=st.get("Seccomp_filters"),
        own_mount_namespace=os.readlink(f"/proc/{pid}/ns/mnt") != os.readlink("/proc/self/ns/mnt"),
        **show(name, "MemoryMax", "TasksMax"))
    s = fresh_state(port)
    h = health(s) if s else None
    bad = h and [x for x in h["findings"] + h["notices"] if x[0] in ("cypher-mcp", "falkordb-dev")]
    row("the Docker and cypher check works (a cypher-mcp container answered through Docker)",
        bool(s) and not bad, age_s=s and s["ageS"], health=h,
        other_notices=s and [n for a in s["areas"] if a["id"] != "health" for n in a["notices"]],
        initiatives_notices=s and s.get("initiatives", {}).get("notices"))
    time.sleep(35)  # two further cycles
    s = fresh_state(port)
    row("still so after two more cycles", bool(s) and not [
        x for x in health(s)["findings"] + health(s)["notices"] if x[0] in ("cypher-mcp", "falkordb-dev")],
        memory_peak_mb=round(int(show(name, "MemoryPeak")["MemoryPeak"]) / 2**20),
        log=[ln for ln in open(log).read().splitlines() if not ln.startswith("INFO")][:10])
    # through the unit: the process number was read a while ago and could be another's by now
    ctl("kill", "--kill-whom=main", "--signal=SIGKILL", name)
    back = until(lambda: get(port, "/healthz")[0] == 200 and show(name, "MainPID")["MainPID"]
                 not in ("0", str(pid)), 30)
    row("killed: started again by the unit", bool(back), restarts=show(name, "NRestarts"))
    ctl("stop", name)
    row("stopped: port free, no cypher-mcp container of its own left",
        get(port, "/healthz")[0] == 0 and until(lambda: cypher_containers() <= before, 20) is True)

    name = unit("nodocker")
    launch(name, port, DASHBOARD_DOCKER_HOST="unix:///nonexistent/docker.sock")
    until(lambda: get(port, "/healthz")[0] == 200, 30)
    s = fresh_state(port)
    h = health(s) if s else {"findings": []}
    row("control: with Docker out of reach the same check fails",
        any(src == "cypher-mcp" for src, _ in h["findings"]), health=h)
    ctl("stop", name)


def supervise(port):
    name = unit("refused")
    log = launch(name, "not-a-port")
    time.sleep(12)
    n = open(log).read().count("refusing to start")
    row("a refused configuration (exit 2) is tried once", n == 1, starts=n)
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("127.0.0.1", port))
        s.listen()
        name = unit("taken")
        log = launch(name, port)
        gone = until(lambda: show(name, "ActiveState")["ActiveState"] in ("inactive", "failed"), 90)
        time.sleep(8)
        n = open(log).read().count("cannot listen on")
        row("a taken port is tried 5 times, then left alone", bool(gone) and n == 5, starts=n)


def cleanup():
    for name in UNITS:
        if show(name, "ActiveState").get("ActiveState") not in ("inactive", None):
            ctl("stop", name)
    shutil.rmtree(TMP, ignore_errors=True)


def main():
    global OUT
    a = argparse.ArgumentParser()
    a.add_argument("--out")
    a.add_argument("--port", type=int, default=18399)
    a.add_argument("--unit")
    a.add_argument("--only", choices=["settings", "run", "supervise"])
    args = a.parse_args()
    OUT = args.out
    t.exit_on_signals()
    t.at_exit(cleanup)
    try:
        t.check_port(args.port)
        if args.unit:
            t.check_name("unit", args.unit)
        if get(args.port, "/")[0] != 0:
            raise t.Refused(f"port {args.port} is in use")
        row("header", True, part=args.only, **t.script_id(os.path.realpath(__file__)))
        if args.only in (None, "settings"):
            settings()
        if args.only in (None, "run"):
            run(args.port, args.unit)
        if args.only in (None, "supervise"):
            supervise(args.port)
    finally:
        with t.shielded(t.CLEANUP_LIMIT):
            cleanup()
    left = TOKEN in ctl("list-units", "--all", "--no-legend").stdout
    print(f"CLEANUP: units left: {left}")
    print("RESULT:", "all expectations held" if not FAILED else f"FAILED {FAILED}", flush=True)
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
