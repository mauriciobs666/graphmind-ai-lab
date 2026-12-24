#!/usr/bin/python3 -I
"""Transient user units with a stub service (docs/plans/dev-environment-switch.md 3.2 and 4.2).

  transient_unit_proof.py [--out FILE] [--unit NAME] [--fail-after-plant | --hold-after-plant]

--unit exists to prove the refusal of a live name; --fail-after-plant raises while the harmless
variable is planted, to show that the cleanup still removes it; --hold-after-plant waits there, to be ended by a signal.
Exit: 0 every expectation held, 1 one did not, 64 refused to run.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.realpath(__file__))
sys.dont_write_bytecode = True
sys.path.insert(0, HERE)
import throwaway as t  # noqa: E402

STUB = f"{HERE}/stub_service.py"
UNSET = "UnsetEnvironment=LD_PRELOAD BASH_ENV ENV PYTHONPATH"
OUT, FAILED, UNITS = None, [], []
TOKEN = t.new_token()
VAR = f"DEVENV_U0B_PROBE_{os.urandom(4).hex().upper()}"
TMP = None  # made once the name checks have passed


def row(name, ok, **facts):
    if not ok:
        FAILED.append(name)
    line = json.dumps({"row": name, "ok": bool(ok), **facts})
    print(line, flush=True)
    if OUT:
        with open(OUT, "a") as f:
            f.write(line + "\n")


def unit(kind):
    name = f"devenv-u0b-{kind}-{TOKEN}"
    t.check_name("unit", name)
    UNITS.append(name)
    return name


def ctl(*a, check=False):
    return t.sh("systemctl", "--user", *a, check=check)


def show(name, *props, suffix=".service"):
    out = ctl("show", name + suffix, *[f"-p{p}" for p in props]).stdout
    return dict(ln.split("=", 1) for ln in out.splitlines() if "=" in ln)


def launch_argv(name, state, mode, *extra, clean=True, props=(), description=True, stop_sec=3,
                before=(), env=()):
    """The launch of plan 3.2, for a stub."""
    log = f"{state}/service.log"
    os.close(os.open(log, os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o600))
    argv = ["systemd-run", "--user", "--collect", f"--unit={name}", f"--working-directory={state}",
            "-pKillMode=mixed", f"-pTimeoutStopSec={stop_sec}",
            f"-pStandardOutput=append:{log}", f"-pStandardError=append:{log}",
            *[f"-p{p}" for p in props]]
    if description:
        argv.append(f"--description={name}")
    argv += list(before)
    if clean:
        argv += ["/usr/bin/env", "-i", "PATH=/usr/bin:/bin", "HOME=" + os.environ["HOME"], *env]
    return argv + ["/usr/bin/python3", "-I", STUB, state, mode, *extra]


def new_state(kind):
    d = f"{TMP}/{kind}"
    os.mkdir(d)
    return d


def who(state, role="main", limit=15):
    end = time.monotonic() + limit
    while time.monotonic() < end:
        if os.path.exists(f"{state}/{role}.json"):
            return json.load(open(f"{state}/{role}.json"))
        time.sleep(0.05)
    raise RuntimeError(f"stub in {state} did not start: {open(state + '/service.log').read()}")


def events(state, role="main"):
    return [ln.split(" ", 1) for ln in open(f"{state}/{role}.log").read().splitlines()]


def alive(pid):
    try:
        return open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False


def unit_files():
    base = [os.path.expanduser("~/.config/systemd/user"), f"/run/user/{os.getuid()}/systemd"]
    return {os.path.join(d, f) for b in base for d, _, fs in os.walk(b) for f in fs
            if "devenv-u0b" in f}


def survives_shell():
    """The launching shell sits in a scope of its own, so ending it ends its whole control group."""
    sa, sb, sc = (new_state(k) for k in ("unit", "setsid", "scoped"))
    name, shell, inner = unit("stub"), unit("shell"), unit("inner")
    q = " ".join("'" + a + "'" for a in launch_argv(name, sa, "polite"))
    script = (f"{q}; setsid /usr/bin/python3 -I {STUB} {sb} polite >/dev/null 2>&1 & "
              f"systemd-run --user --scope --unit={inner} /bin/sh -c "
              f"'setsid /usr/bin/python3 -I {STUB} {sc} polite >/dev/null 2>&1 &' ; sleep 600")
    p = subprocess.Popen(["systemd-run", "--user", "--scope", f"--unit={shell}", "bash", "-c", script],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    a, b, c = who(sa), who(sb), who(sc)
    during = unit_files()
    ctl("stop", shell + ".scope", check=True)
    p.wait(20)
    time.sleep(0.5)
    row("unit survives the end of the launching shell", alive(a["pid"]),
        pid=a["pid"], state=show(name, "ActiveState", "MainPID"))
    row("control: a setsid process of the same shell does not survive", not alive(b["pid"]),
        same_group_as_shell=shell in b["cgroup"])
    row("--scope child, started in the background, survives too", alive(c["pid"]),
        cgroup=c["cgroup"])
    row("own control group", a["cgroup"].endswith(f"/{name}.service") and shell not in a["cgroup"],
        cgroup=a["cgroup"])
    row("working directory is the unit's", a["cwd"] == sa)
    log = f"{sa}/service.log"
    row("log file: mode stays 0600 and holds the output",
        os.stat(log).st_mode & 0o777 == 0o600 and "stub main started" in open(log).read())
    dup = subprocess.run(launch_argv(name, new_state("dup"), "polite"), capture_output=True, text=True)
    row("a second launch under a running unit's name is refused", dup.returncode != 0
        and show(name, "MainPID")["MainPID"] == str(a["pid"]), exit=dup.returncode,
        said=dup.stderr.strip()[:160].replace(name, "<unit>"))
    ctl("stop", name, check=True)
    row("polite service: SIGTERM received, then gone", not alive(a["pid"])
        and events(sa)[-1][1] == "SIGTERM")
    ctl("stop", inner + ".scope")
    row("no unit file left", not unit_files(), runtime_files_while_running=sorted(
        f.replace(TOKEN, "<token>") for f in during if "stub" in f))
    row("--collect: nothing left loaded", TOKEN not in ctl("list-units", "--all", "--no-legend").stdout)


def kill_after_limit():
    s, name = new_state("stubborn"), unit("stubborn")
    t.sh(*launch_argv(name, s, "stubborn", "child", stop_sec=3))
    main, child = who(s), who(s, "child")
    t0 = time.monotonic()
    ctl("stop", name)
    took = time.monotonic() - t0
    ev, cv = events(s), events(s, "child")
    term = [float(ts) for ts, e in ev if e == "SIGTERM"]
    grace = float(ev[-1][0]) - term[0] if term else None
    j = journal(name)
    row("SIGTERM first, SIGKILL after the limit (3 s)",
        term and 2.5 < grace < 4 and not alive(main["pid"]) and "SIGKILL" in j,
        lived_after_sigterm_s=grace and round(grace, 2), stop_took_s=round(took, 2),
        journal=[ln.split(": ", 1)[-1].replace(TOKEN, "<token>") for ln in j.splitlines()
                 if "SIGKILL" in ln or "timed out" in ln][:3])
    row("KillMode=mixed: a stubborn child gets no SIGTERM and is gone afterwards",
        not alive(child["pid"]) and all(e != "SIGTERM" for _, e in cv))
    row("--collect: the failed unit is not left loaded",
        TOKEN not in ctl("list-units", "--all", "--no-legend").stdout)


def journal(name):
    time.sleep(1)
    return t.sh("journalctl", "--user", "--no-pager", "-o", "short", "-u",
                name, check=False).stdout


def main_pid_through_flock():
    s, name, lock = new_state("flock"), unit("flock"), f"{TMP}/lock"
    t.sh(*launch_argv(name, s, "polite", before=("/usr/bin/flock", "--no-fork", "-n", lock)))
    me = who(s)
    held = t.sh("flock", "-n", "-E", "75", lock, "true", check=False).returncode
    mp = show(name, "MainPID")["MainPID"]
    ctl("stop", name, check=True)
    free = t.sh("flock", "-n", "-E", "75", lock, "true", check=False).returncode
    row("flock --no-fork: the service is the main process, gets SIGTERM, lock held then free",
        mp == str(me["pid"]) and events(s)[-1][1] == "SIGTERM" and held == 75 and free == 0)
    s, name = new_state("flock-fork"), unit("flock-fork")
    t.sh(*launch_argv(name, s, "polite", before=("/usr/bin/flock", "-n", lock)))
    me = who(s)
    mp = show(name, "MainPID")["MainPID"]
    ctl("stop", name)
    row("control: plain flock is the main process and the service gets no SIGTERM",
        mp != str(me["pid"]) and events(s)[-1][1] != "SIGTERM")


def journal_text():
    marker = f"u0b-not-a-secret-{TOKEN}"
    for described in (True, False):
        s, name = new_state(f"journal{described}"), unit(f"journal{int(described)}")
        t.sh(*launch_argv(name, s, "polite", description=described, env=(f"MARKER={marker}",)))
        who(s)
        ctl("stop", name, check=True)
        j = journal(name)
        if described:
            row("the journal does not show the command (fixed description)",
                name in j and marker not in j)
        else:
            row("control: with the default description the journal shows it", marker in j)


def exec_stop_post():
    s, name = new_state("post"), unit("post")
    done = f"{s}/exit"
    t.sh("systemd-run", "--user", "--collect", f"--unit={name}", f"--description={name}",
         f"-pExecStopPost=/bin/sh -c 'echo $$EXIT_CODE $$EXIT_STATUS >{done}'", "/bin/sh", "-c", "exit 7")
    end = time.monotonic() + 10
    while not os.path.exists(done) and time.monotonic() < end:
        time.sleep(0.1)
    time.sleep(0.2)
    got = open(done).read().strip() if os.path.exists(done) else None
    row("ExecStopPost records the exit status after --collect removed the unit", got == "exited 7",
        recorded=got)


def between_restarts():
    """A service that keeps failing, with a restart policy: what `start` sees between two attempts."""
    s, name = new_state("again"), unit("again")
    log = f"{s}/service.log"
    os.close(os.open(log, os.O_CREAT | os.O_WRONLY, 0o600))
    argv = ["systemd-run", "--user", "--collect", f"--unit={name}", f"--description={name}",
            "-pRestart=on-failure", "-pRestartSec=2", "-pStartLimitIntervalSec=300",
            "-pStartLimitBurst=3", f"-pStandardOutput=append:{log}", "/bin/sh", "-c",
            "echo attempt; exit 1"]
    t.sh(*argv)
    end, seen, second = time.monotonic() + 20, None, None
    while time.monotonic() < end:
        st = show(name, "ActiveState", "SubState")
        if st.get("SubState") == "auto-restart" and not seen:
            seen = st
            second = subprocess.run(argv, capture_output=True, text=True)
        if st.get("ActiveState") in ("inactive", "failed"):
            break
        time.sleep(0.1)
    row("between restarts: activating (auto-restart), and a second launch is refused",
        seen == {"ActiveState": "activating", "SubState": "auto-restart"} and second.returncode == 1,
        state=seen, exit=second and second.returncode)
    time.sleep(3)
    loaded = name in ctl("list-units", "--all", "--no-legend").stdout
    n = open(log).read().count("attempt")
    row("after the last attempt the unit is gone; only its log remains", not loaded and n == 3,
        attempts=n, load_state=show(name, "LoadState").get("LoadState"))


def user_manager_variable(fail, hold=False):
    before = set(ctl("show-environment", check=True).stdout.splitlines())
    try:
        ctl("set-environment", f"{VAR}=1", check=True)
        if fail:
            raise RuntimeError("planted failure while the variable is set")
        if hold:
            print("PLANTED", VAR, flush=True)
            time.sleep(60)
        seen = {}
        for kind, kw in (("raw", dict(clean=False)),
                         ("design", dict(clean=True, props=(UNSET,))),
                         ("unset", dict(clean=False, props=(f"UnsetEnvironment={VAR}",)))):
            s, name = new_state(f"env-{kind}"), unit(f"env-{kind}")
            t.sh(*launch_argv(name, s, "polite", **kw))
            seen[kind] = who(s)["env"]
            ctl("stop", name)
    finally:
        ctl("unset-environment", VAR)
    row("control: a unit without env -i sees the planted variable", VAR in seen["raw"],
        manager_variables_seen=len(seen["raw"]))
    row("the designed launch does not see it", VAR not in seen["design"],
        environment=[v for v in seen["design"]])
    row("UnsetEnvironment= alone also drops a manager variable", VAR not in seen["unset"])
    after = set(ctl("show-environment", check=True).stdout.splitlines())
    row("the variable is gone from the user manager and nothing else changed", before == after)


def cleanup():
    ctl("unset-environment", VAR)
    for name in UNITS:
        for suffix in (".service", ".scope"):
            if show(name, "ActiveState", suffix=suffix).get("ActiveState") in (
                    "active", "activating", "deactivating"):
                ctl("stop", name + suffix)
    shutil.rmtree(TMP, ignore_errors=True)


def main():
    global OUT, TMP
    a = argparse.ArgumentParser()
    a.add_argument("--out")
    a.add_argument("--unit")
    a.add_argument("--fail-after-plant", action="store_true")
    a.add_argument("--hold-after-plant", action="store_true")
    args = a.parse_args()
    OUT = args.out
    if args.unit:
        t.check_name("unit", args.unit)
    TMP = tempfile.mkdtemp(prefix="devenv-u0b-")
    t.exit_on_signals()
    t.at_exit(cleanup)
    try:
        if args.fail_after_plant or args.hold_after_plant:
            user_manager_variable(args.fail_after_plant, args.hold_after_plant)
            raise RuntimeError("not reached: the hold is ended by a signal")
        row("header", True, **t.script_id(os.path.realpath(__file__)))
        survives_shell()
        kill_after_limit()
        main_pid_through_flock()
        journal_text()
        exec_stop_post()
        between_restarts()
        user_manager_variable(False)
    finally:
        with t.shielded(t.CLEANUP_LIMIT):
            cleanup()
        gone = VAR not in ctl("show-environment", check=True).stdout
        left = TOKEN in ctl("list-units", "--all", "--no-legend").stdout
        if not gone or left:
            FAILED.append("cleanup")
        print(f"CLEANUP: variable {VAR} {'gone' if gone else 'STILL SET'}; units left: {left}",
              flush=True)
    print("RESULT:", "all expectations held" if not FAILED else f"FAILED {FAILED}", flush=True)
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
