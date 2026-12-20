"""TP-112: transient systemd user unit (qa-dash-unit / qa-dash-bad) with the deploy template's restart + hardening properties. Output: systemd.json"""
import json, sys, time, os, signal
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from qalib import *
import tp_trees
out = {}
def sc(*a): return subprocess.run(["systemctl", "--user", *a], capture_output=True, text=True)
def show(unit, *props): return dict(l.split("=", 1) for l in sc("show", unit, *[f"-p{p}" for p in props]).stdout.split("\n") if "=" in l)
PROPS = ["--property=Restart=always", "--property=RestartSec=2", "--property=RestartPreventExitStatus=2", "--property=NoNewPrivileges=yes", "--property=PrivateTmp=yes",
         "--property=RestrictAddressFamilies=AF_UNIX AF_INET AF_INET6", "--property=LockPersonality=yes", "--property=TasksMax=512", "--property=MemoryMax=512M", "--property=KillMode=control-group"]
def hz(port):
    try: return urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2).status
    except Exception as e: return None
st = Stack("sysd", tp_trees.CLEAR)
try:
    st.up(dashboard=False)
    env = st.env(); sets = [f"--setenv={k}={v}" for k, v in env.items()]
    r = subprocess.run(["systemd-run", "--user", "--unit=qa-dash-unit", *PROPS, *sets, str(DASH / "run.sh")], capture_output=True, text=True); out["systemd_run"] = (r.stdout + r.stderr).strip()
    t0 = time.time()
    while time.time() - t0 < 40 and hz(st.dash_port) != 200: time.sleep(0.5)
    out["healthz_after_start_s"] = round(time.time() - t0, 1)
    out["props"] = show("qa-dash-unit", "MainPID", "Restart", "RestartUSec", "RestartPreventExitStatus", "NoNewPrivileges", "PrivateTmp", "TasksMax", "MemoryMax", "KillMode", "NRestarts", "ActiveState")
    pid = int(out["props"]["MainPID"]); assert pid > 1, out; os.kill(pid, signal.SIGKILL); t0 = time.time(); time.sleep(0.5); down = hz(st.dash_port); rec = None
    while time.time() - t0 < 30:
        if hz(st.dash_port) == 200 and show("qa-dash-unit", "MainPID")["MainPID"] != str(pid): rec = round(time.time() - t0, 1); break
        time.sleep(0.5)
    out["kill9"] = {"down_right_after": down, "recovered_s": rec, "new_pid": show("qa-dash-unit", "MainPID")["MainPID"], "NRestarts": show("qa-dash-unit", "NRestarts")["NRestarts"]}
    time.sleep(2); sc("stop", "qa-dash-unit"); time.sleep(3)
    out["after_stop"] = {"active": show("qa-dash-unit", "ActiveState").get("ActiveState"), "listener": hz(st.dash_port), "run_sh": subprocess.run(["pgrep", "-af", f"DASHBOARD_PORT={st.dash_port}|dashboard/run.sh|-m dashboard"], capture_output=True, text=True).stdout[-300:]}
    bad = dict(env, DASHBOARD_PORT="")  # blank port: refused with exit 2 (run.sh scrubs COORDGRAPH_*, so the plan's COORDGRAPH_WI_ROOT cannot trigger a refusal here)
    sets = [f"--setenv={k}={v}" for k, v in bad.items()]
    r = subprocess.run(["systemd-run", "--user", "--unit=qa-dash-bad", *PROPS, *sets, str(DASH / "run.sh")], capture_output=True, text=True); out["bad_run"] = (r.stdout + r.stderr).strip()
    time.sleep(12)
    out["bad_props"] = show("qa-dash-bad", "ActiveState", "SubState", "Result", "ExecMainStatus", "NRestarts")
    j = subprocess.run(["journalctl", "--user", "-u", "qa-dash-bad", "--no-pager", "-o", "cat"], capture_output=True, text=True); out["bad_journal"] = [l for l in (j.stdout + j.stderr).splitlines() if "refusing" in l or "No journal" in l or "no journal" in l.lower()][:5]
    out["bad_journal_refusal_count"] = sum("refusing to start" in l for l in j.stdout.splitlines())
finally:
    for u in ("qa-dash-unit", "qa-dash-bad"):
        sc("stop", u); sc("reset-failed", u)
    out["units_left"] = sc("list-units", "--all", "qa-dash-*").stdout[-300:]
    st.down()
    out["cypher_leftover"] = sh("docker", "ps", "--filter", "name=qa-dash", "--format", "{{.Names}}", check=False).stdout.split()
json.dump(out, open(EVID / "systemd.json", "w"), indent=1)
print(json.dumps(out, indent=1))
