"""TP-055 (coordination graph down/paused/empty), TP-056 (dev down incl. coord graph on it; no raw text), TP-054 (cypher faults), TP-110/TP-011 (STOP/kill/restart, tab never reloaded)."""
import json, sys, time, os, signal, re
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from qalib import *
import tp_trees
out = {}
def dom(ch): return ch.js("({text:document.body.innerText,nothing:[...document.querySelectorAll('*')].filter(e=>/Nothing to report/.test(e.textContent)&&e.children.length==0&&e.offsetParent!==null).length,banner:(document.querySelector('.banner,#banner,[role=alert]')||{}).innerText||null})")
def wait(st, pred, lim=100):
    t0 = time.time()
    while time.time() - t0 < lim:
        try:
            s = api(st.dash_port)
            if pred(s): return round(time.time() - t0, 1), s
        except Exception: pass
        time.sleep(1)
    return None, None
def notice_named(s): return all(any("coordination graph" in n["text"].lower() for n in area(s, a)["notices"]) for a in ("waiting", "execution"))
def cypher_class(s): return [(f["source"], f["detail"].get("reason")) for f in findings(s, "health") if f["source"] == "cypher-mcp"]
with Stack("flt", tp_trees.CLEAR) as st:
    st.wait_ready(lambda s: complete(s) and not findings(s))
    ch = Chrome(); ch.goto(f"http://127.0.0.1:{st.dash_port}/", 5); ch.js("window.__m='alive'")
    # TP-011
    u1 = ch.js("document.body.innerText.match(/\\d+:\\d\\d:\\d\\d/)?.[0]"); time.sleep(35); u2 = ch.js("document.body.innerText.match(/\\d+:\\d\\d:\\d\\d/)?.[0]")
    out["tp011"] = {"m": ch.js("window.__m"), "t1": u1, "t2": u2}
    # TP-055
    r = {}
    stop_c(st.n_coord); t0 = time.time(); r["stop_secs"], s = wait(st, notice_named)
    d = dom(ch); time.sleep(1); r["stop_dom"] = {"nothing_visible": d["nothing"], "text": d["text"][:500]}; r["stop_state"] = [(a["id"], a["state"], a["notices"], a["count"]) for a in s["areas"]]
    r["stop_health_unchanged"] = [f["source"] for f in findings(s, "health")]; ch.shot(EVID / "shots/tp055-coord-stopped.png")
    start_fdb(st.n_coord, st.p_coord)
    r["restart_empty_secs"], s2 = wait(st, lambda s: all(area(s, a)["state"] == "unreadable" for a in ("waiting", "execution")))
    r["restart_empty_state"] = [(a["id"], a["state"], a["notices"]) for a in s2["areas"]] if s2 else None; d = dom(ch); r["restart_empty_nothing_visible"] = d["nothing"]
    coord_sync(st.repo, st.p_coord, st.key, st.state_dir, "bootstrap"); st.sync(); t0 = time.time()
    r["resync_clear_secs"], s3 = wait(st, lambda s: complete(s) and not findings(s))
    sh("docker", "pause", st.n_coord); r["pause_secs"], s4 = wait(st, notice_named); d = dom(ch); r["pause_nothing_visible"] = d["nothing"]
    r["pause_state"] = [(a["id"], a["state"], a["notices"]) for a in s4["areas"]] if s4 else None
    r["proc_alive_during_pause"] = st.proc.poll() is None
    sh("docker", "unpause", st.n_coord); r["unpause_clear_secs"], _ = wait(st, lambda s: complete(s) and not findings(s))
    out["tp055"] = r; print("tp055", json.dumps(r)[:1500], flush=True)
    # TP-110
    r = {}
    pid = st.proc.pid; ch.shot(EVID / "shots/tp110-before.png")
    os.kill(pid, signal.SIGSTOP); time.sleep(16); d = dom(ch); r["stop"] = {"banner": d["banner"], "nothing_visible": d["nothing"], "text": d["text"][:300]}; ch.shot(EVID / "shots/tp110-stopped.png")
    os.kill(pid, signal.SIGCONT); t0 = time.time(); rec = None
    while time.time() - t0 < 60:
        d = dom(ch)
        if d["nothing"] == 3 and "Cannot get current data" not in d["text"] and "out of date" not in d["text"]: rec = round(time.time() - t0, 1); break
        time.sleep(1)
    r["cont_recovery_s"] = rec
    time.sleep(2); os.kill(pid, signal.SIGKILL); st.proc.wait(); time.sleep(16); d = dom(ch); r["kill9"] = {"banner": d["banner"], "nothing_visible": d["nothing"], "text": d["text"][:300]}; ch.shot(EVID / "shots/tp110-killed.png")
    st.start_dash(); t0 = time.time(); rec = None
    while time.time() - t0 < 90:
        try:
            d = dom(ch)
            if d["nothing"] == 3 and "Cannot get current data" not in d["text"] and "out of date" not in d["text"]: rec = round(time.time() - t0, 1); break
        except Exception: pass
        time.sleep(1)
    r["restart_recovery_s"] = rec; r["tab_never_reloaded"] = ch.js("window.__m"); out["tp110"] = r; print("tp110", json.dumps(r)[:1500], flush=True)
    ch.close()
    # TP-056: put the coordination graph on the dev container, then stop dev
    coord_sync(st.repo, st.p_dev, "coordination", st.dir / "state-dev", "bootstrap"); coord_sync(st.repo, st.p_dev, "coordination", st.dir / "state-dev", "sync", "--all")
    st.stop_dash(); st.start_dash(DASHBOARD_COORD_PORT=str(st.p_dev)); st.wait_ready(lambda s: complete(s) and not findings(s))
    ch = Chrome(); ch.goto(f"http://127.0.0.1:{st.dash_port}/", 5)
    sh("docker", "stop", "-t", "1", st.n_dev); t, s = wait(st, lambda s: any(a["notices"] for a in s["areas"]) and any(f["source"] == "falkordb-dev" for f in findings(s, "health")))
    time.sleep(16); s = api(st.dash_port); raw = urllib.request.urlopen(f"http://127.0.0.1:{st.dash_port}/api/state").read().decode(); d = dom(ch)
    out["tp056"] = {"secs": t, "areas": [(a["id"], a["state"], a["notices"]) for a in s["areas"]], "nothing_visible": d["nothing"], "health": [(f["source"], f["title"], f["cause"]) for f in findings(s, "health")],
                    "grep_home": "/home/" in raw, "grep_url": bool(re.search(r"://|\.sock", raw)), "grep_trace": bool(re.search(r"Traceback|File \"|Error\(", raw)), "text": d["text"][:600]}
    ch.shot(EVID / "shots/tp056-dev-down.png"); ch.close(); print("tp056", json.dumps(out["tp056"])[:1500], flush=True)
    start_fdb(st.n_dev, st.p_dev, bridge=True); seed_dev(st.p_dev)
    # TP-054 (i): mcp.json port 1 via in-place edit, then (iii) seams image absent, (iv) hanging command
    st.stop_dash(); st.start_dash(); st.wait_ready(lambda s: complete(s) and not findings(s), 100)
    ids0 = set(sh("docker", "ps", "-q", "--filter", "label=cypher-mcp=1").stdout.split()); r = {}
    mcp = json.loads(st.mcp.read_text()); mcp["mcpServers"]["cypher"]["env"]["FALKORDB_PORT"] = "1"; st.mcp.write_text(json.dumps(mcp)); t0 = time.time()
    t, s = wait(st, lambda s: cypher_class(s), 60); r["i_inplace_edit"] = {"secs": t, "class": cypher_class(s) if s else None}
    if t is None:
        st.stop_dash(); mcp2 = st.dir / "mcp1.json"; mcp2.write_text(json.dumps(mcp)); st.start_dash(DASHBOARD_MCP_CONFIG=str(mcp2)); t0 = time.time()
        t, s = wait(st, lambda s: cypher_class(s), 60); r["i_restart"] = {"secs_from_start": t, "class": cypher_class(s) if s else None}
    st.stop_dash(); st.start_dash(DASHBOARD_TEST_SEAMS="1", DASHBOARD_CYPHER_ENV="CYPHER_MCP_IMAGE=cypher-mcp:absent"); t0 = time.time()
    t, s = wait(st, lambda s: cypher_class(s), 60); r["iii_seams_absent_image"] = {"secs_from_start": t, "class": cypher_class(s) if s else None, "seam_finding": [f["title"] for f in findings(s, "health") if "seam" in f["title"].lower()] if s else None}
    hang = st.dir / "hang.sh"; hang.write_text("#!/bin/sh\nexec sleep 300\n"); hang.chmod(0o755)
    st.stop_dash(); st.start_dash(DASHBOARD_TEST_SEAMS="1", DASHBOARD_CYPHER_COMMAND=str(hang)); t0 = time.time()
    t, s = wait(st, lambda s: cypher_class(s), 60); r["iv_hanging_command"] = {"secs_from_start": t, "class": cypher_class(s) if s else None, "proc_alive": st.proc.poll() is None}
    st.stop_dash(); time.sleep(3)
    ids1 = set(sh("docker", "ps", "-q", "--filter", "label=cypher-mcp=1").stdout.split()); r["leak_new_cypher_containers"] = sorted(ids1 - ids0); r["sleep_procs_left"] = sh("pgrep", "-f", str(hang), check=False).stdout.split()
    out["tp054"] = r; print("tp054", json.dumps(r)[:2000], flush=True)
json.dump(out, open(EVID / "faults.json", "w"), indent=1, default=str)
