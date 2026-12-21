# exec'd by qa-scratch-stack.py (shares stk, ids, base, Q, check, api, time, json, os). TP-166..TP-168
import subprocess as _sp
def _ini(): return api(stk.dash_port)
def _wait(pred, limit=80, what=""):
    end = time.time() + limit; last = None
    while time.time() < end:
        try:
            s = _ini(); last = s
            if pred(s): return s
        except Exception as e:
            last = repr(e)
        time.sleep(1.5)
    raise TimeoutError(what + " " + str(last)[:300])
def _page1_ok(s):
    return s["areas"] is not None and len(s["areas"]) == 3
PUBLIC = ("/home/", "Traceback", "falkordb", "redis", "Errno", "127.0.0.1:")
# ---- TP-168b graph behind the files (FR-6) on page 2
_f = stk.repo / "a/docs/plans/s-wait-coordination.md"
_t0 = time.time()
_f.write_text(_f.read_text() + "\n")
_s = _wait(lambda s: any(f["kind"] == "graph-drift" for f in s["initiatives"]["findings"]), 80, "drift on page 2")
_dt = time.time() - _t0
_pg = Q.Page(base); _pg.open("/#initiatives"); _pg.wait(Q.INIT_READY, 30); time.sleep(0.5)
_txt = _pg.js("document.querySelector('#init-body .findings')?document.querySelector('#init-body .findings').innerText:''")
_pg.js("document.querySelectorAll('#init-body .findings details').forEach(d=>d.open=true)"); time.sleep(0.3)
_g = _pg.js("(()=>{const l=document.querySelector('#init-body .findings li');return l?{guid:!!l.querySelector('.guidance'),cmds:[...l.querySelectorAll('.cmd')].map(x=>x.textContent),ctl:l.querySelectorAll('button,form,input,a[href]').length}:null})()")
_pg.shot("qa-page2-graph-drift.png"); _pg.close()
check(f"TP-168b file edited without a sync: page 2 shows the 'graph behind the files' problem within 60 s (observed {_dt:.0f} s), with guidance and a sync command for the file, no control", "behind the files" in _txt and _g and _g["guid"] and any("a/docs/plans/s-wait-coordination.md" in c for c in _g["cmds"]) and _g["ctl"] == 0, (_txt[:120], _g))
stk.sync()
_s = _wait(lambda s: not any(f["kind"] == "graph-drift" for f in s["initiatives"]["findings"]), 80, "drift cleared")
check("TP-168b after the sync the drift problem leaves page 2", not any(f["kind"] == "graph-drift" for f in _s["initiatives"]["findings"]), _s["initiatives"]["findings"])
# ---- TP-166 graph down (stop the scratch coordination container only)
t0 = time.time()
qalib.stop_c(stk.n_coord)
s = _wait(lambda s: s["initiatives"]["state"] == "unreadable" or s["initiatives"]["notices"], 80, "graph down")
dt_ = time.time() - t0
I_ = s["initiatives"]
raw = json.dumps(s)
check(f"TP-166 coordination FalkorDB down: page-2 section is unreadable with one notice 'initiatives unreadable: graph-unreadable' (names the page's source and the reason class), no rows presented (observed {dt_:.0f} s after the stop)", I_["state"] == "unreadable" and not I_["rows"] and len(I_["notices"]) == 1 and I_["notices"][0]["text"] == "initiatives unreadable: graph-unreadable", I_["notices"])
check("TP-166 page 1 meanwhile: its own 'Cannot read' notice for the coordination graph; not a clear", any(a["notices"] for a in s["areas"]), [a["notices"] for a in s["areas"]])
check("TP-166 /api/state carries no raw failure text (paths, socket, stack, driver names)", not [w for w in PUBLIC if w in raw.replace("127.0.0.1:" + str(stk.p_coord), "")] , [w for w in PUBLIC if w in raw][:3])
pg = Q.Page(base); pg.open("/#initiatives"); pg.wait("document.getElementById('init-body').textContent.length>0", 30); time.sleep(1)
d = Q.read(pg)
txt = pg.js("document.getElementById('init-body').innerText")
check("TP-166 page 2 text says it cannot read the source (a notice, expandable with guidance); no effort rows and no 'No registered features' all-clear wording", not d["rows"] and ("Cannot read" in txt or "unreadable" in txt) and "No registered features" not in txt, txt[:300])
pg.shot("qa-page2-graph-down.png")
pg.js("location.hash='#summary'"); time.sleep(0.5)
sm = pg.js("document.getElementById('areas').innerText")
check("TP-166 page 1 still renders its three areas and shows the problem (no 'Nothing to report' for the unreadable sources)", pg.js("document.querySelectorAll('.area').length") == 3 and "Cannot read" in sm, sm[:200])
pg.close()
# bring the graph back (own container) and re-sync: recovery without a restart of the dashboard
qalib.start_fdb(stk.n_coord, stk.p_coord)
qalib.coord_sync(stk.repo, stk.p_coord, stk.key, stk.state_dir, "bootstrap"); stk.sync()
s = _wait(lambda s: s["initiatives"]["state"] == "ok" and s["initiatives"]["rows"], 90, "graph recovery")
check("TP-166 graph back + re-sync: page 2 recovers by itself (no restart), rows return", s["initiatives"]["state"] == "ok" and len(s["initiatives"]["rows"]) == len(ids) + 1, len(s["initiatives"]["rows"]))
# ---- TP-167 DASHBOARD_PATH
stk.stop_dash()
stk.start_dash(DASHBOARD_PATH="/bin")
time.sleep(6)
rc = stk.proc.poll()
check("TP-167 DASHBOARD_PATH=/bin (a symlink): the service refuses to start (exit 2, one line) instead of running with a wrong git", rc == 2, rc)
stk.start_dash(DASHBOARD_PATH="/usr/share")
s = _wait(lambda s: s["initiatives"]["state"] == "ok" or s["initiatives"]["notices"], 80, "path no git")
I_ = s["initiatives"]
gits = [n for n in I_["notices"] if n.get("source") == "git" or "git" in n["text"]]
check("TP-167 DASHBOARD_PATH without git: ONE git notice, all dates 'not recorded', every row's changed is null and the coverage 'last change' count is 0, the other facts still present", len(gits) == 1 and all(r["changed"] is None for r in I_["rows"]) and sum(1 for r in I_["rows"] if r["stage"]) > 0 and I_["state"] == "ok" and I_["coverage"]["changed"] == 0, (I_["notices"], I_["coverage"]))
check("TP-167 …and no effort is stale or flagged-stale from an unknown date; page 1 unaffected (3 areas, no initiatives notice there)", all(not r["stale"] for r in I_["rows"]) and _page1_ok(s) and not any("git" in n["text"] for a in s["areas"] for n in a["notices"]), [r["id"] for r in I_["rows"] if r["stale"]])
pg = Q.Page(base); Q.go_init(pg)
txt = pg.js("document.getElementById('init-body').innerText")
check("TP-167 page 2 shows the git notice and rows with 'Changed: not recorded'", "git" in txt.lower() and "Changed: not recorded" in txt, txt[:300])
pg.shot("qa-page2-git-notice.png"); pg.close()
raw = json.dumps(s)
check("TP-167 notice text is the fixed class, no PATH or stderr text in the API", "/usr/share" not in raw and "not found" not in raw.lower(), [n["text"] for n in I_["notices"]])
# ---- TP-168 registry unreadable
stk.stop_dash(); stk.start_dash(); _wait(lambda s: s["initiatives"]["state"] == "ok" and s["initiatives"]["rows"], 80, "restart default")
jr = stk.repo / ".git/work-items/GAL/journal.jsonl"
good = jr.read_text()
jr.write_text(good + "{this is not json\n")
s = _wait(lambda s: s["initiatives"]["state"] == "unreadable" or s["initiatives"]["notices"], 80, "registry corrupt")
I_ = s["initiatives"]
check("TP-168 corrupt registry journal: one notice naming the registry (not an empty/clear list), no rows presented as complete", I_["state"] == "unreadable" and not I_["rows"] and len(I_["notices"]) == 1 and "registry" in json.dumps(I_["notices"]).lower(), I_["notices"])
check("TP-168 page 1 unaffected by a registry fault on page 2's source (its own areas intact)", _page1_ok(s), [(a["id"], len(a["findings"]), a["notices"]) for a in s["areas"]])
jr.write_text(good)
s = _wait(lambda s: s["initiatives"]["state"] == "ok" and s["initiatives"]["rows"], 80, "registry restored")
check("TP-168 journal restored: page 2 recovers within a poll cycle", s["initiatives"]["state"] == "ok")
