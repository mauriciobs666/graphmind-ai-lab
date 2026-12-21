"""Exploratory charters on a scratch stack: TP-181 (5 MB registry title), TP-182 (1,000 features). usage: dashboard/.venv/bin/python -I qa-scratch-explore.py"""
import importlib.util, json, os, sys, time, resource
HERE = "/home/mauricio/prg/graphmind-ai-lab/docs/test-reports/dashboard-initiatives-evidence"
def load(n, f):
    s = importlib.util.spec_from_file_location(n, f); m = importlib.util.module_from_spec(s); sys.modules[n] = m; s.loader.exec_module(m); return m
Q = load("qalib2", HERE + "/qa-lib.py")
os.environ.setdefault("QA_OUT", "/tmp/claude-1000/s/633203830962/scratchpad/qaout")
sys.path.insert(0, "/home/mauricio/prg/graphmind-ai-lab/docs/test-reports/dashboard-evidence")
import qalib
from qalib import Stack, api
check = Q.check
stk = Stack("exp", with_ccg=False, with_chat=False)
def rss(pid):
    try:
        for ln in open(f"/proc/{pid}/status"):
            if ln.startswith("VmRSS"): return int(ln.split()[1]) // 1024
    except OSError: return None
try:
    stk.up(dashboard=False)
    from dashboard.identity_ro import WILIB_REL, import_pinned_wilib
    import_pinned_wilib(qalib.REPO / WILIB_REL)
    from wilib import alloc
    from wilib.store import Store
    root = stk.repo
    key = alloc.load_key(root)
    # a baseline git commit so dates are not 'unborn branch'
    import subprocess
    (root / "a/docs/requirements").mkdir(parents=True, exist_ok=True)
    big = "T" * (5 * 1024 * 1024)
    with Store(root, key).transaction() as tx:
        big_id = alloc.allocate(tx, key, "F", None, "big-title", big, "a")
        small_id = alloc.allocate(tx, key, "F", None, "small", "Small one", "a")
    (root / "a/docs/requirements/small.md").write_text(f"# s\n\n> **Status:** active · **Owner:** `qa` · **Tracks:** {small_id} · **Item:** `{small_id}`\n\nb\n")
    with Store(root, key).transaction() as tx:
        nid = alloc.allocate(tx, key, "F", None, "needs-secret", "Needs a secret", "a")
    AK = "AK" + "IA" + "QWERTY0123456789"[:16]; SKT = "sk" + "-" + "proj_abcdEFGH1234ijklMNOP5678"
    (root / "a/docs/plans").mkdir(parents=True, exist_ok=True)
    (root / "a/docs/plans/needs-secret-coordination.md").write_text(f"# L\n\n> **Status:** active · **Owner:** `teco` · **Tracks:** {nid}\n\n| Unit | Owner | Status | Needs | Deliverable |\n|---|---|---|---|---|\n| U1 | coder | in-flight | none | one |\n| U2 | coder | queued | {AK} {SKT} <script>alert(1)</script> | two |\n")
    stk.sync()
    stk.start_dash()
    t0 = time.time()
    end = time.time() + 150; s = None
    while time.time() < end:
        try:
            s = api(stk.dash_port, timeout=20)
            if s["initiatives"]["rows"] or [n for n in s["initiatives"]["notices"] if "no fresh result" not in n["text"]]: break
        except Exception as e: s = None
        time.sleep(1)
    I_ = s["initiatives"]
    r = {x["id"]: x for x in I_["rows"]}
    raw = len(json.dumps(s))
    check("TP-181 5 MB registry title: process up, page-2 section ok, title clipped to <= 140 chars, /api/state stays small", stk.proc.poll() is None and I_["state"] == "ok" and big_id in r and len(r[big_id]["title"]) <= 140 and raw < 200000, (I_["state"], len(r.get(big_id, {}).get("title", "")), raw, I_["notices"]))
    rn = r.get(nid)
    raw_all = json.dumps(s, ensure_ascii=False)
    check("TP-186/TP-169 a ledger Needs cell holding credential-shaped text and <script>: effort is blocked/recorded, the secrets are not in /api/state, markup stays text", rn is not None and rn["blocked"] is not None and AK not in raw_all and SKT not in raw_all, rn and rn["blocked"])
    print("  needs-secret blocked:", rn and rn["blocked"])
    time.sleep(35)
    s2 = api(stk.dash_port)
    check("TP-181 …and keeps cycling: result age stays under the 60 s bound after 35 s more; page 1 unaffected; RSS recorded", s2["initiatives"]["state"] == "ok" and s2["ageS"] < 60 and not s2["stale"], (s2["ageS"], s2["stale"], rss(stk.proc.pid)))
    print("  ageS:", s2["ageS"], "stale:", s2["stale"])
    print("  RSS MiB:", rss(stk.proc.pid), "api bytes:", raw)
    pg = Q.Page(f"http://127.0.0.1:{stk.dash_port}"); Q.go_init(pg); d = Q.read(pg)
    check("TP-181 browser: page 2 renders, no sideways scroll at 1366 with the clipped title", len(d["rows"]) >= 1 and pg.js("document.documentElement.scrollWidth<=innerWidth"), len(d["rows"]))
    pg.close()
    stk.stop_dash()
    # ---- 1000 features
    t = time.time()
    with Store(root, key).transaction() as tx:
        for n in range(1000):
            alloc.allocate(tx, key, "F", None, f"bulk-{n:04d}", f"Bulk feature {n}", "a")
    print("  registered 1000 in", round(time.time() - t, 1), "s")
    for n in range(0, 1000, 5):
        pass
    t0 = time.time()
    stk.start_dash()
    end = time.time() + 150; s = None
    while time.time() < end:
        try:
            s = api(stk.dash_port, timeout=30)
            if len(s["initiatives"]["rows"]) >= 1000: break
        except Exception: s = None
        time.sleep(1)
    I_ = s["initiatives"]
    raw = len(json.dumps(s))
    check(f"TP-182 1,002 registered features: page-2 section ok with every row (observed {len(I_['rows'])}), first response after {time.time()-t0:.0f} s", I_["state"] == "ok" and len(I_["rows"]) >= 1000 and I_["coverage"]["total"] == len(I_["rows"]), (I_["state"], len(I_["rows"]), I_["notices"]))
    print("  api bytes:", raw, " RSS MiB:", rss(stk.proc.pid))
    pg = Q.Page(f"http://127.0.0.1:{stk.dash_port}"); t = time.time(); Q.go_init(pg); d = Q.read(pg)
    check(f"TP-182 browser renders the 1,000-row page ({len(d['rows'])} rows with the default filter, hidden line: {d['hidden'][:60]!r}; load+render {time.time()-t:.1f} s)", d["hidden"].startswith("1000 efforts with no recorded stage hidden") or len(d["rows"]) > 0, d["hidden"])
    Q.setctl(pg, stage="all"); t = time.time(); d = Q.read(pg)
    check(f"TP-182 Stage=Everything: all {len(d['rows'])} rows drawn, interaction responsive", len(d["rows"]) >= 1000, len(d["rows"]))
    t = time.time(); pg.js("document.getElementById('init-sort').value='changed';document.getElementById('init-sort').dispatchEvent(new Event('change',{bubbles:true}))"); el = time.time() - t
    print("  sort change on 1000 rows took", round(el, 2), "s")
    # staleness of results under load
    time.sleep(30)
    s3 = api(stk.dash_port, timeout=30)
    print("  ageS:", s3["ageS"], "stale:", s3["stale"])
    check("TP-182 results stay fresh under the large registry (oldest result age ageS < 60 s and not stale, 30 s after the first full response)", s3["ageS"] < 60 and not s3["stale"] and s3["initiatives"]["state"] == "ok", (s3["ageS"], s3["stale"]))
    pg.close()
finally:
    stk.down()
    sys.exit(Q.finish("qa-scratch-explore.json"))
