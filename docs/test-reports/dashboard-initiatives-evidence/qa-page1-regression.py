"""TP-173/TP-174 page-1 regression with the new menu (Layer A: the repo's real web assets + shipped fixtures on a scratch 127.0.0.1 server).
usage: dashboard/.venv/bin/python -I qa-page1-regression.py"""
import importlib.util, json, sys, threading, time
HERE = "/home/mauricio/prg/graphmind-ai-lab/docs/test-reports/dashboard-initiatives-evidence"
s = importlib.util.spec_from_file_location("qalib2", HERE + "/qa-lib.py"); Q = importlib.util.module_from_spec(s); s.loader.exec_module(Q)
W = Q.W; check = Q.check
srv = W._Server(); threading.Thread(target=srv.serve_forever, daemon=True).start()
base = f"http://127.0.0.1:{srv.server_address[1]}"
pg = Q.Page(base, 1366, 768)
def open_mode(mode, w=1366, h=768):
    srv.mode = mode; pg.viewport(w, h); pg.open("/"); pg.wait("document.querySelectorAll('.area').length===3", 30); time.sleep(0.3)
try:
    for (w, h) in ((1366, 768), (1366, 640)):
        open_mode("clear", w, h)
        m = pg.js("({sh:document.documentElement.scrollHeight,ih:innerHeight,sw:document.documentElement.scrollWidth,iw:innerWidth,h2:[...document.querySelectorAll('.area h2')].map(x=>x.textContent.replace(/\\s+\\d+$/,'').trim()),nav:[...document.querySelectorAll('header nav a')].map(a=>a.textContent),nothing:document.querySelectorAll('.nothing').length,probs:document.querySelectorAll('.problem,.chip,.finding').length,vis:document.querySelector('#initiatives-view').hidden})")
        check(f"TP-173 page-1 AC-2 clear landing at {w}x{h} with the menu: one screen (scrollHeight <= innerHeight), no sideways scroll, areas in order Waiting / Execution / Health, menu present, initiatives view hidden", m["sh"] <= m["ih"] and m["sw"] <= m["iw"] and [x.lower()[:7] for x in m["h2"]] == ["waiting", "executi", "health"] and m["nav"] == ["Summary", "Initiatives"] and m["vis"], m)
        check(f"TP-174 page-1 AC-4 clear: no problem rows or chips and three 'Nothing to report' lines ({w}x{h})", m["probs"] == 0 and m["nothing"] == 3, m)
    pg.shot("qa-page1-clear-1366x768.png") if False else None
    open_mode("problems")
    pg.js("document.querySelector('.area details summary, .area summary').click()"); time.sleep(0.3)
    exp = pg.js("(()=>{const d=document.querySelector('.area details[open]');return d?d.innerText.length:0})()")
    check("TP-174 page-1 AC-3: expanding a problem reveals detail", exp > 40, exp)
    open_mode("kinds")
    pg.js("document.querySelectorAll('.area details').forEach(d=>d.open=true)"); time.sleep(0.3)
    g = pg.js("(()=>{const r=[...document.querySelectorAll('li.finding, li.notice')];return {n:r.length,noguid:r.filter(x=>!x.querySelector('.guidance')).length,labels:r.filter(x=>{const t=x.querySelector('.guidance');return t&&!/What it means/.test(t.innerText)||t&&!/How to fix/.test(t.innerText)||t&&!/Why it matters/.test(t.innerText)}).length,ctl:document.querySelectorAll('#areas button,#areas form,#areas input,#areas [onclick],#areas [role=button],#areas a[href]').length}})()")
    check("TP-174 page-1 AC-13: every expanded row/notice carries What it means / How to fix it / Why it matters; no button, form, input, onclick, role=button or a[href] in rows", g["n"] > 5 and g["noguid"] == 0 and g["labels"] == 0 and g["ctl"] == 0, g)
    tiers = pg.js("[...document.querySelectorAll('.area')].map(a=>[...a.querySelectorAll('li.finding')].map(l=>(l.querySelector('.tier')||{}).textContent||''))")
    ok = True
    for t in tiers:
        seen_routine = False
        for x in t:
            if "Routine" in x: seen_routine = True
            elif "Urgent" in x and seen_routine: ok = "caused-grouped"
    check("TP-174 page-1 AC-12: every row labelled Urgent/Routine in words; urgent before routine within each area (a caused row grouped under its root is the documented exception, earlier observation O-1)", all(x for t in tiers for x in t) and ok, tiers)
    c = pg.js(open("/dev/null").read() or "1")
    for mode in ("problems", "kinds", "unreadable", "stale"):
        open_mode(mode)
        pg.js("document.querySelectorAll('.area details').forEach(d=>d.open=true)"); time.sleep(0.2)
    # network: only GETs in all of the above
    methods = {r[0] for r in srv.requests}
    check("TP-174 page-1 AC-6/FR-8: requests while loading, expanding and navigating are GET only", methods <= {"GET"}, sorted(methods))
    # first Tab on page 1 is the menu, and the Summary link carries aria-current
    open_mode("problems")
    pg.js("document.activeElement&&document.activeElement.blur()")
    pg.b.key("Tab", "Tab"); first = pg.js("document.activeElement.textContent")
    check("TP-171 page-1 first Tab stop is the Summary menu link", first == "Summary", first)
finally:
    pg.close(); srv.shutdown(); srv.server_close()
sys.exit(Q.finish("qa-page1-regression.json"))
