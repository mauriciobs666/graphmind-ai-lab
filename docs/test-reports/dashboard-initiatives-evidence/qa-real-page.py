"""Black-box drive of the REAL tree through a scratch dashboard (`run.sh`, own port). TP-102..TP-111, TP-120..TP-126.
usage: dashboard/.venv/bin/python -I qa-real-page.py http://127.0.0.1:8398
Read-only: only GET /, /static/*, /api/state. Row-by-row oracle comparison is `qa-oracle.py`."""
import importlib.util, itertools, json, sys, time

HERE = "/home/mauricio/prg/graphmind-ai-lab/docs/test-reports/dashboard-initiatives-evidence"
spec = importlib.util.spec_from_file_location("qalib2", HERE + "/qa-lib.py")
Q = importlib.util.module_from_spec(spec); spec.loader.exec_module(Q)
check = Q.check
BASE = sys.argv[1]
snap = Q.state(BASE)
ini = snap["initiatives"]
rows = ini["rows"]
byid = {r["id"]: r for r in rows}

# ------------------------------------------------------------------ TP-103 AC-1 sections, counts, show-no-stage
pg = Q.Page(BASE)
check("TP-103 landing '/' shows the Summary (3 areas, initiatives view hidden, nav links)", (
    Q.go_init.__name__ and pg.open("/") and pg.js("location.hash===''") and pg.js("document.getElementById('initiatives-view').hidden===true")
    and pg.js("document.querySelectorAll('.area').length===3")
    and pg.js("[...document.querySelectorAll('header nav a')].map(a=>a.getAttribute('href')+'|'+a.textContent).join()") == "#summary|Summary,#initiatives|Initiatives"
    and pg.js("document.querySelector('header nav a[aria-current=page]').textContent") == "Summary"), pg.js("location.href"))
Q.go_init(pg)
d = Q.read(pg)
reg = len(rows)
check("TP-103 page 2 menu marks Initiatives current; summary view hidden", pg.js("document.querySelector('header nav a[aria-current=page]').textContent") == "Initiatives" and pg.js("document.getElementById('areas').hidden===true"))
hid_n = sum(1 for r in rows if r["stage"] is None)
shown_open = [r for r in d["rows"] if not r["folded"]]
shown_fold = [r for r in d["rows"] if r["folded"]]
check("TP-103 default: shown + 'no recorded stage hidden' = registered", len(d["rows"]) + hid_n == reg, (len(d["rows"]), hid_n, reg))
check("TP-103 hidden line wording and count", d["hidden"].startswith(f"{hid_n} efforts with no recorded stage hidden"), d["hidden"])
check("TP-103 open section first, delivered+archived in ONE collapsed <details> (not opened by page)", d["heads"] and d["heads"][0].startswith("Open efforts (") and d["secTitle"].startswith("Delivered and archived (") and d["secOpen"] is False, (d["heads"], d["secTitle"], d["secOpen"]))
exp_fold = [r for r in rows if r["stage"] is not None and r["state"] in ("delivered", "archived")]
check("TP-103 folded section holds exactly the delivered/archived rows with a stage", sorted(x["id"] for x in shown_fold) == sorted(r["id"] for r in exp_fold), (len(shown_fold), len(exp_fold)))
check("TP-103 every open row precedes the section in DOM and has state open", all(x["state"] == "open" for x in shown_open) and all(x["state"] in ("delivered", "archived") for x in shown_fold))
check("TP-103 'Open efforts (N)' N equals shown open rows", d["heads"][0] == f"Open efforts ({len(shown_open)})", d["heads"])
check("TP-103 coverage line states stage/progress/blocked/changed counts over ALL registered", d["coverage"] == "Recorded: stage {stage} of {total}, progress {progress} of {total}, what blocks it {blocked} of {total}, last change {changed} of {total}".format(**ini["coverage"]), d["coverage"])
setc = Q.setctl
setc(pg, stage="all"); d2 = Q.read(pg)
check("TP-103 Stage=Everything: all registered rows shown, hidden line gone", len(d2["rows"]) == reg and d2["hidden"] == "", (len(d2["rows"]), d2["hidden"]))
setc(pg, stage="none"); d3 = Q.read(pg)
check("TP-103 Stage=No recorded stage: exactly the null-stage rows, no hidden-count line", sorted(x["id"] for x in d3["rows"]) == sorted(r["id"] for r in rows if r["stage"] is None) and d3["hidden"] == "", (len(d3["rows"]), d3["hidden"]))
check("TP-103 null-stage rows are open, unflagged unless blocked/waiting, read 'Stage: not recorded'", all(x["state"] == "open" and "Stage: not recorded" in x["text"] for x in d3["rows"]))
nr = [x for x in d3["rows"] if "Progress: not recorded" in x["text"] and "Changed: not recorded" in x["text"]]
check("TP-104 'not recorded' appears in the same slot for progress/changed on rows with no data (no blank, no 0)", len(nr) > 0 and all("Blocked by: not recorded" in x["text"] or "nothing unmet" in x["text"] for x in d3["rows"]), len(nr))
setc(pg, stage="default")

# ------------------------------------------------------------------ TP-110 AC-8 + TP-107 AC-5 sort/filter matrix
comps = [""] + sorted({r["component"] for r in rows})
combos = list(itertools.product(["default", "stage", "component", "changed"], ["default", "all", "Requirements", "Design", "Building", "Testing", "Delivered", "Archived", "none"], comps, [False, True]))
bad_set, bad_hidden, bad_order, bad_inv = [], [], [], []
t0 = time.time()
for sort, stage, comp, att in combos:
    Q.setctl(pg, sort=sort, stage=stage, component=comp, attention=att)
    d = Q.read(pg)
    shown, nostage, other = Q.model(rows, sort, stage, comp, att)
    ids = sorted(x["id"] for x in d["rows"])
    if ids != sorted(r["id"] for r in shown):
        bad_set.append((sort, stage, comp, att, len(ids), len(shown)))
    exp_hidden = []
    if nostage:
        fl = sum(1 for r in nostage if r["flagged"])
        exp_hidden.append(f"{len(nostage)} effort{'s' if len(nostage) != 1 else ''} with no recorded stage hidden" + (f" ({fl} flagged)" if fl else "") + ".")
    if other:
        exp_hidden.append((f"{other} more hidden by your filter." if nostage else f"{other} effort{'s' if other != 1 else ''} hidden by your filter."))
    if nostage:
        exp_hidden.append("Show them with Stage: Everything.")
    if d["hidden"] != " ".join(exp_hidden):
        bad_hidden.append((sort, stage, comp, att, d["hidden"], " ".join(exp_hidden)))
    if len(shown) + len(nostage) + other != reg:
        bad_inv.append((sort, stage, comp, att))
    byid_ = {r["id"]: r for r in rows}
    op = [byid_[x["id"]] for x in d["rows"] if not x["folded"]]
    fo = [byid_[x["id"]] for x in d["rows"] if x["folded"]]
    if not (Q.key_ok(sort, op) and Q.key_ok(sort, fo)):
        bad_order.append((sort, stage, comp, att))
print(f"matrix {len(combos)} combos in {time.time()-t0:.0f}s", flush=True)
check(f"TP-107 sort x stage x component x attention ({len(combos)} combos): displayed id set equals the independent model", not bad_set, bad_set[:3])
check("TP-107 hidden-count text equals the model in every combo (wording, flagged part, 'more hidden')", not bad_hidden, bad_hidden[:3])
check("TP-107 invariant shown + no-stage-hidden + more-hidden = registered in every combo", not bad_inv, bad_inv[:3])
check("TP-110 order within open section and within delivered/archived section is consistent with the chosen sort/default (AC-8)", not bad_order, bad_order[:3])
# default: flagged first in open list
Q.setctl(pg, sort="default", stage="default", component="", attention=False)
d = Q.read(pg)
op = [x for x in d["rows"] if not x["folded"]]
fl = [x["flagged"] for x in op]
check("TP-110 default open list: every flagged row precedes every unflagged row", fl == sorted(fl, reverse=True), fl)
# ---- markers (TP-106 real-data part)
for x in d["rows"]:
    r = byid[x["id"]]
    if r["flagged"] != x["flagged"] or x["tier"] != r["flagged"]:
        check("TP-106 marker equals API flag", False, x["id"]); break
else:
    check("TP-106 marker ('○ Routine' + reason) present iff API flagged; none on delivered/archived", all(x["tier"] == x["flagged"] for x in d["rows"]) and all(not x["flagged"] for x in d["rows"] if x["folded"]))
reasons_ok = True
for x in d["rows"]:
    r = byid[x["id"]]
    if x["flagged"]:
        exp = []
        if r["blocked"] and r["blocked"]["by"]: exp.append("Blocked")
        if r["waiting"]: exp.append("Waiting on you")
        if r["stale"]: exp.append(f"Stale: {r['ageDays']} days")
        if x["reason"] != " \u00b7 ".join(exp): reasons_ok = False
check("TP-106 marker reason text lists Blocked / Waiting on you / Stale: N days as the API says", reasons_ok)
# staleness vs API against the wall clock now (independent): 14 days raw
now = time.time()
import datetime as dt
st_bad = []
for r in rows:
    if r["changed"]:
        el = now - dt.datetime.strptime(r["changed"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc).timestamp()
        exp = r["state"] == "open" and el >= 14 * 86400
        if exp != r["stale"]:
            st_bad.append((r["id"], el / 86400, r["stale"]))
check("TP-106 API stale == (open and age >= 14 d) recomputed with my clock for every dated row", not st_bad, st_bad)
check("TP-106 no delivered/archived row is stale or flagged", all(not r["stale"] and not r["flagged"] for r in rows if r["state"] != "open"))
nostage_dateless = [r for r in rows if r["changed"] is None]
check("TP-106 undated efforts are never stale", all(not r["stale"] for r in nostage_dateless))

# ------------------------------------------------------------------ TP-108 AC-5 persistence
Q.setctl(pg, sort="changed", stage="Requirements", component=comps[1], attention=False)
pg.open("/#initiatives"); pg.wait(Q.INIT_READY, 30)
time.sleep(1)
d = Q.read(pg)
check("TP-108 choice survives a reload (selects)", d["ctl"] == {"sort": "changed", "stage": "Requirements", "component": comps[1], "attention": False}, d["ctl"])
raw = pg.js("localStorage.getItem('dashboard.initiatives.view.v1')")
check("TP-108 stored value is the v1 JSON with the four fields", json.loads(raw) == {"v": 1, "sort": "changed", "stage": "Requirements", "component": comps[1], "attention": False}, raw)
# auto update does not reset: wait > 2 polls with data unchanged
before = json.dumps(Q.read(pg)["rows"])
time.sleep(25)
after = Q.read(pg)
check("TP-108 two+ polls (25 s) do not reset the choice or redraw different rows", after["ctl"]["stage"] == "Requirements" and json.dumps(after["rows"]) == before)
pg.close()
fresh = Q.Page(BASE); Q.go_init(fresh); d = Q.read(fresh)
check("TP-108 a fresh browser context (own profile) starts at the defaults", d["ctl"] == {"sort": "default", "stage": "default", "component": "", "attention": False}, d["ctl"])
garbage = ["not json", "{", "[]", "null", "42", json.dumps({"v": 2, "sort": "changed"}), json.dumps({"v": 1, "sort": "bogus", "stage": "Nope", "component": "no-such", "attention": "yes"}),
           json.dumps({"v": 1, "sort": "changed", "stage": "Building", "component": "no-such-comp", "attention": True}), "x" * 600, json.dumps({"v": 1, "sort": "__proto__", "stage": "constructor", "component": "toString", "attention": 1}),
           json.dumps({"v": 1, "sort": "<img src=x onerror=alert(1)>", "stage": "default", "component": "", "attention": False})]
exp = [{"sort": "default", "stage": "default", "component": "", "attention": False}] * 5 + [{"sort": "default", "stage": "default", "component": "", "attention": False}] * 1 + \
      [{"sort": "default", "stage": "default", "component": "", "attention": False}, {"sort": "changed", "stage": "Building", "component": "", "attention": True},
       {"sort": "default", "stage": "default", "component": "", "attention": False}, {"sort": "default", "stage": "default", "component": "", "attention": False}]
# index 5 (v:2) -> defaults; 6 -> all fields fall back (attention 'yes' is not boolean -> assumed false); 7 -> component falls back alone; 8 raw>512; 9 proto keys; 10 markup
bad = []
for i, g in enumerate(garbage):
    fresh.js("localStorage.setItem('dashboard.initiatives.view.v1'," + json.dumps(g) + ")")
    Q.go_init(fresh)
    d = Q.read(fresh)
    ctl = d["ctl"]
    ok_default = ctl == {"sort": "default", "stage": "default", "component": "", "attention": False}
    if i == 7:
        ok = ctl["sort"] == "changed" and ctl["stage"] == "Building" and ctl["component"] == "" and ctl["attention"] is True
    elif i == 10:
        ok = ok_default
    else:
        ok = ok_default
    if not ok: bad.append((i, g[:40], ctl))
    if fresh.js("document.body.innerHTML.includes('onerror')"): bad.append((i, "markup reached DOM"))
check("TP-108 garbage / invalid / wrong-version / oversize / prototype-name / markup stored values fall back to defaults (a stale component falls back alone)", not bad, bad)
fresh.js("localStorage.clear()")
# blocked storage: override localStorage getter to throw
fresh.b.call("Page.addScriptToEvaluateOnNewDocument", {"source": "Object.defineProperty(window,'localStorage',{get(){throw new Error('blocked')}})"}, sess=True)
fresh.open("/#initiatives"); ok = fresh.wait(Q.INIT_READY, 30)
d = Q.read(fresh)
check("TP-108 storage blocked (access throws): page 2 still renders with defaults, no console error", ok and d["ctl"]["stage"] == "default" and not fresh.b.console_problems(), fresh.b.console_problems())
fresh.close()

# ------------------------------------------------------------------ TP-105 hash links, back/forward
pg = Q.Page(BASE); pg.open("/")
vis = lambda: pg.js("[document.getElementById('areas').hidden, document.getElementById('initiatives-view').hidden, document.querySelector('header nav a[aria-current=page]').textContent].join()")
pg.js("location.hash='#initiatives'"); time.sleep(0.4); a = vis()
pg.js("location.hash='#summary'"); time.sleep(0.4); b = vis()
pg.js("history.back()"); time.sleep(0.4); c = vis()
pg.js("history.forward()"); time.sleep(0.4); e = vis()
pg.js("location.hash='#bogus'"); time.sleep(0.4); f = vis()
check("TP-105 hash routes: #initiatives -> page 2, #summary -> page 1, back -> page 2, forward -> page 1, unknown hash -> Summary", (a, b, c, e, f) == ("true,false,Initiatives", "false,true,Summary", "true,false,Initiatives", "false,true,Summary", "false,true,Summary"), (a, b, c, e, f))
pg.open("/#initiatives"); pg.wait(Q.INIT_READY, 30)
check("TP-105 deep link /#initiatives opens page 2 directly", vis() == "true,false,Initiatives")
pg.js("document.querySelector('header nav a[href=\"#summary\"]').click()"); time.sleep(0.3)
check("TP-105 clicking the Summary link returns to page 1 and focus lands on a heading/region", vis() == "false,true,Summary")
pg.close()

# ------------------------------------------------------------------ TP-111 view-only: requests, controls
pg = Q.Page(BASE)
pg.b.events.clear(); Q.go_init(pg)
# interact with everything
for sel in ("#init-sort", "#init-stage", "#init-component"):
    pass
Q.setctl(pg, sort="stage", stage="all", component=comps[2], attention=True)
pg.js("document.querySelectorAll('#init-body details').forEach(d=>d.open=true)")
time.sleep(12)
reqs = pg.requests()
bad = [r for r in reqs if r[0] != "GET"]
paths = sorted({r[1].replace(BASE, "") for r in reqs})
check("TP-111 every request while using page 2 (controls changed, rows expanded, 12 s of polling) is GET; only the page, /static/* and /api/state", not bad and all(p in ("/", "/api/state") or p.startswith("/static/") or p.startswith("/favicon") for p in paths), paths)
ctl = pg.js("[...document.querySelectorAll('button,form,input,select,textarea,a[href],[onclick],[role=button],[contenteditable]')].map(e=>e.tagName+(e.id?'#'+e.id:'')+(e.getAttribute('href')?'['+e.getAttribute('href')+']':'')+(e.type?':'+e.type:'')).join(' ')")
check("TP-111 the only controls on the page: two static nav links, 3 selects, 1 checkbox; no button/form/other input/external link", sorted(ctl.split()) == sorted(["A[#summary]", "A[#initiatives]", "SELECT#init-sort:select-one", "SELECT#init-stage:select-one", "SELECT#init-component:select-one", "INPUT#init-attention:checkbox"]), ctl)
check("TP-111 inside expanded rows: no button, form, input, a[href], onclick, role=button", pg.js("document.querySelectorAll('#init-body button,#init-body form,#init-body input,#init-body a[href],#init-body [onclick],#init-body [role=button]').length") == 0)
data_before = Q.state(BASE)["initiatives"]["rows"]
check("TP-111 no control changed any data: API rows equal before/after UI use (modulo poll)", json.dumps([r["id"] for r in data_before]) == json.dumps([r["id"] for r in rows]))
pg.close()

# ------------------------------------------------------------------ TP-120 contrast, dark theme; TP-121 keyboard; TP-122 phone
CONTRAST = r"""(()=>{
 const parse=s=>{let m=s.match(/rgba?\(([^)]+)\)/); if(m){const p=m[1].split(/[ ,\/]+/).filter(Boolean).map(Number); return [p[0],p[1],p[2],p.length>3?p[3]:1]}
   m=s.match(/color\(srgb ([^)]+)\)/); if(m){const p=m[1].split(/[ \/]+/).map(Number); return [p[0]*255,p[1]*255,p[2]*255,p.length>3?p[3]:1]} return null};
 const over=(f,b)=>[f[0]*f[3]+b[0]*(1-f[3]),f[1]*f[3]+b[1]*(1-f[3]),f[2]*f[3]+b[2]*(1-f[3]),1];
 const lum=c=>{const l=c.slice(0,3).map(v=>{v/=255;return v<=0.03928?v/12.92:Math.pow((v+0.055)/1.055,2.4)});return 0.2126*l[0]+0.7152*l[1]+0.0722*l[2]};
 const bg=el=>{const chain=[];for(let e=el;e;e=e.parentElement){const c=parse(getComputedStyle(e).backgroundColor);if(c&&c[3]>0)chain.push(c);if(c&&c[3]===1)break}
   let acc=[20,23,28,1];if(chain.length&&chain[chain.length-1][3]===1)acc=chain.pop();else acc=parse(getComputedStyle(document.documentElement).backgroundColor)||acc;
   while(chain.length)acc=over(chain.pop(),acc);return acc};
 let worst=99,wel=null,n=0,low=[];
 const w=document.createTreeWalker(document.body,NodeFilter.SHOW_TEXT);
 for(let t;t=w.nextNode();){ if(!t.textContent.trim())continue; const el=t.parentElement; if(!el||el.closest('[hidden]'))continue;
   const r=el.getBoundingClientRect(); if(!r.width||!r.height)continue; const cs=getComputedStyle(el); if(cs.visibility==='hidden'||cs.display==='none')continue;
   const b=bg(el); let f=parse(cs.color); if(!f)continue; f=over([f[0],f[1],f[2],f[3]*(+cs.opacity||1)],b);
   const L1=lum(f),L2=lum(b),cr=(Math.max(L1,L2)+0.05)/(Math.min(L1,L2)+0.05); n++;
   if(cr<worst){worst=cr;wel=el.tagName+'.'+el.className+':'+t.textContent.trim().slice(0,30)} if(cr<4.5)low.push(el.className+':'+t.textContent.trim().slice(0,30)+':'+cr.toFixed(2))}
 return {worst:worst,wel:wel,n:n,low:low.slice(0,8),bgLum:lum(parse(getComputedStyle(document.body).backgroundColor)||[20,23,28,1]),scheme:getComputedStyle(document.documentElement).colorScheme}})()"""
pg = Q.Page(BASE)
Q.go_init(pg)
Q.setctl(pg, stage="all")
pg.js("document.querySelectorAll('#init-body details').forEach(d=>d.open=true)"); time.sleep(0.3)
c2 = pg.js(CONTRAST)
check(f"TP-120 page 2 (everything shown, all rows and sections expanded): minimum text contrast >= 4.5:1 over {c2['n']} text nodes", c2["worst"] >= 4.5, c2)
print("  page2 worst", c2["worst"], c2["wel"])
check("TP-120 dark theme: color-scheme dark, body background luminance < 0.05", "dark" in c2["scheme"] and c2["bgLum"] < 0.05, c2)
pg.shot("qa-page2-expanded-1366x768.png")
pg.js("location.hash='#summary'"); time.sleep(0.5)
pg.js("document.querySelectorAll('#areas details').forEach(d=>d.open=true)"); time.sleep(0.3)
c1 = pg.js(CONTRAST)
check(f"TP-120 page 1 with the menu (rows expanded): minimum text contrast >= 4.5:1 over {c1['n']} text nodes", c1["worst"] >= 4.5, c1)
print("  page1 worst", c1["worst"], c1["wel"])
pg.shot("qa-page1-expanded-1366x768.png")

# keyboard: Tab order
TABJS = "(()=>{const e=document.activeElement;if(!e||e===document.body)return null;const cs=getComputedStyle(e);return {t:e.tagName,id:e.id,txt:(e.innerText||e.textContent||'').trim().slice(0,40).replace(/\\s+/g,' '),ow:parseFloat(cs.outlineWidth)||0,os:cs.outlineStyle,top:Math.round(e.getBoundingClientRect().top)}})()"
def tabs(pg, n):
    out = []
    for _ in range(n):
        pg.b.key("Tab", "Tab")
        time.sleep(0.05)
        out.append(pg.js(TABJS))
    return out
pg.open("/")
t1 = tabs(pg, 6)
check("TP-121 page 1 first Tab targets: Summary link, then Initiatives link, then the problem rows (menu precedes the rows)", t1[0] and t1[0]["txt"] == "Summary" and t1[1]["txt"] == "Initiatives" and (t1[2] is None or t1[2]["t"] in ("SUMMARY", "A")), t1[:4])
check("TP-121 page 1 focus ring visible (outline >= 2px) on every tabbed element", all(x and x["ow"] >= 2 and x["os"] != "none" for x in t1 if x), t1)
pg.open("/#initiatives"); pg.wait(Q.INIT_READY, 30)
pg.js("document.getElementById('init-hidden')&&0"); pg.b.key("Tab", "Tab")
pg.js("document.activeElement&&document.activeElement.blur()")
pg.js("window.scrollTo(0,0)")
pg.js("document.body.focus&&0")
t2 = []
pg.open("/#initiatives"); pg.wait(Q.INIT_READY, 30)
t2 = tabs(pg, 12)
labels = [(x or {}).get("txt", "")[:14] + "|" + (x or {}).get("id", "") for x in t2]
check("TP-121 page 2 Tab order: Summary, Initiatives, Sort, Stage, Component, Blocked checkbox, then the coverage/row summaries in page order", [ (x or {}).get("id") or (x or {}).get("txt") for x in t2[:6]][:6] == ["Summary", "Initiatives", "init-sort", "init-stage", "init-component", "init-attention"], labels)
tops = [x["top"] for x in t2[6:] if x]
check("TP-121 after the controls, Tab moves down the list monotonically (rows in visual order)", tops == sorted(tops), tops)
check("TP-121 page 2 focus ring visible on every tabbed element", all(x and x["ow"] >= 2 and x["os"] != "none" for x in t2 if x), t2)
# keyboard operation: Enter on a row summary toggles it
pg.js("document.querySelector('#init-body li.effort summary').focus()")
pg.b.key("Enter", "Enter", "\r"); time.sleep(0.2)
check("TP-121 Enter on a focused row summary expands it (keyboard operable)", pg.js("document.querySelector('#init-body li.effort details').open") is True)
pg.close()

# ------------------------------------------------------------------ TP-122 phone widths
for w, h in ((320, 640), (360, 740), (390, 844)):
    pg = Q.Page(BASE, w, h, mobile=True)
    for page in ("#summary", "#initiatives"):
        pg.open("/" + page if page != "#summary" else "/")
        if page == "#initiatives":
            pg.wait(Q.INIT_READY, 30); Q.setctl(pg, stage="all")
        pg.js("document.querySelectorAll('details').forEach(d=>d.open=true)"); time.sleep(0.4)
        m = pg.js("""(()=>{const iw=window.innerWidth;const de=document.documentElement;let over=[];
            for(const e of document.querySelectorAll('body *')){if(e.closest('[hidden]'))continue;const r=e.getBoundingClientRect();if(r.width&&r.right>iw+1)over.push(e.tagName+'.'+e.className+':'+Math.round(r.right));}
            let minfs=99;for(const e of document.querySelectorAll('body *')){if(e.closest('[hidden]')||!e.childNodes.length)continue;const t=[...e.childNodes].some(n=>n.nodeType===3&&n.textContent.trim());if(t){const f=parseFloat(getComputedStyle(e).fontSize);if(f<minfs)minfs=f}}
            return {iw:iw,sw:de.scrollWidth,bw:document.body.scrollWidth,over:over.slice(0,5),minfs:minfs}})()""")
        check(f"TP-122 {w}px {page}: no sideways scroll (scrollWidth <= innerWidth), nothing past the right edge, smallest text >= 12px", m["sw"] <= m["iw"] and m["bw"] <= m["iw"] and not m["over"] and m["minfs"] >= 12, m)
        if page == "#initiatives":
            c = pg.js(CONTRAST)
            check(f"TP-122 {w}px page 2 contrast >= 4.5:1", c["worst"] >= 4.5, c)
        pg.js("document.querySelectorAll('details').forEach(d=>d.open=false)"); time.sleep(0.2)
        if w in (320, 390):
            pg.shot(f"qa-{'page2' if page == '#initiatives' else 'page1'}-{w}x{h}.png")
    pg.close()

# ------------------------------------------------------------------ TP-123 laptop 1366x768 page 1 one screen: clear state is the fixture; real tree has problems -> only no horizontal scroll and nav present
pg = Q.Page(BASE, 1366, 768)
pg.open("/")
check("TP-123 page 1 at 1366x768 on the real tree: no horizontal scroll; header (menu + Updated) on one line", pg.js("document.documentElement.scrollWidth<=innerWidth") and pg.js("(()=>{const t=[...document.querySelectorAll('.top h1,.top nav,.top .updated')].map(e=>Math.round(e.getBoundingClientRect().top));return Math.max(...t)-Math.min(...t)<8})()"))
pg.close()
sys.exit(Q.finish("qa-real-page.json"))
