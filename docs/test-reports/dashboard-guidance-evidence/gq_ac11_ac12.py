"""AC-11 (contrast of expanded text + pseudo-elements, dark theme, one-screen laptop fit) and AC-12 (urgency labels, lead length, order) regressions.
Contrast: pixel method (screenshot, bg = modal colour per text rect, fg = farthest) AND computed-style method with alpha compositing, pseudo-elements incl.
Usage: dashboard/.venv/bin/python -I gq_ac11_ac12.py"""
import sys, os, re, json, time, base64, zlib, struct, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gqlib import *
src = (REPO / "docs/test-reports/dashboard-evidence/tp_restyle.py").read_text()
ns = {"zlib": zlib, "struct": struct, "base64": base64, "collections": collections, "time": time}
exec(src[src.index("def png(data):"):src.index("def audits(ch):")].replace("TEXT_JS", "TEXT_JS"), ns)  # QA's own earlier pixel-contrast helpers (restyle round)
ratio = ns["ratio"]; png_decode = ns["png"]; TEXT_JS = ns["TEXT_JS"]

def measure_contrast(ch, w, h, label):
    """Pixel method, per element: scroll each new-guidance text element (dt, dd, p, .cmd, glyph-bearing summaries, banner text) into the middle of the
    viewport, take its live viewport rect, screenshot, bg = modal pixel, fg = farthest pixel. (Whole-page captures of an ~8000 px page misalign.)"""
    n = ch.js("(window.__els = [...document.querySelectorAll('.guidance dt, .guidance dd, .guidance p, .guidance .cmd, .tier, .lead, .secondary, #banner summary, details dl:not(.guidance) dt, details dl:not(.guidance) dd')].filter(e=>e.offsetParent!==null && e.textContent.trim())).length")
    res = []
    for i in range(n):
        ch.js("window.__els[%d].scrollIntoView({block:'center',behavior:'instant'})" % i); time.sleep(0.12)
        r = ch.js("(()=>{const e=window.__els[%d];const rg=document.createRange();rg.selectNodeContents(e);const q=[...rg.getClientRects()].filter(q=>q.width>12&&q.height>2);return q.map(q=>({x:q.left,y:q.top,w:q.width,h:q.height,t:e.textContent.trim().slice(0,40),tag:e.tagName+'.'+e.className}))})()" % i)
        if not r: continue
        W, H, bpp, rows = png_decode(base64.b64decode(ch.cmd("Page.captureScreenshot", format="png")["data"]))
        for q in r:
            cnt = collections.Counter()
            for yy in range(max(0, int(q["y"])), min(H, int(q["y"] + q["h"]) + 1)):
                row = rows[yy]
                for xx in range(max(0, int(q["x"])), min(W, int(q["x"] + q["w"]) + 1)): cnt[(row[xx*bpp], row[xx*bpp+1], row[xx*bpp+2])] += 1
            if len(cnt) < 2: continue
            bg = cnt.most_common(1)[0][0]; fg = max(cnt, key=lambda c: ratio(c, bg))
            res.append({"text": q["t"], "tag": q["tag"], "ratio": round(ratio(fg, bg), 2), "fg": fg, "bg": bg})
    ch.js("window.scrollTo(0,0)")
    bad = [x for x in res if x["ratio"] < 4.5]
    return {"n_text_rects": len(res), "min_ratio": min((x["ratio"] for x in res), default=None), "below_4_5": bad[:12], "n_below": len(bad)}

d = FixtureDash(); page = Page(1366, 768)
checks = []
def check(name, cond, info=None):
    checks.append({"name": name, "ok": bool(cond), "info": info}); print(("PASS " if cond else "FAIL ") + name, "" if cond else str(info)[:500], flush=True)
OPEN = "document.querySelectorAll('details').forEach(x=>x.open=true)"
PSEUDO_JS = """(()=>{
const parse=c=>{const m=c.match(/rgba?\\(([\\d.]+), ([\\d.]+), ([\\d.]+)(?:, ([\\d.]+))?/);return m?[+m[1],+m[2],+m[3],m[4]===undefined?1:+m[4]]:null};
const over=(f,b)=>[0,1,2].map(i=>f[i]*f[3]+b[i]*(1-f[3]));
const bgOf=e=>{const stack=[];for(let n=e;n;n=n.parentElement){const c=parse(getComputedStyle(n).backgroundColor);if(c&&c[3]>0){stack.push(c);if(c[3]===1)break}}
 let b=[0,0,0];for(const c of stack.reverse())b=over(c,b);return b};
const lum=c=>{const f=v=>{v/=255;return v<=0.03928?v/12.92:Math.pow((v+0.055)/1.055,2.4)};return .2126*f(c[0])+.7152*f(c[1])+.0722*f(c[2])};
const rat=(a,b)=>{const x=lum(a),y=lum(b);return (Math.max(x,y)+.05)/(Math.min(x,y)+.05)};
const out={pseudo:[],text:[]};
for(const e of document.querySelectorAll('body *')){const cs=getComputedStyle(e);if(cs.display==='none'||e.closest('details:not([open])>:not(summary)'))continue;
 for(const ps of ['::before','::after']){const p=getComputedStyle(e,ps);if(p.content&&p.content!=='none'&&p.content!=='normal'&&p.content!=='""'&&p.display!=='none'){
   let fg=parse(p.color);const bg=bgOf(e);const fgc=over(fg,bg);out.pseudo.push({el:e.tagName+'.'+e.className,ps,content:p.content,ratio:+rat(fgc,bg).toFixed(2)})}}
 if([...e.childNodes].some(n=>n.nodeType===3&&n.textContent.trim())){const fg=parse(cs.color);const bg=bgOf(e);out.text.push({el:e.tagName+'.'+e.className,t:e.textContent.trim().slice(0,30),ratio:+rat(over(fg,bg),bg).toFixed(2)})}}
return out})()"""

# ---- AC-11
for name in ("kinds", "kinds_unreadable", "stale", "drift"):
    d.snap = fixture(name); assert page.load(d.url); page.js(OPEN); time.sleep(0.4)
    px = measure_contrast(page, 1366, 768, name)
    cs = page.js(PSEUDO_JS)
    low_t = [x for x in cs["text"] if x["ratio"] < 4.5]; low_p = [x for x in cs["pseudo"] if x["ratio"] < 4.5]
    check(f"AC-11 [{name}] all expanded: pixel contrast min {px['min_ratio']} over {px['n_text_rects']} text rects >= 4.5", px["n_below"] == 0 and px["n_text_rects"] > 5, px["below_4_5"][:4])
    check(f"AC-11 [{name}] computed contrast: {len(cs['text'])} text elements, min {min(x['ratio'] for x in cs['text'])}; {len(cs['pseudo'])} pseudo-element glyphs, min {min([x['ratio'] for x in cs['pseudo']] or [99])} >= 4.5", not low_t and not low_p, (low_t[:3], low_p[:3]))
    page.png(EVID_NEW / f"shots/ac11-{name}-expanded-1366x768.png") if name in ("kinds", "drift") else None
    if name == "kinds":
        glyphs = sorted({(x["el"], x["ps"], x["content"]) for x in cs["pseudo"]}); print("  pseudo kinds:", glyphs[:12])
        gl = {x["el"].split(".")[-1] for x in cs["pseudo"]}
bg = page.js("(()=>{const m=getComputedStyle(document.body).backgroundColor.match(/\\d+/g).map(Number);return m})()")
check("AC-11 dark theme: body background luminance very low", sum(bg[:3]) / 3 < 40, bg)
# one-screen laptop fit, clear landing view, 1366x768 and also with the Coverage line closed
d.snap = fixture("clear"); page.load(d.url); time.sleep(0.5)
fit = page.js("({sh:document.scrollingElement.scrollHeight, ih:innerHeight, sw:document.scrollingElement.scrollWidth, iw:innerWidth, h2:[...document.querySelectorAll('h2')].map(x=>x.textContent.trim())})")
check("AC-11/FR-2 clear landing view fits 1366x768 without scrolling, 3 areas in order", fit["sh"] <= fit["ih"] and fit["sw"] <= fit["iw"] and [h.split("\n")[0] for h in fit["h2"]][:3] == ["Waiting on you", "Execution", "Health"], fit)
page.png(EVID_NEW / "shots/ac11-clear-1366x768.png")
# ---- AC-12
TIER = {"service-unhealthy": "urgent", "source-unreadable": "urgent", "graph-drift": "urgent", "question": "urgent", "unplanned-requirement": "routine", "needs-changes": "routine", "blocked-unit": "routine", "blocked-item": "routine", "test-seams-enabled": "urgent"}  # FR-14; a kind not listed = urgent (test-seams is not listed)
for name in ("kinds", "kinds_unreadable", "problems", "unreadable", "stale", "drift", "golden"):
    snap = fixture(name); d.snap = snap; page.load(d.url)
    rows = page.js("""[...document.querySelectorAll('li.finding, li.notice')].map(li=>({id:li.dataset.id||null,kind:li.dataset.kind||'notice',cls:li.className,area:li.closest('section').dataset.area,
      tier:(li.querySelector('.tier')||{}).textContent||null, lead:(li.querySelector('.lead')||{}).textContent||null, sec:(li.querySelector('.secondary')||{}).textContent||null,
      leadFs:li.querySelector('.lead')?parseFloat(getComputedStyle(li.querySelector('.lead')).fontSize):0, secFs:li.querySelector('.secondary')?parseFloat(getComputedStyle(li.querySelector('.secondary')).fontSize):0,
      top:li.getBoundingClientRect().top+scrollY, hidden:li.offsetParent===null}))""")
    byid = {f["id"]: f for a in snap["areas"] for f in a["findings"]}
    bad = []
    for r in rows:
        if r["tier"] is None or r["lead"] is None: bad.append(("missing tier/lead", r)); continue
        if r["id"] in byid:
            f = byid[r["id"]]; exp = "routine" if f["cause"] else TIER.get(f["kind"], "urgent")
            if exp not in r["cls"] or ("Urgent" if exp == "urgent" else "Routine") not in r["tier"]: bad.append(("tier", exp, r["tier"], f["kind"]))
        else:  # notice: an unreadable source is urgent
            if "Urgent" not in r["tier"]: bad.append(("notice tier", r["tier"]))
        if r["sec"] and len(r["lead"]) > 80: bad.append(("lead>80", len(r["lead"]), r["lead"]))
        if r["sec"] and not (r["secFs"] < r["leadFs"]): bad.append(("secondary not smaller", r["secFs"], r["leadFs"]))
    check(f"AC-12 [{name}] {len(rows)} rows: urgency label per FR-14 (words, not colour only), lead <=80, secondary smaller", rows and not bad or (not rows and name in ()), bad[:3])
    order_bad = []
    for ar in ("waiting", "execution", "health"):
        seq = [r for r in rows if r["area"] == ar and not r["hidden"] and "caused" not in r["cls"]]
        seq.sort(key=lambda r: r["top"]); t = [("Urgent" in (r["tier"] or "")) for r in seq]
        if t != sorted(t, reverse=True): order_bad.append((ar, t))
    check(f"AC-12 [{name}] urgent rows sort before routine rows in every area", not order_bad, order_bad)
check("console clean", page.console_problems() == [], page.console_problems())
write_json("ac11_ac12.json", {"checks": checks, "head": HEAD_SHA})
print("TOTAL", len(checks), "FAIL", sum(not c["ok"] for c in checks))
page.close(); d.close()
