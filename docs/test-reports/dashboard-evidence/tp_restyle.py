"""Restyle round (FR-13/FR-14, AC-11/AC-12), black-box. Own CDP driver; contrast measured from SCREENSHOT PIXELS (stdlib PNG decode) and cross-checked
with Chromium's own Audits.checkContrast - NOT from computed styles like the dev tests. Output: restyle.json, qa-*.png under $QA_OUT."""
import json, sys, time, zlib, struct, base64, os, signal, collections, socket, re, subprocess
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from qalib import *
import tp_trees
FROZEN_MS = 1766221200000
PIN = ("(() => { const R = Date; const T = %d; class D extends R { constructor(...a) { a.length ? super(...a) : super(T); } static now() { return T; } } window.Date = D; })();" % FROZEN_MS)
SIZES = [(1366, 768), (1280, 720)]

def png(data):
    p = 8; idat = b""; w = h = ct = 0
    while p < len(data):
        n, typ = struct.unpack(">I4s", data[p:p+8]); body = data[p+8:p+8+n]; p += 12 + n
        if typ == b"IHDR": w, h, bd, ct = struct.unpack(">IIBB", body[:10]); assert bd == 8 and body[12] == 0
        elif typ == b"IDAT": idat += body
    bpp = 4 if ct == 6 else 3; raw = zlib.decompress(idat); stride = w * bpp; rows = []; prev = bytearray(stride); q = 0
    for _ in range(h):
        ft = raw[q]; line = bytearray(raw[q+1:q+1+stride]); q += 1 + stride
        if ft == 1:
            for i in range(bpp, stride): line[i] = (line[i] + line[i-bpp]) & 255
        elif ft == 2:
            for i in range(stride): line[i] = (line[i] + prev[i]) & 255
        elif ft == 3:
            for i in range(stride): line[i] = (line[i] + ((line[i-bpp] if i >= bpp else 0) + prev[i]) // 2) & 255
        elif ft == 4:
            for i in range(stride):
                a = line[i-bpp] if i >= bpp else 0; b = prev[i]; c = prev[i-bpp] if i >= bpp else 0; pa = abs(b-c); pb = abs(a-c); pc = abs(a+b-2*c)
                line[i] = (line[i] + (a if pa <= pb and pa <= pc else (b if pb <= pc else c))) & 255
        rows.append(line); prev = line
    return w, h, bpp, rows

def lum(c):
    f = lambda v: (v/255/12.92) if v/255 <= 0.03928 else (((v/255)+0.055)/1.055) ** 2.4
    return 0.2126*f(c[0]) + 0.7152*f(c[1]) + 0.0722*f(c[2])
def ratio(a, b):
    la, lb = lum(a), lum(b); hi, lo = max(la, lb), min(la, lb); return (hi+0.05)/(lo+0.05)
def oklab_chroma(rgb):
    r, g, b = [(v/255/12.92) if v/255 <= 0.04045 else (((v/255)+0.055)/1.055) ** 2.4 for v in rgb]
    l = 0.4122214708*r + 0.5363325363*g + 0.0514459929*b; m = 0.2119034982*r + 0.6806995451*g + 0.1073969566*b; s = 0.0883024619*r + 0.2817188376*g + 0.6299787005*b
    l, m, s = l ** (1/3), m ** (1/3), s ** (1/3)
    A = 1.9779984951*l - 2.4285922050*m + 0.4505937099*s; B = 0.0259040371*l + 0.7827717662*m - 0.8086757660*s
    return (A*A + B*B) ** 0.5

TEXT_JS = """(()=>{const out=[];const w=document.createTreeWalker(document.body,NodeFilter.SHOW_TEXT);let n;
while(n=w.nextNode()){const t=n.textContent.trim();if(!t)continue;const p=n.parentElement;if(!p||p.closest('[hidden]')||p.closest('details:not([open])>:not(summary)'))continue;
const cs=getComputedStyle(p);if(cs.visibility==='hidden'||cs.display==='none')continue;const r=document.createRange();r.selectNodeContents(n);
for(const q of r.getClientRects()){if(q.width<2||q.height<2)continue;out.push({t:t.slice(0,40),x:q.left+scrollX,y:q.top+scrollY,w:q.width,h:q.height,fs:parseFloat(cs.fontSize),fw:cs.fontWeight,tag:p.tagName+(p.className?'.'+p.className:'')});}}
return out})()"""

def measure_contrast(ch, w, h, label):
    """Pixel method: for each text rect, background = most common pixel, foreground = pixel farthest in contrast. Min 4.5:1 for all text (no large-text exemption)."""
    full = ch.js("document.documentElement.scrollHeight")
    ch.set_viewport(w, max(h, full)); time.sleep(0.5)
    rects = ch.js(TEXT_JS)
    data = base64.b64decode(ch.cmd("Page.captureScreenshot", format="png")["data"]); W, H, bpp, rows = png(data)
    res = []
    for r in rects:
        x0, y0 = max(0, int(r["x"])), max(0, int(r["y"])); x1, y1 = min(W, int(r["x"] + r["w"]) + 1), min(H, int(r["y"] + r["h"]) + 1)
        cnt = collections.Counter()
        for y in range(y0, y1):
            row = rows[y]
            for x in range(x0, x1): cnt[(row[x*bpp], row[x*bpp+1], row[x*bpp+2])] += 1
        if len(cnt) < 2: continue
        bg = cnt.most_common(1)[0][0]; fg = max(cnt, key=lambda c: ratio(c, bg)); rt = ratio(fg, bg)
        res.append({"text": r["t"], "tag": r["tag"], "fs": r["fs"], "ratio": round(rt, 2), "fg": fg, "bg": bg})
    ch.set_viewport(w, h)
    bad = [x for x in res if x["ratio"] < 4.5]
    return {"label": label, "viewport": [w, h], "n_text_rects": len(res), "min_ratio": min((x["ratio"] for x in res), default=None), "below_4_5": bad[:12], "n_below": len(bad)}

def audits(ch):
    try:
        return _audits(ch)
    except RuntimeError as e:
        return f"unavailable in this Chromium: {e}"

def _audits(ch):
    ch.events.clear(); ch.cmd("Audits.enable"); ch.cmd("Audits.checkContrast", reportAAA=False); time.sleep(2.5)
    try: ch.cmd("Page.enable")
    except Exception: pass
    iss = [e for e in ch.events if e.get("method") == "Audits.issueAdded" and e["params"]["issue"].get("code") == "ContrastIssue"]
    ch.cmd("Audits.disable")
    return [{"ratio": i["params"]["issue"]["details"]["contrastIssueDetails"].get("contrastRatio"), "threshold": i["params"]["issue"]["details"]["contrastIssueDetails"].get("thresholdAA")} for i in iss]

def style_audit(ch):
    return ch.js("""(()=>{const fam=new Set(),fs=new Set(),bad=[];const sp=['paddingTop','paddingRight','paddingBottom','paddingLeft','marginTop','marginRight','marginBottom','marginLeft','rowGap','columnGap'];
for(const e of document.querySelectorAll('body, body *')){const c=getComputedStyle(e);if(c.display==='none')continue;fam.add(c.fontFamily);if(e.childNodes.length&&[...e.childNodes].some(n=>n.nodeType===3&&n.textContent.trim()))fs.add(c.fontSize);
for(const p of sp){const v=c[p];if(!v||v==='normal'||v==='auto')continue;const px=parseFloat(v);if(!isNaN(px)&&Math.round(px*100)%400!==0)bad.push(e.tagName+'.'+e.className+' '+p+'='+v);}}
return {families:[...fam],font_sizes:[...fs].sort(),non_multiple_of_4:[...new Set(bad)].slice(0,15)}})()""")

def colour_audit(ch):
    raw = ch.js("""(()=>{const out=[];for(const e of document.querySelectorAll('html, body, body *')){const c=getComputedStyle(e);if(c.display==='none')continue;
for(const p of ['color','backgroundColor','borderTopColor','borderLeftColor','outlineColor']){const v=c[p];const m=v.match(/rgba?\\(([\\d.]+), ([\\d.]+), ([\\d.]+)(?:, ([\\d.]+))?/);if(!m)continue;if(m[4]!==undefined&&+m[4]===0)continue;if(p.startsWith('border')&&c.borderTopStyle==='none'&&c.borderLeftStyle==='none')continue;if(p==='outlineColor'&&c.outlineStyle==='none')continue;out.push([e.tagName+'.'+e.className,p,+m[1],+m[2],+m[3]]);}}return out})()""")
    hi = [(n, p, (r, g, b), round(oklab_chroma((r, g, b)), 3)) for n, p, r, g, b in raw if oklab_chroma((r, g, b)) > 0.03]
    return {"n_colours": len(raw), "max_chroma": round(max((oklab_chroma((r, g, b)) for _, _, r, g, b in raw), default=0), 3), "above_0.03": [list(map(str, x)) for x in hi[:10]]}

def rows_info(ch):
    return ch.js("""[...document.querySelectorAll('section.area')].map(s=>({area:s.dataset.area,h2:s.querySelector('h2').textContent.trim(),chip:(s.querySelector('.chip')||{}).textContent||null,
rows:[...s.querySelectorAll(':scope > ul > li, :scope > details > ul > li, :scope ul.findings > li, ul.notices > li')].filter(li=>li.offsetParent!==null||li.closest('details[open]')).map(li=>({tier:(li.querySelector('.tier')||{}).textContent||null,lead:(li.querySelector('.lead')||{}).textContent||null,sec:(li.querySelector('.secondary')||{}).textContent||null,caused:li.classList.contains('caused'),kind:li.dataset.kind||'notice'})),
visible_nothing:[...s.querySelectorAll('.nothing')].filter(e=>e.offsetParent!==null).length}))""")

def fit(ch):
    return ch.js("[document.documentElement.scrollHeight, innerHeight, document.documentElement.scrollWidth, innerWidth]")

def frozen_shot(st_port, path, w=1366, h=768, open_first=False, ageS=5.0, opener=None):
    """Screenshot with Date pinned before load, UTC, DPR 1, and /api/state served with a fixed ageS (a live copy of the real response)."""
    ch = Chrome(w, h)
    try:
        ch.cmd("Emulation.setTimezoneOverride", timezoneId="UTC"); ch.cmd("Page.addScriptToEvaluateOnNewDocument", source=PIN)
        ch.cmd("Fetch.enable", patterns=[{"urlPattern": "*api/state*"}])
        ch.cmd("Page.navigate", url=f"http://127.0.0.1:{st_port}/"); t0 = time.time(); ch.ws.s.settimeout(1.0)
        while time.time() - t0 < 5:
            try: m = json.loads(ch.ws.recv())
            except (socket.timeout, TimeoutError): continue
            if m.get("method") == "Fetch.requestPaused":
                s = api(st_port); s["ageS"] = ageS; body = base64.b64encode(json.dumps(s).encode()).decode()
                ch.id += 1; ch.ws.send(json.dumps({"id": ch.id, "method": "Fetch.fulfillRequest", "params": {"requestId": m["params"]["requestId"], "responseCode": 200, "responseHeaders": [{"name": "Content-Type", "value": "application/json"}], "body": body}}))
        ch.ws.s.settimeout(30); ch.cmd("Fetch.disable")
        if opener: ch.js(opener)
        time.sleep(0.5); ch.shot(path)
        return {"font": ch.js("getComputedStyle(document.body).fontFamily"), "chromium": ch.cmd("Browser.getVersion").get("product"), "updated": ch.js("document.getElementById('updated').textContent")}
    finally:
        ch.close()

out = {"chromium": None}
OPEN = "document.querySelector('li.finding details').open = true"
# ---------- clear stack ----------
with Stack("rsc", tp_trees.CLEAR) as st:
    st.wait_ready(lambda s: complete(s) and not findings(s)); time.sleep(12)
    ch = Chrome(1366, 768); ch.goto(f"http://127.0.0.1:{st.dash_port}/", 6); out["chromium"] = ch.cmd("Browser.getVersion").get("product"); c = {}
    for (w, h) in SIZES:
        ch.set_viewport(w, h); time.sleep(0.6)
        c[f"{w}x{h}"] = {"fit": fit(ch), "h2": [r["h2"] for r in rows_info(ch)], "nothing": [r["visible_nothing"] for r in rows_info(ch)], "tier_labels_in_clear": ch.js("document.querySelectorAll('.tier,.chip,.problem').length"),
                         "chroma": colour_audit(ch), "typography": style_audit(ch), "contrast_pixel": measure_contrast(ch, w, h, "clear"), "u_glyph_in_text": ch.js("/[\\u25B2\\u25CB\\u26A0]|Urgent|Routine/.test(document.body.innerText)")}
    # dark under both emulated schemes
    dk = {}
    for scheme in ("light", "dark"):
        ch.cmd("Emulation.setEmulatedMedia", features=[{"name": "prefers-color-scheme", "value": scheme}]); time.sleep(0.4)
        bg = ch.js("getComputedStyle(document.body).backgroundColor"); html = ch.js("getComputedStyle(document.documentElement).backgroundColor"); rgb = [int(float(v)) for v in re.findall(r"[\d.]+", bg)[:3]]
        dk[scheme] = {"body_bg": bg, "html_bg": html, "luminance": round(lum(rgb), 4), "lum_below_0.1": lum(rgb) < 0.1}
    ch.cmd("Emulation.setEmulatedMedia", features=[])
    c["dark"] = dk
    # positive control: plant a ~4.0:1 text and confirm the pixel harness flags it
    bg = ch.js("getComputedStyle(document.querySelector('.area')).backgroundColor"); bgrgb = [int(float(v)) for v in re.findall(r"[\d.]+", bg)[:3]]
    g = bgrgb[0]
    while ratio((g, g, g), bgrgb) < 4.0: g += 1
    ch.js(f"(()=>{{const p=document.createElement('p');p.id='qa-ctl';p.textContent='CONTROL LOW CONTRAST';p.style.color='rgb({g},{g},{g})';p.style.fontSize='16px';document.querySelector('.area').appendChild(p)}})()")
    m = measure_contrast(ch, 1366, 768, "clear+planted control"); c["positive_control"] = {"planted_rgb": [g, g, g], "planted_expected_ratio": round(ratio((g, g, g), bgrgb), 2), "harness_flagged": [x for x in m["below_4_5"] if "CONTROL" in x["text"]]}
    ch.js("document.getElementById('qa-ctl').remove()")
    c["audits_checkContrast"] = audits(ch)
    out["clear"] = c; ch.close()
    out["shot_clear"] = frozen_shot(st.dash_port, OUT / "qa-clear-1366x768.png")
    frozen_shot(st.dash_port, OUT / "qa-clear-1280x720.png", 1280, 720)
print("clear done", flush=True)
# ---------- mixed problems stack ----------
rows = ('| U1 | coder | **queued** | none | first |\n| U2 | coder | **queued** | x:U1 | blocked by U1 |\n'
        '| U4 | coder | **paused** | none | ⏸ "Should the importer in docs/plans/agent-import.md run before the nightly graph sync or after it, given the lock?" — relayed 2026-12-19 |\n')
tree = dict(tp_trees.DEFS); tree["a/docs/plans/x-coordination.md"] = ledger("active", rows)
for i in range(5, 9): tree[f"a/docs/requirements/rq{i}.md"] = doc("Ready for design")
with Stack("rsm", tree) as st:
    st.chat_mode(f"follow:{st.p_dev}")
    st.wait_ready(lambda s: complete(s) and any(f["kind"] == "question" for f in findings(s)))
    st.ccg_down(); st.wait_ready(lambda s: any(f["source"] == "ccg-falkordb" for f in findings(s, "health")))
    ch = Chrome(1366, 768); ch.goto(f"http://127.0.0.1:{st.dash_port}/", 6); time.sleep(11)
    states = {}
    def snap(name, extra=None):
        d = {}
        for (w, h) in SIZES:
            ch.set_viewport(w, h); time.sleep(0.6); d[f"{w}x{h}"] = {"fit": fit(ch), "contrast_pixel": measure_contrast(ch, w, h, name)}
        d["audits_checkContrast"] = audits(ch); d["rows"] = rows_info(ch); d["typography"] = style_audit(ch)
        if extra: d.update(extra)
        states[name] = d; print(name, "min ratio", [d[k]["contrast_pixel"]["min_ratio"] for k in ("1366x768", "1280x720")], "n_below", [d[k]["contrast_pixel"]["n_below"] for k in ("1366x768", "1280x720")], flush=True)
    ch.set_viewport(1366, 768); time.sleep(0.5); info = rows_info(ch)
    # AC-12 analysis on the collapsed problems page
    ac12 = {}
    for a in info:
        tiers = [r["tier"] for r in a["rows"]]; idx_u = [i for i, t in enumerate(tiers) if t and "Urgent" in t]; idx_r = [i for i, t in enumerate(tiers) if t and "Routine" in t]
        ac12[a["area"]] = {"n_rows_visible": len(a["rows"]), "tiers": tiers, "urgent_before_routine": (not idx_u or not idx_r or max(idx_u) < min(idx_r)), "leads_no_slash_le80": all(r["lead"] and "/" not in r["lead"] and len(r["lead"]) <= 80 for r in a["rows"]),
                           "rows": [{"tier": r["tier"], "lead": r["lead"], "sec": r["sec"], "kind": r["kind"]} for r in a["rows"]]}
    st_json = api(st.dash_port); full_paths = {f["detail"].get("review") or f["detail"].get("requirement") for f in findings(st_json, "waiting")} - {None}
    sec_text = " ".join((r["sec"] or "") for a in info for r in a["rows"])
    ac12["full_path_in_secondary"] = {p: (p in sec_text) for p in sorted(full_paths)}
    ac12["more_disclosure_rows"] = ch.js("[...document.querySelectorAll('.drill')].map(d=>d.querySelector('summary').textContent)")
    # colour removed
    ch.cmd("Emulation.setEmulatedVisionDeficiency", type="achromatopsia"); time.sleep(0.5)
    gray = rows_info(ch); ac12["colour_removed_same_text_and_order"] = gray == info; ch.shot(OUT / "qa-problems-colourless-1366x768.png"); ch.cmd("Emulation.setEmulatedVisionDeficiency", type="none")
    # AC-4 interplay: chip in h2?
    ac12["h2_texts"] = [a["h2"] for a in info]; ac12["chips"] = [a["chip"] for a in info]
    out["ac12"] = ac12
    # opened state + more
    ch.js("document.querySelectorAll('.drill').forEach(d=>d.open=true); document.querySelector('li.finding details').open=true"); time.sleep(0.5)
    snap("problems (N more open, one finding open)", {"typography_oracle": style_audit(ch), "chroma_problems": colour_audit(ch)})
    ch.js("document.querySelectorAll('.drill').forEach(d=>d.open=false)")
    # keyboard focus
    ch.set_viewport(1366, 768)
    for _ in range(3):
        ch.cmd("Input.dispatchKeyEvent", type="keyDown", key="Tab", code="Tab", windowsVirtualKeyCode=9); ch.cmd("Input.dispatchKeyEvent", type="keyUp", key="Tab", code="Tab", windowsVirtualKeyCode=9)
    foc = ch.js("(()=>{const e=document.activeElement;const c=getComputedStyle(e);return {tag:e.tagName,cls:e.className,outline:c.outlineColor+' '+c.outlineWidth+' '+c.outlineStyle,offset:c.outlineOffset,bg:getComputedStyle(e.closest('.area')||document.body).backgroundColor}})()")
    m = re.findall(r"[\d.]+", foc["outline"])[:3]; b = re.findall(r"[\d.]+", foc["bg"])[:3]
    foc["ring_vs_area_bg_ratio"] = round(ratio([int(float(v)) for v in m], [int(float(v)) for v in b]), 2); out["focus"] = foc
    ch.shot(OUT / "qa-focus-1366x768.png")
    snap("problems + keyboard focus")
    ch.js("document.activeElement.blur()")
    # frozen-clock screenshots of the mixed problems page
    out["shot_problems"] = frozen_shot(st.dash_port, OUT / "qa-problems-1366x768.png", opener=OPEN)
    frozen_shot(st.dash_port, OUT / "qa-problems-1280x720.png", 1280, 720, opener=OPEN)
    # caused rows: dev down
    stop_c(st.n_dev); t0 = time.time()
    while time.time() - t0 < 80 and not any(f["cause"] for f in findings(api(st.dash_port), "health")): time.sleep(1)
    time.sleep(12); info_c = rows_info(ch); health = [a for a in info_c if a["area"] == "health"][0]
    out["caused"] = {"health_rows": [(r["tier"], r["lead"], r["sec"], r["caused"]) for r in health["rows"]], "chip": health["chip"], "caused_after_roots": [r["caused"] for r in health["rows"]]}
    snap("caused rows (dev down)")
    start_fdb(st.n_dev, st.p_dev, bridge=True); seed_dev(st.p_dev)
    # unreadable
    stop_c(st.n_coord); t0 = time.time()
    while time.time() - t0 < 60 and not area(api(st.dash_port), "waiting")["notices"]: time.sleep(1)
    time.sleep(12); snap("unreadable (coordination stopped)", {"notice_rows": [r for a in rows_info(ch) for r in a["rows"] if r["kind"] == "notice"][:2]})
    out["shot_unreadable"] = frozen_shot(st.dash_port, OUT / "qa-unreadable-1366x768.png")
    # stale banner (SIGSTOP) and failure banner (kill -9)
    pid = st.proc.pid; assert pid > 1; os.kill(pid, signal.SIGSTOP); time.sleep(15)
    snap("stale banner (SIGSTOP)", {"banner": ch.js("document.getElementById('banner').innerText"), "role": ch.js("document.getElementById('banner').getAttribute('role')"), "nothing_visible": ch.js("[...document.querySelectorAll('.nothing')].filter(e=>e.offsetParent!==null).length")})
    ch.shot(OUT / "qa-stale-1366x768.png") if ch.set_viewport(1366, 768) is None else None
    os.kill(pid, signal.SIGCONT); time.sleep(2); os.kill(pid, signal.SIGKILL); st.proc.wait(); time.sleep(16)
    ch.set_viewport(1366, 768); snap("failure banner (process killed)", {"banner": ch.js("document.getElementById('banner').innerText")})
    ch.shot(OUT / "qa-failure-1366x768.png")
    ch.close()
    # no-data placeholder
    st.start_dash(); ch = Chrome(1366, 768); ch.cmd("Network.enable"); ch.cmd("Network.setBlockedURLs", urls=["*api/state*"]); ch.goto(f"http://127.0.0.1:{st.dash_port}/", 6)
    states["no-data (api blocked)"] = {"h2": [r["h2"] for r in rows_info(ch)], "text": ch.js("document.body.innerText")[:200], "contrast_pixel": measure_contrast(ch, 1366, 768, "no-data")}; ch.close()
    out["states"] = states
json.dump(out, open(OUT / "restyle.json", "w"), indent=1, default=str)
print("DONE")
