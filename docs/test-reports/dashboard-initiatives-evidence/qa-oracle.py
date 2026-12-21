"""QA oracle for the initiatives page: independent of dashboard.* and coordgraph/wilib.
usage: python -I oracle.py REPO_ROOT PAGE_BASE_URL [graph_port]  (read-only: file reads, git log, GRAPH.RO_QUERY)"""
import json, os, re, subprocess, sys, urllib.request, datetime as dt
sys.path.insert(0, '/home/mauricio/prg/graphmind-ai-lab/dashboard/.venv/lib/python3.12/site-packages')
import falkordb

ROOT, BASE = sys.argv[1], sys.argv[2]
GPORT = int(sys.argv[3]) if len(sys.argv) > 3 else 6379
KINDS = ("requirements", "plans", "test-plans", "test-reports", "reviews", "manuals")
ROLES = ("-ml", "-graph", "-rca", "-impl", "-report", "-coordination", "-security")

# 1. registry fold (events: new / set)
items = {}
for line in open(os.path.join(ROOT, ".work-items/registry.jsonl")):
    e = json.loads(line)
    if e["ev"] == "new":
        items[e["id"]] = dict(e)
    elif e["ev"] == "set":
        items[e["uid"]][e["attr"]] = e["value"]
feats = {i: v for i, v in items.items() if v["type"] == "F" and not v.get("retired")}

# 2. documents
def head(p):
    with open(p, "rb") as f:
        return f.read(16384).decode("utf-8", "replace")
docs = []
tops = [""] + sorted(d for d in os.listdir(ROOT) if os.path.isdir(os.path.join(ROOT, d)) and not d.startswith("."))
for t in tops:
    for k in KINDS:
        d = os.path.join(ROOT, t, "docs", k) if t else os.path.join(ROOT, "docs", k)
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            p = os.path.join(d, fn)
            if fn.endswith(".md") and os.path.isfile(p) and not os.path.islink(p):
                rel = os.path.relpath(p, ROOT)
                txt = head(p)
                m = re.search(r"^>\s*(.*)$", txt, re.M)
                hdr = m.group(1) if m else ""
                st = re.search(r"\*\*Status:\*\*\s*`?([A-Za-z ]+?)`?\s*(?:·|$)", hdr)
                status = st.group(1).strip().lower() if st else ""
                ids = set(re.findall(r"GAL-F\d{4}", " ".join(re.findall(r"\*\*(?:Item|Aliases|Tracks):\*\*[^·]*", hdr))))
                docs.append(dict(path=rel, kind=k, status=status, ids=ids, hdr=" ".join(re.findall(r"\*\*(?:Item|Aliases|Tracks):\*\*[^·]*", hdr))))
for dd in docs:
    legmap = {v["legacy"]["name"]: i for i, v in feats.items() if v.get("legacy")}
    hdrtoks = set(re.findall(r"\b[CK]-\d+\b", dd.get("hdr", "")))
    dd["owners"] = [i for i in dd["ids"] if i in feats] + [legmap[t] for t in hdrtoks if t in legmap]
    if not dd["owners"]:
        stem = os.path.basename(dd["path"])[:-3]
        stem2 = stem
        for r in ROLES:
            if stem2.endswith(r):
                stem2 = stem2[: -len(r)]
                break
        cands = {stem, stem2, re.sub(r"\d+$", "", stem2)}
        dd["owners"] = [i for i, v in feats.items() if v.get("slug") and v["slug"] in cands]

# 3. graph
g = falkordb.FalkorDB(port=GPORT).select_graph("coordination")
units = g.ro_query("MATCH (u:Unit) RETURN u.ledgerPath, u.statusToken").result_set
led_status = {r[0]: r[1] for r in g.ro_query("MATCH (l:Ledger) RETURN l.path, l.docStatus").result_set}
bitems = g.ro_query("MATCH (i:Item) WHERE i.open = true RETURN i.ref, i.statusMarker, i.dependsOn").result_set
bk_all = g.ro_query("MATCH (i:Item) WHERE i.dependsOn IS NOT NULL AND i.open = true RETURN i.ref").result_set
# history
hist = []
for dp, dn, fn in os.walk(ROOT):
    dn[:] = [x for x in dn if x not in (".git", ".venv", "node_modules", "__pycache__")]
    for f in fn:
        if f in ("HISTORY.md", "history.md") and (f == "HISTORY.md" or dp.endswith("kaizen")):
            hist.append(os.path.join(dp, f))
delivered_ids = set()
for h in hist:
    infence = False
    for ln in open(h, encoding="utf-8", errors="replace"):
        if ln.lstrip().startswith("```"):
            infence = not infence
            continue
        if infence or not re.match(r"#{1,6}\s", ln):
            continue
        for m in re.finditer(r"(GAL-F\d{4})\s+delivered", ln):
            delivered_ids.add(m.group(1))
        for m in re.finditer(r"\b(C-\d+)\b", ln):
            pass
        if "\u2705" in ln:
            delivered_ids.update(re.findall(r"GAL-F\d{4}", ln))

# 4. git dates
def git(*a):
    return subprocess.run(["git", "-C", ROOT, "-c", "core.quotePath=false", *a], capture_output=True, text=True, env={"PATH": "/usr/bin:/bin", "HOME": "/nonexistent", "GIT_OPTIONAL_LOCKS": "0", "LC_ALL": "C"}).stdout
newest = {}
cur = None
for ln in git("log", "--no-renames", "--format=%x00%cI", "--name-only").splitlines():
    if ln.startswith("\x00"):
        cur = dt.datetime.fromisoformat(ln[1:]).timestamp()
    elif ln and cur is not None and ln not in newest:
        newest[ln] = cur
dirty = [x for x in git("ls-files", "-m", "-o", "--exclude-standard").splitlines() if x]
for x in dirty:
    p = os.path.join(ROOT, x)
    if os.path.isfile(p):
        newest[x] = max(newest.get(x, 0), os.stat(p).st_mtime)

# 5. compute
ORDER = ["Requirements", "Design", "Building", "Testing", "Delivered", "Archived"]
out = {}
for fid, f in feats.items():
    mine = [d for d in docs if fid in d["owners"]]
    sig = set()
    if any(d["kind"] == "requirements" for d in mine): sig.add("Requirements")
    if any(d["kind"] == "plans" and not d["path"].endswith("-coordination.md") for d in mine): sig.add("Design")
    ledgers = [d["path"] for d in mine if d["kind"] == "plans" and d["path"].endswith("-coordination.md")]
    us = [u for u in units if u[0] in ledgers]
    if any(u[1] in ("in-flight", "paused", "delivered", "gated", "accepted") for u in us): sig.add("Building")
    if any(d["kind"] == "test-plans" for d in mine): sig.add("Testing")
    live_units = [u for u in us if u[1] in ("queued", "in-flight", "paused") and led_status.get(u[0]) != "archived"]
    open_items = [b for b in bitems if b[0] == fid and "rejected" not in (b[1] or "")]
    if fid in delivered_ids and not open_items and not live_units: sig.add("Delivered")
    if mine and any(d["status"] == "archived" for d in mine) and all(d["status"] in ("archived", "superseded") for d in mine): sig.add("Archived")
    stage = None
    for s in ORDER:
        if s in sig: stage = s
    ch = [newest[d["path"]] for d in mine if d["path"] in newest]
    prog = None
    if us:
        prog = dict(done=sum(u[1] == "accepted" for u in us), inFlight=sum(u[1] in ("in-flight", "paused", "delivered", "gated") for u in us),
                    notStarted=sum(u[1] == "queued" for u in us), other=sum(u[1] in ("abandoned", "unknown") for u in us))
    out[fid] = dict(title=f.get("title") or f.get("slug") or fid, component=f["home"], stage=stage, nd=len(mine), progress=prog,
                    changed=max(ch) if ch else None, blockedRec=any(b[0] == fid and b[2] is not None for b in bitems))

page = json.load(urllib.request.urlopen(BASE + "/api/state"))["initiatives"]
rows = {r["id"]: r for r in page["rows"]}
bad = []
if set(rows) != set(out):
    bad.append(("idset", sorted(set(rows) ^ set(out))))
for fid, o in out.items():
    r = rows.get(fid)
    if not r: continue
    def cmp(name, a, b):
        if a != b: bad.append((fid, name, a, b))
    cmp("component", r["component"], o["component"])
    cmp("stage", r["stage"], o["stage"])
    cmp("progress", r["progress"], o["progress"])
    cmp("blockedRecorded", r["blocked"] is not None, o["blockedRec"])
    cmp("state", r["state"], {"Delivered": "delivered", "Archived": "archived"}.get(o["stage"], "open"))
    pc = None if r["changed"] is None else dt.datetime.strptime(r["changed"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc).timestamp()
    if (pc is None) != (o["changed"] is None) or (pc is not None and abs(pc - o["changed"]) > 2):
        bad.append((fid, "changed", r["changed"], o["changed"]))
    cmp("title", r["title"][:140], o["title"].replace("`","")[:140])
cov = dict(total=len(out), stage=sum(o["stage"] is not None for o in out.values()), progress=sum(o["progress"] is not None for o in out.values()),
           blocked=sum(o["blockedRec"] for o in out.values()), changed=sum(o["changed"] is not None for o in out.values()))
print("features", len(out), "page rows", len(rows))
print("coverage oracle", cov)
print("coverage page  ", page["coverage"])
print("mismatches:", len(bad))
for b in bad: print(" ", b)
json.dump({k: {**v} for k, v in out.items()}, open(os.environ.get("ORACLE_OUT", "/dev/null"), "w"), default=str)
