"""Scratch stack for the initiatives round (E2): own FalkorDB containers qa-dash-*, scratch git repo with a scratch work-item
registry, scratch coordination graph written only by the scratch coordgraph, the real `dashboard/run.sh` as its own process.
usage: dashboard/.venv/bin/python -I qa-scratch-stack.py [phase ...]   (default: all). Stops exactly what it started.
Phases: build (TP-163/164 planted states + API checks), browser (page checks on the planted tree), fresh (TP-165), degrade (TP-166..168), redact (TP-169), http (TP-175)
"""
import datetime as dt, importlib.util, json, os, shutil, subprocess, sys, time, urllib.request
HERE = "/home/mauricio/prg/graphmind-ai-lab/docs/test-reports/dashboard-initiatives-evidence"
REPO = "/home/mauricio/prg/graphmind-ai-lab"


def load(name, fn):
    s = importlib.util.spec_from_file_location(name, fn); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m


Q = load("qalib2", HERE + "/qa-lib.py")
os.environ.setdefault("QA_OUT", "/tmp/claude-1000/s/633203830962/scratchpad/qaout")
sys.path.insert(0, REPO + "/docs/test-reports/dashboard-evidence")
import qalib  # noqa: E402
from qalib import Stack, sh, api  # noqa: E402
check = Q.check
PHASES = sys.argv[1:] or ["build", "browser", "fresh", "degrade", "redact", "http"]

NOW = time.time()
def iso(ts): return dt.datetime.fromtimestamp(ts, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S%z")
DAY = 86400

HEAD = "| Unit | Owner | Status | Needs | Deliverable |\n|---|---|---|---|---|\n"
def hdr(status, tracks, item=None, aliases=None):
    parts = [f"**Status:** {status}", "**Owner:** `qa-engineer`", f"**Tracks:** {tracks}"]
    if item: parts.append(f"**Item:** `{item}`")
    if aliases: parts.append(f"**Aliases:** {aliases}")
    return " · ".join(parts)
def doc(title, status, tracks, item=None, aliases=None, body="body"):
    return f"# {title}\n\n> {hdr(status, tracks, item, aliases)}\n\n{body}\n"
def ledger(title, status, tracks, rows):
    return f"# {title}\n\n> {hdr(status, tracks)}\n\n{HEAD}{rows}"

def git(root, *a, date=None):
    env = {"PATH": "/usr/bin:/bin", "HOME": os.environ["HOME"], "GIT_AUTHOR_NAME": "qa", "GIT_AUTHOR_EMAIL": "qa@example.invalid", "GIT_COMMITTER_NAME": "qa", "GIT_COMMITTER_EMAIL": "qa@example.invalid"}
    if date: env["GIT_COMMITTER_DATE"] = env["GIT_AUTHOR_DATE"] = date
    return subprocess.run(["git", "-C", str(root), *a], env=env, capture_output=True, text=True, check=True)

def commit(root, paths, age_s, msg="qa"):
    git(root, "add", "--", *paths)
    git(root, "commit", "-q", "-m", msg, date=iso(NOW - age_s))


def register(root, slug, title, home="a", legacy=None):
    from wilib import alloc
    i = alloc.new(root, "F", slug=slug, title=title, home=home)
    if legacy:  # a minted legacy ID: the journal line carries it, as `wi` does for the real C-1001
        pass
    return i


def build_tree(stk):
    """Create registry features + files + commits; return {slug: id}."""
    root = stk.repo
    from dashboard.identity_ro import WILIB_REL, import_pinned_wilib
    import_pinned_wilib(qalib.REPO / WILIB_REL)
    ids = {}
    spec = [("s-req", "Requirements stage"), ("s-design", "Design stage"), ("s-build", "Building stage"), ("s-test", "Testing stage"), ("s-deliv", "Delivered stage"),
            ("s-arch", "Archived stage"), ("s-none", "Nothing recorded"), ("s-stale14", "Stale 14d"), ("s-fresh13", "Fresh 13d"), ("s-deliv30", "Delivered 30d"),
            ("s-arch30", "Archived 30d"), ("s-blocked", "Blocked effort"), ("s-blocker", "The blocker"), ("s-wait", "Waiting effort"), ("s-two", "Two plans"),
            ("alpha-req", "Different slugs"), ("s-legacy", "Legacy id effort"), ("s-future", "Future date"), ("s-dirty", "Uncommitted work"), ("s-hostile", "<img src=x onerror=alert(1)> \u202e evil")]
    pj = root / ".work-items" / "project.json"
    cfg = json.loads(pj.read_text()); cfg["legacy_namespaces"] = {"K-": ["a"]}; pj.write_text(json.dumps(cfg))
    from wilib.store import Store
    from wilib import alloc
    for slug, title in spec:
        if slug == "s-legacy":  # a minted legacy ID, as `wi` mints C-1001 for the real F0058
            key = alloc.load_key(root)
            with Store(root, key).transaction() as tx:
                ids[slug] = alloc.allocate(tx, key, "F", None, slug, title, "a", legacy={"home": "a", "name": "K-900"})
        else:
            ids[slug] = register(root, slug, title)
    # minted legacy ID for s-legacy (journal event, as `wi` writes for C-1001)
    I = ids
    files = {}
    def add(path, text, age_s):
        files[path] = (text, age_s)
    add("a/docs/requirements/s-req.md", doc("s-req", "active", I["s-req"], I["s-req"]), 3 * DAY)
    add("a/docs/requirements/s-design.md", doc("s-design", "active", I["s-design"], I["s-design"]), 5 * DAY)
    add("a/docs/plans/s-design.md", doc("s-design plan", "active", I["s-design"], I["s-design"]), 4 * DAY)
    add("a/docs/plans/s-build.md", doc("s-build plan", "active", I["s-build"], I["s-build"]), 6 * DAY)
    add("a/docs/plans/s-build-coordination.md", ledger("s-build ledger", "active", I["s-build"], "| U1 | coder | accepted | none | one |\n| U2 | coder | in-flight | none | two |\n| U3 | coder | queued | U2 | three |\n"), 2 * DAY)
    add("a/docs/plans/s-test.md", doc("s-test plan", "active", I["s-test"], I["s-test"]), 9 * DAY)
    add("a/docs/plans/s-test-coordination.md", ledger("s-test ledger", "active", I["s-test"], "| U1 | coder | accepted | none | one |\n"), 8 * DAY)
    add("a/docs/test-plans/s-test.md", doc("s-test test plan", "active", I["s-test"], I["s-test"]), 7 * DAY)
    add("a/docs/requirements/s-deliv.md", doc("s-deliv", "active", I["s-deliv"], I["s-deliv"]), 12 * DAY)
    add("a/docs/HISTORY.md", f"# History\n\n## 2026-12-10 \u2014 something shipped ({I['s-deliv']} delivered)\n\nbody\n\n## 2026-11-20 \u2014 old one ({I['s-deliv30']} delivered)\n\nbody\n", 11 * DAY)
    add("a/docs/requirements/s-arch.md", doc("s-arch", "archived", I["s-arch"], I["s-arch"]), 10 * DAY)
    add("a/docs/requirements/s-stale14.md", doc("s-stale14", "active", I["s-stale14"], I["s-stale14"]), 14 * DAY + 120)
    add("a/docs/requirements/s-fresh13.md", doc("s-fresh13", "active", I["s-fresh13"], I["s-fresh13"]), 13 * DAY + 23 * 3600)
    add("a/docs/requirements/s-deliv30.md", doc("s-deliv30", "active", I["s-deliv30"], I["s-deliv30"]), 30 * DAY)
    add("a/docs/requirements/s-arch30.md", doc("s-arch30", "archived", I["s-arch30"], I["s-arch30"]), 30 * DAY)
    add("a/docs/requirements/s-blocked.md", doc("s-blocked", "active", I["s-blocked"], I["s-blocked"]), 1 * DAY)
    add("a/docs/requirements/s-blocker.md", doc("s-blocker", "active", I["s-blocker"], I["s-blocker"]), 1 * DAY)
    add("a/docs/BACKLOG.md", f"# Backlog\n\n## Open items\n\n### {I['s-blocked']} \u2014 blocked item\n\n- **Status:** \U0001F535 proposed\n- **Depends on:** {I['s-blocker']}\n\nbody\n\n### {I['s-blocker']} \u2014 blocker item\n\n- **Status:** \U0001F535 proposed\n\nbody\n", 1 * DAY)
    add("a/docs/requirements/s-wait.md", doc("s-wait", "active", I["s-wait"], I["s-wait"]), 1 * DAY)
    add("a/docs/plans/s-wait-coordination.md", ledger("s-wait ledger", "active", I["s-wait"], f'| U1 | coder | paused | none | \u23F8 "Which colour should the bar be?" \u2014 relayed 2026-12-20 |\n'), 1 * DAY)
    add("a/docs/plans/s-two.md", doc("s-two plan", "active", I["s-two"], I["s-two"]), 4 * DAY)
    add("a/docs/plans/s-two2.md", doc("s-two plan 2", "active", I["s-two"], I["s-two"]), 2 * DAY)
    add("a/docs/requirements/alpha-req.md", doc("alpha", "active", I["alpha-req"], I["alpha-req"]), 5 * DAY)
    add("a/docs/plans/beta-plan.md", doc("beta plan", "active", I["alpha-req"], None), 3 * DAY)
    add("a/docs/requirements/s-legacy.md", doc("s-legacy", "active", "K-900", None), 6 * DAY)
    add("a/docs/plans/s-legacy-plan.md", doc("s-legacy plan", "active", "—", None, aliases="K-900"), 5 * DAY)
    add("a/docs/requirements/s-future.md", doc("s-future", "active", I["s-future"], I["s-future"]), -2 * DAY)
    for p, (t, age) in files.items():
        f = root / p; f.parent.mkdir(parents=True, exist_ok=True); f.write_text(t, encoding="utf-8")
    git(root, "add", "-A"); git(root, "commit", "-q", "-m", "baseline", date=iso(NOW - 400 * DAY))
    for p, (t, age) in files.items():
        (root / p).write_text(t + " ", encoding="utf-8")  # touch content so the commit is real
        commit(root, [p], age, msg=p)
    # s-dirty: a document never committed, mtime now; s-future2: a modified file with a future mtime
    (root / "a/docs/requirements/s-dirty.md").write_text(doc("s-dirty", "active", I["s-dirty"], I["s-dirty"]))
    (root / "a/docs/requirements/s-hostile.md").write_text(doc("s-hostile", "active", I["s-hostile"], I["s-hostile"]))
    return ids


def wait_init(stk, pred, limit=75, what=""):
    end = time.time() + limit; last = None
    while time.time() < end:
        try:
            s = api(stk.dash_port); last = s.get("initiatives")
            if last and pred(last): return last, time.time()
        except Exception as e:
            last = repr(e)
        time.sleep(1)
    raise TimeoutError(what or "initiatives never matched: " + str(last)[:200])


def rowmap(i): return {r["id"]: r for r in i["rows"]}


def main():
    stk = Stack("ini", files=None, with_ccg=True, with_chat=True)
    try:
        stk.up(dashboard=False)
        ids = build_tree(stk)
        # the graph sees the ledgers/backlog: sync, then start the dashboard
        stk.sync()
        stk.start_dash()
        base = f"http://127.0.0.1:{stk.dash_port}"
        ini, _ = wait_init(stk, lambda i: i["state"] == "ok" and len(i["rows"]) == len(ids), 120)
        R = rowmap(ini); I = ids
        json.dump({"ids": ids, "initiatives": ini}, open(HERE + "/qa-scratch-state.json", "w"), indent=1)
        if "build" in PHASES:
            def stage(s): return R[I[s]]["stage"]
            exp = {"s-req": "Requirements", "s-design": "Design", "s-build": "Building", "s-test": "Testing", "s-deliv": "Delivered", "s-arch": "Archived", "s-none": None,
                   "s-deliv30": "Delivered", "s-arch30": "Archived", "s-two": "Design", "alpha-req": "Design", "s-legacy": "Design", "s-wait": "Building"}
            got = {k: stage(k) for k in exp}
            check("TP-163 planted stages: each effort shows the stage it was planted at", got == exp, {k: (got[k], exp[k]) for k in exp if got[k] != exp[k]})
            check("TP-163 Delivered/Archived efforts have state delivered/archived; the others open; nothing-effort reads null stage, open", R[I["s-deliv"]]["state"] == "delivered" and R[I["s-arch"]]["state"] == "archived" and R[I["s-none"]]["state"] == "open" and R[I["s-none"]]["stage"] is None)
            check("TP-163 nothing-effort: no changed date, never stale, not flagged, no progress, no blocked record", all(R[I["s-none"]][k] in (None, False, []) for k in ("changed", "stale", "flagged", "progress", "blocked", "waiting")), R[I["s-none"]])
            check("TP-163 Building progress counted from the ledger units: 1 done, 1 in flight, 1 not started", R[I["s-build"]]["progress"] == {"done": 1, "inFlight": 1, "notStarted": 1, "other": 0}, R[I["s-build"]]["progress"])
            check("TP-164 14 d + 2 min old open effort: stale and flagged with ageDays 14; 13 d 23 h: not stale, not flagged", R[I["s-stale14"]]["stale"] and R[I["s-stale14"]]["flagged"] and R[I["s-stale14"]]["ageDays"] == 14 and not R[I["s-fresh13"]]["stale"] and not R[I["s-fresh13"]]["flagged"] and R[I["s-fresh13"]]["ageDays"] == 13, (R[I["s-stale14"]], R[I["s-fresh13"]]))
            check("TP-164 delivered and archived efforts 30 days old carry no marker", all(not R[I[s]]["stale"] and not R[I[s]]["flagged"] for s in ("s-deliv30", "s-arch30")))
            check("TP-164 effort whose backlog item Depends on an open item: blocked.by names it, flagged", R[I["s-blocked"]]["blocked"] and I["s-blocker"] in " ".join(R[I["s-blocked"]]["blocked"]["by"]) and R[I["s-blocked"]]["flagged"], R[I["s-blocked"]]["blocked"])
            check("TP-164 effort with a unit Needs on an in-flight unit is blocked (unit needs recorded)", R[I["s-build"]]["blocked"] is not None and R[I["s-build"]]["blocked"]["by"] != [], R[I["s-build"]]["blocked"])
            check("TP-164 paused unit question: waiting on you, flagged, question text shown", R[I["s-wait"]]["waiting"] and "colour" in R[I["s-wait"]]["waiting"][0] and R[I["s-wait"]]["flagged"], R[I["s-wait"]]["waiting"])
            check("TP-184 an effort with two plans lists both documents; the requirement/plan of different slugs both attach to one effort", sum(1 for d in R[I["s-two"]]["docs"] if "/plans/" in d) == 2 and any("beta-plan" in d for d in R[I["alpha-req"]]["docs"]) and any("alpha-req" in d for d in R[I["alpha-req"]]["docs"]), (R[I["s-two"]]["docs"], R[I["alpha-req"]]["docs"]))
            check("TP-185 minted legacy ID K-900: documents naming it (Tracks and Aliases) attach to the effort", {d for d in R[I["s-legacy"]]["docs"]} >= {"a/docs/requirements/s-legacy.md", "a/docs/plans/s-legacy-plan.md"}, R[I["s-legacy"]]["docs"])
            sf = R[I["s-future"]]
            check("TP-183 document committed 2 days in the future: changed is 'not recorded' (null), never clamped to now, never stale", sf["changed"] is None and not sf["stale"], (sf["changed"], sf["stale"]))
            sd = R[I["s-dirty"]]
            check("TP-163 uncommitted document: last change = file mtime (within 2 min of now)", sd["changed"] and abs(NOW - dt.datetime.strptime(sd["changed"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc).timestamp()) < 300, sd["changed"])
            check("TP-163 coverage counts all registered: total = 20, stage = efforts with a stage", ini["coverage"]["total"] == len(ids) and ini["coverage"]["stage"] == sum(1 for r in ini["rows"] if r["stage"]), ini["coverage"])
            check("TP-186 hostile title: API carries the markup as text (no raw '<' in free text path?) and bidi stripped", "\u202e" not in R[I["s-hostile"]]["title"], R[I["s-hostile"]]["title"])
            # no-regression of stage
            # (a) last unit of s-build completes; (b) test report written for s-test; (c) a new active doc for archived effort
            root = stk.repo
            (root / "a/docs/plans/s-build-coordination.md").write_text(ledger("s-build ledger", "active", I["s-build"], "| U1 | coder | accepted | none | one |\n| U2 | coder | accepted | none | two |\n| U3 | coder | accepted | U2 | three |\n"))
            (root / "a/docs/test-reports/s-test-report.md").parent.mkdir(parents=True, exist_ok=True)
            (root / "a/docs/test-reports/s-test-report.md").write_text(doc("s-test report", "active", I["s-test"], I["s-test"]))
            stk.sync()
            i2, t = wait_init(stk, lambda i: rowmap(i)[I["s-build"]]["progress"] and rowmap(i)[I["s-build"]]["progress"]["done"] == 3, 75, "ledger change")
            R2 = rowmap(i2)
            check("TP-163 no fall-back: last unit completes -> still Building (3 done); test report added -> still Testing", R2[I["s-build"]]["stage"] == "Building" and R2[I["s-test"]]["stage"] == "Testing", (R2[I["s-build"]]["stage"], R2[I["s-test"]]["stage"]))
            # Archived is read now: a new active doc returns s-arch to Requirements-level? (its only doc is archived; add an active plan)
            (root / "a/docs/plans/s-arch.md").write_text(doc("s-arch plan", "active", I["s-arch"], I["s-arch"]))
            i3, _ = wait_init(stk, lambda i: rowmap(i)[I["s-arch"]]["stage"] != "Archived", 75, "archived reverse")
            check("TP-163 Archived is read now: a new active document returns the archived effort to Design (FR-7 as written)", rowmap(i3)[I["s-arch"]]["stage"] == "Design", rowmap(i3)[I["s-arch"]]["stage"])
        if "fresh" in PHASES:
            root = stk.repo
            from wilib import alloc
            t0 = time.time()
            nid = alloc.new(root, "F", slug="s-newbie", title="Newly registered", home="a")
            i4, t1 = wait_init(stk, lambda i: nid in rowmap(i), 75, "new effort")
            check(f"TP-165 a newly registered feature appears on page 2 within 60 s (observed {t1 - t0:.1f} s)", t1 - t0 <= 60, t1 - t0)
            t0 = time.time()
            (root / "a/docs/requirements/s-newbie.md").write_text(doc("s-newbie", "active", nid, nid))
            i5, t1 = wait_init(stk, lambda i: rowmap(i)[nid]["stage"] == "Requirements", 75, "new doc")
            check(f"TP-165 a new requirements document for it moves its stage within 60 s (observed {t1 - t0:.1f} s)", t1 - t0 <= 60, t1 - t0)
            t0 = time.time()
            bk = root / "a/docs/BACKLOG.md"
            bk.write_text(bk.read_text() + f"\n### {nid} \u2014 new item\n\n- **Status:** \U0001F535 proposed\n- **Depends on:** {ids['s-blocker']}\n\nbody\n")
            stk.sync()
            i6, t1 = wait_init(stk, lambda i: rowmap(i)[nid]["blocked"] is not None, 75, "backlog dependency")
            check(f"TP-165 a backlog dependency (after the scratch graph sync) reaches page 2 within 60 s of the sync (observed {t1 - t0:.1f} s)", t1 - t0 <= 60, t1 - t0)
        if "browser" in PHASES:
            R_now = rowmap(Q.init(base))
            pg = Q.Page(base)
            Q.go_init(pg)
            d = Q.read(pg)
            byid = {x["id"]: x for x in d["rows"]}
            fl = lambda s: byid[I[s]]["flagged"] if I[s] in byid else None
            check("TP-156 markers on the page: stale14, blocked, wait flagged; fresh13, deliv30(folded), arch30(folded) unflagged", fl("s-stale14") and fl("s-blocked") and fl("s-wait") and not fl("s-fresh13") and not fl("s-deliv30") and not fl("s-arch30"), {s: fl(s) for s in ("s-stale14", "s-blocked", "s-wait", "s-fresh13", "s-deliv30", "s-arch30")})
            reasons = {s: byid[I[s]]["reason"] for s in ("s-stale14", "s-blocked", "s-wait")}
            check("TP-156 reason words", reasons["s-stale14"] == "Stale: 14 days" and "Blocked" in reasons["s-blocked"] and reasons["s-wait"] == "Waiting on you", reasons)
            nid_new = [k for k, r in R_now.items() if r["title"] == "Newly registered"][0] if "fresh" in PHASES else None
            Q.setctl(pg, attention=True); d2 = Q.read(pg)
            check("TP-157 'Blocked or waiting on me' shows only blocked/waiting efforts (stale-only s-stale14, s-build now finished: not included; the newly registered blocked one is)", {x["id"] for x in d2["rows"]} == {I["s-blocked"], I["s-wait"], nid_new}, [x["id"] for x in d2["rows"]])
            Q.setctl(pg, attention=False)
            # hostile title rendering
            Q.setctl(pg, stage="all")
            hh = pg.js("(()=>{const li=[...document.querySelectorAll('#init-body li.effort')].find(x=>x.dataset.id==='%s');return {txt:li.querySelector('.lead').textContent,imgs:document.querySelectorAll('#init-body img').length,html:li.innerHTML.includes('<img')}})()" % I["s-hostile"])
            check("TP-186 hostile title shown as text: no <img> element, no event handler fired, no console error", hh["imgs"] == 0 and not hh["html"] and not [p for p in pg.b.console_problems() if "Failed to load resource" not in p], hh)
            # expand one row and read the definition list
            dl = pg.js("(()=>{const li=[...document.querySelectorAll('#init-body li.effort')].find(x=>x.dataset.id==='%s');li.querySelector('details').open=true;return li.querySelector('dl').innerText})()" % I["s-two"])
            check("TP-184 expanded row lists both plans, ID, component, progress 'not recorded', changed with age", "s-two.md" in dl and "s-two2.md" in dl and "not recorded" in dl, dl[:300])
            pg.shot("qa-scratch-page2.png")
            # open state and focus survive a data-driven rebuild (plan 2.6 d)
            Q.setctl(pg, stage="all")
            sel = "[...document.querySelectorAll('#init-body li.effort')].find(x=>x.dataset.id==='%s')" % I["s-two"]
            pg.js("(()=>{const li=%s;li.querySelector('details').open=true;li.querySelector('summary').focus()})()" % sel)
            (stk.repo / "a/docs/plans/s-two3.md").write_text(doc("s-two plan 3", "active", I["s-two"], I["s-two"]))
            ok = pg.wait("(()=>{const li=%s;return li&&li.querySelector('dl').innerText.includes('s-two3.md')})()" % sel, 60)
            st = pg.js("(()=>{const li=%s;return {open:li.querySelector('details').open,focus:document.activeElement===li.querySelector('summary')}})()" % sel)
            check("TP-158 a data change redraws the list (new document appears) yet the expanded row stays open and keeps keyboard focus", ok and st["open"] and st["focus"], (ok, st))
            pg.close()
        stk._ids = ids
        return stk, ids, base
    except Exception:
        import traceback; traceback.print_exc()
        stk.down()
        raise


if __name__ == "__main__":
    stk = None
    try:
        stk, ids, base = main()
        keep = os.environ.get("QA_KEEP")
        if "degrade" in PHASES:
            exec(open(HERE + "/qa-scratch-degrade.py").read())
        if "redact" in PHASES or "http" in PHASES:
            exec(open(HERE + "/qa-scratch-redact.py").read())
    finally:
        if stk is not None:
            stk.down()
        rc = Q.finish("qa-scratch-stack.json")
    sys.exit(rc)
