"""TP-183 (future file mtime on a modified document, commit date vs mtime precedence) and TP-153 retired feature leaves the list. usage: dashboard/.venv/bin/python -I qa-scratch-skew.py"""
import importlib.util, json, os, subprocess, sys, time, datetime as dt
HERE = "/home/mauricio/prg/graphmind-ai-lab/docs/test-reports/dashboard-initiatives-evidence"
def load(n, f):
    s = importlib.util.spec_from_file_location(n, f); m = importlib.util.module_from_spec(s); sys.modules[n] = m; s.loader.exec_module(m); return m
Q = load("qalib2", HERE + "/qa-lib.py")
os.environ.setdefault("QA_OUT", "/tmp/claude-1000/s/633203830962/scratchpad/qaout")
sys.path.insert(0, "/home/mauricio/prg/graphmind-ai-lab/docs/test-reports/dashboard-evidence")
import qalib
from qalib import Stack, api
check = Q.check
NOW = time.time()
def git(root, *a, date=None):
    env = {"PATH": "/usr/bin:/bin", "HOME": os.environ["HOME"], "GIT_AUTHOR_NAME": "qa", "GIT_AUTHOR_EMAIL": "q@example.invalid", "GIT_COMMITTER_NAME": "qa", "GIT_COMMITTER_EMAIL": "q@example.invalid"}
    if date: env["GIT_COMMITTER_DATE"] = env["GIT_AUTHOR_DATE"] = date
    subprocess.run(["git", "-C", str(root), *a], env=env, check=True, capture_output=True)
iso = lambda ts: dt.datetime.fromtimestamp(ts, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S%z")
def hdr(tid): return f"# t\n\n> **Status:** active · **Owner:** `qa` · **Tracks:** {tid} · **Item:** `{tid}`\n\nb\n"
stk = Stack("skew", with_ccg=False, with_chat=False)
try:
    stk.up(dashboard=False)
    from dashboard.identity_ro import WILIB_REL, import_pinned_wilib
    import_pinned_wilib(qalib.REPO / WILIB_REL)
    from wilib import alloc
    root = stk.repo; ids = {}
    for s in ("a-clean", "b-mtime-future", "c-mtime-old-dirty", "d-retire", "e-commit-future-dirty-now"):
        ids[s] = alloc.new(root, "F", slug=s, title=s, home="a")
    d = root / "a/docs/requirements"; d.mkdir(parents=True, exist_ok=True)
    for s, i in ids.items(): (d / f"{s}.md").write_text(hdr(i))
    git(root, "add", "-A"); git(root, "commit", "-q", "-m", "all", date=iso(NOW - 20 * 86400))
    # b: a modified document whose mtime is 2 days in the FUTURE (clock skew / bad restore)
    (d / "b-mtime-future.md").write_text(hdr(ids["b-mtime-future"]) + "edit\n"); os.utime(d / "b-mtime-future.md", (NOW + 2 * 86400, NOW + 2 * 86400))
    # c: modified, mtime old (touched 30 days ago) -> newest of commit (20 d) and mtime (30 d) = commit
    (d / "c-mtime-old-dirty.md").write_text(hdr(ids["c-mtime-old-dirty"]) + "edit\n"); os.utime(d / "c-mtime-old-dirty.md", (NOW - 30 * 86400, NOW - 30 * 86400))
    # e: commit date in the future, file modified now
    (d / "e-commit-future-dirty-now.md").write_text(hdr(ids["e-commit-future-dirty-now"]) + "edit\n")
    stk.sync(); stk.start_dash()
    end = time.time() + 120; s = None
    while time.time() < end:
        try:
            s = api(stk.dash_port)
            if len(s["initiatives"]["rows"]) == 5: break
        except Exception: pass
        time.sleep(1)
    R = {r["id"]: r for r in s["initiatives"]["rows"]}
    def age(r): return None if not r["changed"] else (NOW - dt.datetime.strptime(r["changed"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc).timestamp()) / 86400
    a = R[ids["a-clean"]]; b = R[ids["b-mtime-future"]]; c = R[ids["c-mtime-old-dirty"]]
    check("TP-183 untouched committed document: changed = its commit date (about 20 days ago), stale", a["changed"] and abs(age(a) - 20) < 0.05 and a["stale"], (a["changed"], a["stale"]))
    check("TP-183 modified document with mtime 2 days in the FUTURE: the implausible mtime is ignored, never shown as 'now' or the future; effort not shown as fresh because of it", b["changed"] is None or age(b) >= 19.9, (b["changed"], b["stale"], age(b)))
    print("   b:", b["changed"], "stale", b["stale"])
    check("TP-183 modified document with an OLD mtime: newest of commit date and mtime = commit date (about 20 days)", c["changed"] and abs(age(c) - 20) < 0.05, (c["changed"],))
    # retire d: it must leave the list and the coverage total
    alloc.retire(root, ids["d-retire"])
    end = time.time() + 75; s2 = None
    while time.time() < end:
        s2 = api(stk.dash_port)
        if ids["d-retire"] not in {r["id"] for r in s2["initiatives"]["rows"]}: break
        time.sleep(1)
    I2 = s2["initiatives"]
    check("TP-153 a retired feature leaves the list; coverage total drops to match (registered less retired)", ids["d-retire"] not in {r["id"] for r in I2["rows"]} and I2["coverage"]["total"] == len(I2["rows"]) == 4, (I2["coverage"], len(I2["rows"])))
finally:
    stk.down()
    sys.exit(Q.finish("qa-scratch-skew.json"))
