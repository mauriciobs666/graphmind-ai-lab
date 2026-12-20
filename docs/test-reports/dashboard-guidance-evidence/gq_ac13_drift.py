"""AC-13 graph-drift commands + AC-6 (no controls / no extra request) in expanded rows, black-box, against FixtureDash (real server + real web).
Also pastes every rendered command into real bash and dash. Usage: dashboard/.venv/bin/python -I gq_ac13_drift.py [web_dir] [out.json]"""
import sys, os, json, shlex, subprocess, tempfile, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pathlib import Path
from gqlib import *

web = Path(sys.argv[1]) if len(sys.argv) > 1 else None
out = sys.argv[2] if len(sys.argv) > 2 else "ac13_drift.json"
d = FixtureDash(web_dir=web)
page = Page()
CONTROLS = "button, form, [onclick], [role=button], a[href], input, select, textarea"

def drift(files, count, paths, area="execution", i=1):
    detail = {"count": str(count), "files": files}
    f = finding(i, area, "graph-drift", "coordination", f"Coordination graph is behind the files ({count} files)", detail, paths=paths)
    if paths is None: f.pop("paths", None)
    return snapshot_with([f])

def render(snap, area="execution"):
    d.snap = snap
    assert page.load(d.url)
    page.requests(clear=True)
    page.js("document.querySelectorAll('li.finding details').forEach(x=>x.open=true)")
    time.sleep(0.4)
    reqs = page.requests()
    r = page.js("""(()=>{const li=document.querySelector('li.finding'); const g=li.querySelector('.guidance');
      return {cmds:[...li.querySelectorAll('.cmd')].map(x=>x.textContent), guidance:g?g.textContent:null,
      paras:[...li.querySelectorAll('.guidance p')].map(x=>x.textContent),
      controls: document.querySelectorAll(%s).length, controlsInRow: li.querySelectorAll(%s).length,
      handlers: [...li.querySelectorAll('*')].filter(e=>e.onclick||e.hasAttribute('onclick')||e.hasAttribute('role')||e.tabIndex>=0&&e.tagName!=='SUMMARY').map(e=>e.tagName)}})()""" % (json.dumps(CONTROLS), json.dumps(CONTROLS)))
    r["requestsAfterExpand"] = reqs
    return r

def sc(p): return SYNC + "'" + p.replace("'", "'\\''") + "'"
results = {}
checks = []
def check(name, cond, info=None):
    checks.append({"name": name, "ok": bool(cond), "info": info}); print(("PASS " if cond else "FAIL ") + name, "" if cond else info)

# A four states
st = ["docs/reviews/c.md", "docs/reviews/u.md", "docs/reviews/g.md", "docs/reviews/s.md"]
files = "; ".join(f"{p} ({s})" for p, s in zip(st, ["changed", "unsynced", "gone", "stale-parser"]))
r = render(drift(files, 4, st)); results["A_four_states"] = r
check("A four states: one exact command per file", r["cmds"] == [sc(p) for p in st], r["cmds"])
check("A four states: no 'rest' words when every file has a command", not any("sync --changed" in p for p in r["paras"]), r["paras"])
check("A: only the regular state fetch after expanding", all(m == "GET" and u.endswith("/api/state") for m, u in r["requestsAfterExpand"]) and len(r["requestsAfterExpand"]) == 0, r["requestsAfterExpand"])
check("A: no control/handler in expanded row (page-wide count too)", r["controls"] == 0 and r["controlsInRow"] == 0 and not r["handlers"], (r["controls"], r["handlers"]))

# B 25 files
names = [f"docs/reviews/f{n:02d}.md" for n in range(25)]
files = "; ".join(f"{p} (unsynced)" for p in names[:20]) + "; +5 more"
r = render(drift(files, 25, names[:20])); results["B_25_files"] = r
check("B 25 files: commands only for the 20 in paths", r["cmds"] == [sc(p) for p in names[:20]], len(r["cmds"]))
check("B 25 files: remainder described in words naming sync --changed", any("sync --changed" in p for p in r["paras"]), r["paras"])
check("B: no command for the +N more tail", not any("more" in c or "f2" in c for c in r["cmds"]))
# forged 25 in paths -> page caps at 20
r = render(drift(files, 25, names)); results["B2_forged_25_paths"] = r
check("B2 forged 25 paths: page shows at most 20 commands", len(r["cmds"]) == 20, len(r["cmds"]))

# C 600-character clip
clip_names = [f"docs/reviews/long-name-number-{n:02d}-padding-padding-padding.md" for n in range(12)]
files = "; ".join(f"{p} (unsynced)" for p in clip_names)[:600]
r = render(drift(files, 14, clip_names[:10])); results["C_clip600"] = r
check("C clipped list: commands only for paths (10), not for clipped/unlisted", r["cmds"] == [sc(p) for p in clip_names[:10]], len(r["cmds"]))
check("C clipped list: remainder in words", any("sync --changed" in p for p in r["paras"]), r["paras"])
# files entry not in paths -> no command (never from detail.files)
r = render(drift("docs/reviews/only-in-files.md (changed)", 1, [])); results["C2_files_not_paths"] = r
check("C2 file only in detail.files: no command, words shown", r["cmds"] == [] and any("sync" in p for p in r["paras"]), r)
r = render(drift("docs/reviews/only-in-files.md (changed)", 1, None)); results["C3_paths_absent"] = r
check("C3 paths absent: no command, words shown", r["cmds"] == [] and r["paras"], r)

# D path with ' ('
r = render(drift("docs/reviews/x (y).md (unsynced)", 1, ["docs/reviews/x (y).md"])); results["D_paren"] = r
check("D path containing ' (' that arrived whole gets a correct quoted command", r["cmds"] == [sc("docs/reviews/x (y).md")], r["cmds"])

# E hostile names
hostile = ["a;b.md", "it's.md", "a'b'c.md", "''.md", "$(touch PWNED).md", "`touch PWNED`.md", "$HOME.md", "*.md", "~x.md", "a=b.md", "a b.md",
           'q"q.md', "!x.md", "{a,b}.md", "#c.md", "x (y; z).md", "trail .md", "a  b.md", "\x1b[201~.md".replace("\x1b", "E")]
bad = ["-x.md", "/etc/passwd", "a\\b.md", "a\nb.md", "a\tb.md", "a\x01b.md", "a\u200bb.md", "a\ue000b.md", "a\u2028b.md", "a\u202eb.md", "a\u00a0b.md", "a\u00adb.md", "", "x" * 201, "\x1b[201~.md", "caf\u00e9.md", "\u65e5\u672c.md", " lead.md", "trail.md ", "a/../b.md", "a/./b.md", "a//b.md", "dir/"]
snap = drift("; ".join(f"{p} (unsynced)" for p in hostile[:5]), len(hostile) + len(bad), hostile + bad)
r = render(snap); results["E_hostile"] = r
check("E hostile (safe) names: one command each, exact quoting", r["cmds"] == [sc(p) for p in hostile], [c for c in r["cmds"] if c not in [sc(p) for p in hostile]])
check("E unsafe names (forged paths): none produces a command", len(r["cmds"]) == len(hostile), len(r["cmds"]))
check("E: words fallback shown for the rest", any("sync --changed" in p for p in r["paras"]))
# bash / dash
tmp = tempfile.mkdtemp(prefix="gq-sh-")
os.makedirs(tmp + "/coordination-graph"); stub = tmp + "/coordination-graph/coordgraph.sh"
open(stub, "w").write("#!/bin/sh\nprintf '%s\\0' \"$@\"\n"); os.chmod(stub, 0o755)  # real executable at the repo-root-relative path: prints argv NUL-separated
def run(shell, cmd):
    p = subprocess.run([shell, "-c", cmd], cwd=tmp, capture_output=True)
    return p.returncode, p.stdout.split(b"\0")[:-1], p.stderr
shell_res = []
for shell in ("bash", "dash"):
    for p, c in zip(hostile, r["cmds"]):
        rc, argv, err = run(shell, c)
        want = [b"sync", b"--confirm", b"coordination", p.encode()]
        shell_res.append({"shell": shell, "name": p, "ok": rc == 0 and argv == want, "argv": [a.decode() for a in argv]})
        # also shlex
        if shlex.split(c)[1:] != ["sync", "--confirm", "coordination", p]:
            shell_res[-1]["ok"] = False; shell_res[-1]["shlex"] = shlex.split(c)
leftover = [x for x in os.listdir(tmp) if x != "coordination-graph"] + os.listdir(tmp + "/coordination-graph")[1:]
check(f"E bash+dash: all {len(shell_res)} commands yield exactly argv [sync --confirm coordination <name>] (and shlex agrees)", all(x["ok"] for x in shell_res), [x for x in shell_res if not x["ok"]][:3])
check("E bash+dash: no file created in the empty cwd (no injection)", leftover == [], leftover)
results["E_shell"] = shell_res

# selection behaviour of a command (click selects whole line; trailing newline?)
d.snap = drift(files, 1, ["docs/reviews/a b.md"]); page.load(d.url)
page.js("document.querySelectorAll('li.finding details').forEach(x=>x.open=true)")
box = page.js("(()=>{const r=document.querySelector('.cmd').getBoundingClientRect();return [r.left+8,r.top+r.height/2]})()")
for t in ("mousePressed", "mouseReleased"):
    page.cmd("Input.dispatchMouseEvent", type=t, x=box[0], y=box[1], button="left", clickCount=1)
sel = page.js("window.getSelection().toString()"); txt = page.js("document.querySelector('.cmd').textContent")
results["selection"] = {"selected": sel, "text": txt, "userSelect": page.js("getComputedStyle(document.querySelector('.cmd')).userSelect"), "ws": page.js("getComputedStyle(document.querySelector('.cmd')).whiteSpace")}
check("click selects exactly the command text (no trailing newline)", sel == txt, results["selection"])
check("console clean", page.console_problems() == [], page.console_problems())
write_json(out, {"checks": checks, "results": results})
print("TOTAL", len(checks), "FAIL", sum(not c["ok"] for c in checks))
page.close(); d.close()
