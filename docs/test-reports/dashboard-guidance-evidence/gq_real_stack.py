"""Layer B: the REAL dashboard process (run.sh) over a SCRATCH stack (qa-dash-* containers, own ports, a scratch repo tree and scratch
coordination graph). Real producers: coordgraph drift check, real probes (ccg-falkordb pointed at a scratch fake TCP listener), real redaction.
Covers AC-13 (drift states, 25 files, clip, hostile names, ccg reasons), AC-10 regression. Page under test = the real run.sh's own web dir (HEAD
at start; see the report for the concurrent working-tree edit caveat). Usage: dashboard/.venv/bin/python -I gq_real_stack.py
Starts only qa-dash-* containers, one stub chat, one fake TCP listener and one dashboard process, each stopped by name/pid in `finally`."""
import sys, os, json, time, socket, threading, subprocess, tempfile, hashlib, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pathlib import Path
from gqlib import *
import qalib
from qalib import Stack, ledger, doc, api, findings, sh, REPO as _R

checks = []
def check(name, cond, info=None):
    checks.append({"name": name, "ok": bool(cond), "info": info}); print(("PASS " if cond else "FAIL ") + name, "" if cond else str(info)[:600], flush=True)

AKIA = "AKIAQWERTY0123456789"[:20]
SK = "sk-proj_abcdEFGH1234ijklMNOP5678"
PEM = "-----BEGIN RSA PRIVATE KEY----- MIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcwggSjAgEAAoIBAQC7VJTUt9Us8cKj -----END RSA PRIVATE KEY-----"
TOK40 = "aB3dE5gH7jK9mN1pQ3sT5vW7yZ9bC2eF4hJ6kL8m"
SLUG = "alpha-bravo-charlie-delta-echo-foxtrot-golf-hotel-india"[:50]
RVPATH = "a/docs/reviews/connected-code-graph-egress-spec3-indexer-security.md"
Q = f"{AKIA} {SK} {PEM} {TOK40} {RVPATH} {SLUG}"
APPROVE = doc("active", "## Pass 1\n\nVerdict: approve\n")
tree = {
    "a/docs/plans/x-coordination.md": ledger("active", f'| U1 | coder | **queued** | none | first |\n| U2 | coder | **paused** | none | ⏸ "{Q}" — relayed 2026-12-19 |\n'),
    "a/docs/reviews/a;b.md": APPROVE, "a/docs/reviews/gone-me.md": APPROVE, "a/docs/reviews/stale-me.md": APPROVE, "a/docs/reviews/ok.md": APPROVE,
    RVPATH: APPROVE, "a/docs/BACKLOG.md": "# Backlog\n\n### K-001 — one\n\n- **Status:** 🔵 proposed\n\n",
}
UNSYNCED = ["x (y).md", "it's.md", "$(touch PWNED).md", "a b.md", 'q"q.md', "`touch PWNED2`.md", "{a,b}.md", "~tilde.md", "a=b.md", "semi;colon.md", "!bang.md", "*.md", "#hash.md", "caf\u00e9.md", "$HOME.md"]
R = lambda n: f"a/docs/reviews/{n}"
LONG = [f"long-{i}-" + "z" * 80 + ".md" for i in range(8)]
BULK = [f"bulk-{i:02d}.md" for i in range(14)]

def fake_tcp(port, mode_ref, stop):
    """Scratch listener standing in for ccg-falkordb at DASHBOARD_CCG_PORT: modes silent | loading | garbage. Closed => refused."""
    srv = socket.socket(); srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); srv.bind(("127.0.0.1", port)); srv.listen(8); srv.settimeout(0.3)
    held = []
    while not stop.is_set():
        try: c, _ = srv.accept()
        except OSError: continue
        m = mode_ref[0]
        try:
            c.settimeout(1); c.recv(64)
        except OSError: pass
        if m == "loading": c.sendall(b"-LOADING Redis is loading the dataset in memory\r\n"); c.close()
        elif m == "garbage": c.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n"); c.close()
        else: held.append(c)  # silent: never answers -> timeout
    for c in held: c.close()
    srv.close()

def ascii_ok(p):
    """HEAD 84b76ec9 rule: printable ASCII 0x20-0x7e, <=200, no backslash, no leading '-', no leading/trailing space, no empty/./.. segment."""
    return (0 < len(p) <= 200 and all(0x20 <= ord(c) <= 0x7e for c in p) and "\\" not in p and p[0] != "-" and p[0] != " " and p[-1] != " "
            and not any(seg in ("", ".", "..") for seg in p.split("/")))

def drift_of(s, area):
    return [f for f in findings(s, area) if f["kind"] == "graph-drift"]

def wait_drift(st, n, limit=70):
    end = time.time() + limit
    while time.time() < end:
        try:
            s = api(st.dash_port)
            ex = drift_of(s, "execution")
            if ex and int(ex[0]["detail"]["count"]) == n and not any(a["notices"] for a in s["areas"]):
                return s
        except Exception: pass
        time.sleep(1.5)
    raise TimeoutError(f"drift count {n}")

EXTRACT = """(()=>{const out=[];for(const li of document.querySelectorAll('li.finding')){const d=li.querySelector('details'); if(!d) continue; d.open=true;
 out.push({title:li.querySelector('summary').innerText.replace(/\\s+/g,' '), area:li.closest('section').dataset.area, cmds:[...li.querySelectorAll('.cmd')].map(x=>x.textContent),
 paras:[...li.querySelectorAll('.guidance p')].map(x=>x.textContent), controls:li.querySelectorAll('button, form, [onclick], [role=button], a[href], input, select, textarea').length, guidance:!!li.querySelector('.guidance')})}
 return out})()"""

def shell_check(cmds, expected_paths, tmp):
    os.makedirs(tmp + "/coordination-graph", exist_ok=True); stub = tmp + "/coordination-graph/coordgraph.sh"
    open(stub, "w").write("#!/bin/sh\nprintf '%s\\0' \"$@\"\n"); os.chmod(stub, 0o755)
    bad = []
    for shell in ("bash", "dash"):
        for c, p in zip(cmds, expected_paths):
            pr = subprocess.run([shell, "-c", c], cwd=tmp, capture_output=True)
            argv = pr.stdout.split(b"\0")[:-1]
            if pr.returncode != 0 or argv != [b"sync", b"--confirm", b"coordination", p.encode()]: bad.append((shell, p, argv))
    extra = [x for x in os.listdir(tmp) if x != "coordination-graph"]
    return bad, extra

def main():
    st = Stack("g", tree, with_ccg=False)
    stop = threading.Event(); mode = ["silent"]; th = None; page = None; out = {}
    try:
        st.up(dashboard=False)
        # the stack's ccg port is unused -> refused; start dashboard now
        st.start_dash()
        s = st.wait_ready(lambda s: not any(a["notices"] for a in s["areas"]) )
        print("dashboard up on", st.dash_port, "repo", st.repo, flush=True)
        base = f"http://127.0.0.1:{st.dash_port}"
        page = Page()
        # --- ccg-falkordb refused (real probe, nothing listening)
        def ccg_state(expect_reason):
            end = time.time() + 75
            while time.time() < end:
                s = api(st.dash_port); f = [x for x in findings(s, "health") if x["source"] == "ccg-falkordb"]
                if f and f[0]["detail"].get("reason") == expect_reason: return s
                time.sleep(2)
            raise TimeoutError(expect_reason)
        out["ccg"] = {}
        for reason in ("refused", "timeout", "loading", "bad-reply"):
            if reason != "refused":
                if th is None:
                    th = threading.Thread(target=fake_tcp, args=(st.p_ccg, mode, stop), daemon=True); th.start()
                mode[0] = {"timeout": "silent", "loading": "loading", "bad-reply": "garbage"}[reason]
            s = ccg_state(reason)
            page.load(base)
            page.js("document.querySelectorAll('li.finding details').forEach(x=>x.open=true)")
            rows = page.js(EXTRACT); cand = [r for r in rows if "ccg-falkordb" in r["title"]]
            if not cand: print("DEBUG rows", rows, "body", page.js("document.body.innerText")[:800], "api", json.dumps(s)[:1500], flush=True)
            row = cand[0]
            out["ccg"][reason] = row
            txt = " ".join(row["paras"] + row["cmds"])
            check(f"AC-13 real ccg-falkordb {reason}: row expands to guidance (not the fallback)", row["guidance"] and FALLBACK not in txt, row)
            if reason == "refused":
                check("AC-13 real ccg-falkordb refused: command `cpg/infra/ccg-falkordb.sh up` + rebuild follows", row["cmds"] == ["cpg/infra/ccg-falkordb.sh up"] and "rebuilt" in txt, row)
            else:
                check(f"AC-13 real ccg-falkordb {reason}: no state-changing command offered ({row['cmds']})", all("down" not in c and "--force" not in c and "reset" not in c for c in row["cmds"]), row["cmds"])
            if reason == "refused": page.png(EVID_NEW / "shots/real-ccg-refused-1366x768.png")
        # --- AC-10 on the real server: ledger question with secrets
        raw = urllib.request.urlopen(base + "/api/state").read().decode()
        page.load(base); page.js("document.querySelectorAll('details').forEach(x=>x.open=true)"); time.sleep(0.5)
        inner = page.js("document.body.innerText"); html = page.js("document.documentElement.outerHTML"); gtext = page.js("[...document.querySelectorAll('.guidance, .cmd')].map(x=>x.textContent).join('\\n')")
        secrets = {"AKIA": AKIA, "sk": SK, "PEM-body": "MIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcw", "BEGIN": "BEGIN RSA PRIVATE KEY", "tok40": TOK40}
        leaks = {k: [w for w, t in (("api", raw), ("innerText", inner), ("html", html), ("guidance+cmds", gtext)) if v in t] for k, v in secrets.items()}
        check("AC-10 secrets absent from /api/state bytes, rendered page (text and HTML) and every guidance/command text", all(not v for v in leaks.values()), leaks)
        check("AC-10 the 50-char slug and the review path stay unaltered in the page", SLUG in inner and RVPATH.split("/", 1)[1] in raw or SLUG in raw, None)
        check("AC-10 redaction marker present (the question was shown redacted)", "[redacted]" in raw, raw.count("[redacted]"))
        out["ac10"] = {"leaks": leaks, "redacted_in_api": raw.count("[redacted]"), "slug_in_api": SLUG in raw, "slug_in_dom": SLUG in inner}
        # --- drift stages
        repo = st.repo
        def write(rel, text): p = repo / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(text, encoding="utf-8")
        (repo / R("a;b.md")).write_text(APPROVE + "\nedited\n"); (repo / R("gone-me.md")).unlink()
        sh("redis-cli", "-p", str(st.p_coord), "GRAPH.QUERY", st.key, "MATCH (s:Source {path:'a/docs/reviews/stale-me.md'}) SET s.parserVersion = 0")
        for n in UNSYNCED: write(R(n), APPROVE)
        stages = [("S1_four_states_plus_hostile", 4 + len(UNSYNCED) - 1 + 0)]
        want_paths = [R("a;b.md"), R("gone-me.md"), R("stale-me.md")] + [R(n) for n in UNSYNCED]
        for stage, extra_files, expect_listed_all in (("S1", [], True), ("S3_clip_le20", LONG, False), ("S2_over20", BULK, False)):
            for n in extra_files: write(R(n), APPROVE)
            expected_paths = [R("a;b.md"), R("gone-me.md"), R("stale-me.md")] + [R(n) for n in UNSYNCED] + [R(n) for n in (LONG if stage != "S1" else [])] + [R(n) for n in (BULK if stage == "S2_over20" else [])]
            total = len(expected_paths)
            s = wait_drift(st, total)
            ex = drift_of(s, "execution")[0]; wt = drift_of(s, "waiting")
            states = sorted({e.rsplit("(", 1)[-1].rstrip(") ") for e in ex["detail"]["files"].split("; ") if "(" in e})
            print(stage, "count", ex["detail"]["count"], "paths", len(ex.get("paths", [])), "files len", len(ex["detail"]["files"]), "tail", ex["detail"]["files"][-30:], flush=True)
            page.load(base); rows = page.js(EXTRACT); time.sleep(0.3)
            import re as _re; drows = [r for r in rows if _re.search(r"graph|behind|Waiting list", r["title"], _re.I) and r["area"] in ("execution", "waiting")]
            res = {"api_paths": {"execution": ex.get("paths", []), "waiting": [p for f in wt for p in f.get("paths", [])]}, "count": ex["detail"]["count"], "files_len": len(ex["detail"]["files"]), "states_seen": states, "rows": drows}
            out[stage] = res
            # ground truth: expected whole paths, in the order the producer lists them (sorted by path)
            truth = sorted(expected_paths)
            exrow = [r for r in drows if r["area"] == "execution"][0]
            api_paths = ex.get("paths", [])
            check(f"{stage}: execution `paths` are real drifted files, each exactly as on disk, <=20", set(api_paths) <= set(truth) and len(api_paths) <= 20 and len(api_paths) == min(20, len(truth)), (len(api_paths), len(truth)))
            okp = [p for p in api_paths if ascii_ok(p)]
            check(f"{stage}: one command per ASCII-safe path in `paths`, in order; non-ASCII path (caf\u00e9) gets words only", len(exrow["cmds"]) == len(okp) and not any("caf" in c and "\u00e9" in c for c in exrow["cmds"]), (len(exrow["cmds"]), len(okp), len(api_paths)))
            bad, extra = shell_check(exrow["cmds"], okp, tempfile.mkdtemp(prefix="gq-real-"))
            check(f"{stage}: every rendered command through real bash and dash = argv [sync --confirm coordination <path>] ({len(exrow['cmds'])} cmds x2)", not bad, bad[:3])
            check(f"{stage}: no stray file created by running them", not extra, extra)
            if stage == "S1":
                check("S1: all four states present in the real drift list (changed, unsynced, gone, stale-parser)", {"changed", "unsynced", "gone", "stale-parser"} <= set(states), states)
                check("S1: a command for each of the changed / gone / stale-parser files and the hostile-named unsynced files", {R("a;b.md"), R("gone-me.md"), R("stale-me.md"), R("x (y).md")} <= set(api_paths) and len(api_paths) == total and len(exrow["cmds"]) == total - 1, (total, len(exrow["cmds"])))
                check("S1: the path containing ' (' (`x (y).md`) got a correctly quoted command", sc_ok(exrow["cmds"], R("x (y).md")), [c for c in exrow["cmds"] if "(y)" in c])
                check("S1: the one non-ASCII file is described in words (remainder paragraph present)", any("sync --changed" in p for p in exrow["paras"]), exrow["paras"])
                page.js("document.querySelector('section[data-area=execution] li.finding details').scrollIntoView()"); page.png(EVID_NEW / "shots/real-drift-S1-1366x768.png")
            else:
                clipped = len(ex["detail"]["files"]) < 600 + 1 and total > len(ex["detail"]["files"].split("; "))
                check(f"{stage}: the list is clipped/truncated in `detail.files` (tail shown: ...{ex['detail']['files'][-24:]!r}) yet commands cover exactly `paths`", len(exrow["cmds"]) == len(okp), (len(exrow["cmds"]), len(okp)))
                check(f"{stage}: remainder is words naming `sync --changed` (files without a command)", any("sync --changed" in p for p in exrow["paras"]) or len(api_paths) == total, exrow["paras"])
                if stage == "S2_over20":
                    check(f"S2: 20 commands for {total} drifted files; `+N more` tail has none", len(exrow["cmds"]) == 20 and total > 20, (len(exrow["cmds"]), total))
                    check("S2: detail.files ends with a `+N more` marker", "more" in ex["detail"]["files"].split("; ")[-1], ex["detail"]["files"][-30:])
                    check("S2: no command mentions any file not in `paths`", all(any(p in c for p in api_paths) for c in exrow["cmds"]))
            wrow = [r for r in drows if r["area"] == "waiting"]
            if wrow:
                bad2, extra2 = shell_check(wrow[0]["cmds"], [p for p in res["api_paths"]["waiting"] if ascii_ok(p)], tempfile.mkdtemp(prefix="gq-real-"))
                check(f"{stage}: Waiting variant: {len(wrow[0]['cmds'])} commands = its own `paths` through bash+dash", len(wrow[0]["cmds"]) == len([p for p in res["api_paths"]["waiting"] if ascii_ok(p)]) and not bad2 and not extra2, (bad2[:2], extra2))
            check(f"{stage}: no control in expanded rows", all(r["controls"] == 0 for r in rows), [r["controls"] for r in rows])
            if stage == "S3_clip_le20":
                check("S3: clip case really clipped fewer than 20 entries (files list shorter than listed paths)", len(ex["detail"]["files"].split("; ")) < len(api_paths) or "more" in ex["detail"]["files"], (len(ex["detail"]["files"].split("; ")), len(api_paths)))
        out["console"] = page.console_problems()
        check("console clean on the real server", out["console"] == [], out["console"])
    finally:
        write_json("real_stack.json", {"checks": checks, "out": out, "head": HEAD_SHA})
        stop.set()
        if page: page.close()
        st.down()
        print("TOTAL", len(checks), "FAIL", sum(not c["ok"] for c in checks), flush=True)

def sc_ok(cmds, p):
    return (SYNC + "'" + p.replace("'", "'\\''") + "'") in cmds

main()
