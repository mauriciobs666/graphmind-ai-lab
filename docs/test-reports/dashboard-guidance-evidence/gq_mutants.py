"""Mutants on COPIES of HEAD's web dir (scratchpad only; the tree is never edited). Each must turn the named probe red. Usage: dashboard/.venv/bin/python -I gq_mutants.py"""
import sys, os, re, json, shutil, subprocess, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pathlib import Path
from gqlib import *
PY = str(DASH / ".venv/bin/python"); HERE = Path(__file__).resolve().parent
base = head_web(); G = (base / "guidance.js").read_text()
def mutate(name, fn):
    dst = Path(os.environ["QA_DIR"]) / f"mutant-{name}"; shutil.rmtree(dst, ignore_errors=True); shutil.copytree(base, dst)
    new = fn(G)
    assert new != G, name
    (dst / "guidance.js").write_text(new); return dst
M = {
 "no-quoting": lambda g: g.replace("""const quoted = "'" + path.replace(/'/g, () => "'\\\\''") + "'";""", "const quoted = path;"),
 "first-quote-only": lambda g: g.replace("path.replace(/'/g,", "path.replace(\"'\","),
 "drop-leading-dash-rule": lambda g: g.replace("    if (path[0] === '-') return null;\n", ""),
 "cmd-from-more-entry": lambda g: g.replace("const cmds = pathsOf(finding).map(syncCommand).filter((s) => s !== null);",
        "const fl = finding && finding.detail && typeof finding.detail.files === 'string' ? finding.detail.files.split('; ').map((e) => e.replace(/ \\([^)]*\\)$/, '')) : [];\n    const cmds = pathsOf(finding).concat(fl).map(syncCommand).filter((s) => s !== null);"),
 "delete-one-entry": lambda g: re.sub(r"    \['finding:falkor-chat\|timeout', \{.*?\n    \}\],\n", "", g, flags=re.S),
 "planted-button": lambda g: g.replace("const dl = element('dl', 'guidance');", "const dl = element('dl', 'guidance');\n    dl.appendChild(element('button', null, 'fix it'));"),
}
res = {}
def run(script, web, out):
    p = subprocess.run([PY, "-I", str(HERE / script), str(web), out], capture_output=True, text=True, cwd=str(HERE))
    return [l for l in p.stdout.splitlines() if l.startswith("FAIL") or l.startswith("pairs:") or l.startswith("TOTAL")]
for name, probe in (("no-quoting", "gq_ac13_drift.py"), ("first-quote-only", "gq_ac13_drift.py"), ("drop-leading-dash-rule", "gq_ac13_drift.py"),
                    ("cmd-from-more-entry", "gq_ac13_drift.py"), ("delete-one-entry", "gq_ac13_matrix.py")):
    web = mutate(name, M[name]); out = f"mutant_{name}.json"
    lines = run(probe, web, out); res[name] = {"probe": probe, "output": [l[:240] for l in lines]}
    print(name, "->", probe, [l[:160] for l in lines], flush=True)
# planted button: inline probe
web = mutate("planted-button", M["planted-button"])
d = FixtureDash(fixture("kinds"), web_dir=web); page = Page(); page.load(d.url); page.js("document.querySelectorAll('details').forEach(x=>x.open=true)")
n = page.js("document.querySelectorAll('button, form, [onclick], [role=button], a[href], input, select, textarea').length")
res["planted-button"] = {"probe": "selector count after expanding everything", "controls_found": n}; print("planted-button -> controls found:", n)
page.close(); d.close()
for k in res: pass
write_json("mutants.json", {"head": HEAD_SHA, "mutants": res})
