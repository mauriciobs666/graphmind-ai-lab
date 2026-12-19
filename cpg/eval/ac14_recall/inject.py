"""Raise-injection truth for one function (AC-14 recall, plan `docs/plans/connected-code-graph-p3-tests-recall.md` 2.5).

Usage: ``inject.py COMP RELFILE FUNCQNAME LINE OUTJSON``

COMP is llm-gateway | model-bench | falkor-chat; RELFILE is relative to the repository root. A scratch copy of the repository (``$AC14_WORK/repo``,
made by the caller at the build commit) gets ``raise RuntimeError("ccg-inject")`` as the function's first statement (``ast``); the whole component suite runs
there; the failing node ids are written to OUTJSON (``{"failed", "tail", "rc"}``, plus ``.log``). The copy is restored after each run. Baselines are run
separately (``baseline.py``); truth = failed under injection and passed both baselines.

Environment: ``AC14_WORK`` (required: holds ``repo/``), ``AC14_VENVS`` (a directory of ``venv-<component>/``, default ``/tmp/ccg-coverage``),
``FC_DB_PORT`` (falkor-chat only: its own throwaway FalkorDB port; never the shared store), ``AC14_REPO`` (the source repository, default this one).
"""
import ast, json, os, re, shutil, subprocess, sys

REPO = os.environ.get("AC14_REPO") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
DIRS = {"llm-gateway": ("llm-gateway", "src"), "model-bench": ("model-bench", "."), "falkor-chat": ("falkor-chat/server", ".")}


def main(argv):
    if len(argv) != 6:
        print(__doc__); return 2
    comp, relfile, qname, line, out = argv[1:6]
    line = int(line)
    S = os.environ["AC14_WORK"]
    venvs = os.environ.get("AC14_VENVS", "/tmp/ccg-coverage")
    cdir, pyp = DIRS[comp]
    work = f"{S}/repo/{cdir}"
    target = f"{S}/repo/{relfile}"
    orig = f"{REPO}/{relfile}"
    src = open(orig).read()
    tree = ast.parse(src)
    hit = None
    short = qname.split(".")[-1]
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == short:
            lo = min([n.lineno] + [d.lineno for d in n.decorator_list]); hi = n.end_lineno
            if lo <= line <= hi:
                if hit is None or n.lineno >= hit.lineno:
                    hit = n
    if hit is None:
        json.dump({"skip": "function not found by ast"}, open(out, "w")); return 0
    hit.body.insert(0, ast.parse('raise RuntimeError("ccg-inject")').body[0])
    ast.fix_missing_locations(tree)
    open(target, "w").write(ast.unparse(tree) + "\n")
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=f"{work}/{pyp}")
    if comp == "falkor-chat":
        env.update(FALKORDB_HOST="127.0.0.1", FALKORDB_PORT=os.environ["FC_DB_PORT"])
    py = f"{venvs}/venv-{comp}/bin/python"
    try:
        p = subprocess.run([py, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--tb=no", "-rfE"], cwd=work, env=env, capture_output=True, text=True, timeout=360)
    except subprocess.TimeoutExpired:
        json.dump({"failed": [], "tail": "TIMEOUT", "rc": -1}, open(out, "w"))
        print("timeout"); return 0
    finally:
        shutil.copyfile(orig, target)
    open(out + ".log", "w").write(p.stdout[-20000:])
    failed = sorted(set(re.findall(r"^(?:FAILED|ERROR) (\S+)", p.stdout, re.M)))
    json.dump({"failed": failed, "tail": p.stdout.strip().splitlines()[-1], "rc": p.returncode}, open(out, "w"))
    print(comp, qname, len(failed), p.stdout.strip().splitlines()[-1])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
