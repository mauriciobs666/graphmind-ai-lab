"""One baseline run of a component's whole suite in the scratch copy (AC-14 recall, plan 2.5): ``baseline.py COMP TAG OUTDIR``.

Writes ``OUTDIR/base_<COMP>_<TAG>.json`` (``{"failed", "tail"}``); run it twice per component (TAG 1, 2): a test failing in either is not truth.
Environment as ``inject.py``: ``AC14_WORK`` (holds ``repo/``), ``AC14_VENVS``, and ``FC_DB_PORT`` for falkor-chat (its own throwaway FalkorDB).
"""
import json, os, re, subprocess, sys

DIRS = {"llm-gateway": ("llm-gateway", "src"), "model-bench": ("model-bench", "."), "falkor-chat": ("falkor-chat/server", ".")}


def main(argv):
    if len(argv) != 4:
        print(__doc__); return 2
    comp, tag, outdir = argv[1:4]
    S = os.environ["AC14_WORK"]
    venvs = os.environ.get("AC14_VENVS", "/tmp/ccg-coverage")
    cdir, pyp = DIRS[comp]
    work = f"{S}/repo/{cdir}"
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=f"{work}/{pyp}")
    if comp == "falkor-chat":
        env.update(FALKORDB_HOST="127.0.0.1", FALKORDB_PORT=os.environ["FC_DB_PORT"])
    p = subprocess.run([f"{venvs}/venv-{comp}/bin/python", "-m", "pytest", "-q", "-p", "no:cacheprovider", "--tb=no", "-rfE"], cwd=work, env=env, capture_output=True, text=True, timeout=1500)
    failed = sorted(set(re.findall(r"^(?:FAILED|ERROR) (\S+)", p.stdout, re.M)))
    json.dump({"failed": failed, "tail": p.stdout.strip().splitlines()[-1]}, open(f"{outdir}/base_{comp}_{tag}.json", "w"))
    print(comp, tag, len(failed), p.stdout.strip().splitlines()[-1])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
