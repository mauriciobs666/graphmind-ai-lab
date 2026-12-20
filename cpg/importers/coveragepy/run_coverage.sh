#!/usr/bin/env bash
# run_coverage.sh - produce the per-test coverage sidecars the C3 importer (cpg/importers/coveragepy/)
# loads, for the llm-gateway, model-bench and falkor-chat/server suites (ccg P3 C4,
# docs/plans/connected-code-graph-p3.md section 3.3).
#
# For each component, ONE AT A TIME (the machine has crashed under parallel load):
#   1. a scratch venv OUTSIDE the repo (<work>/venv-<name>) holding the component's declared
#      dependencies (pyproject.toml: [project].dependencies + the dev extra, less ruff) plus
#      pytest-cov/coverage. Nothing is installed into the component, no lockfile or manifest is
#      touched, the package itself is NOT pip-installed (PYTHONPATH points at its source, so no
#      egg-info is written into the tree);
#   2. the suite runs with the component as the working directory (repo rule), `--cov-context=test`;
#   3. `coverage json --show-contexts`, then every path and every context node id is prefixed with
#      the component's repo-relative directory, because the importer's paths are repository-relative
#      (the repo root is the ccg repository, not the component), and the sidecar
#      {repoId, commit, collectedAt, tool, measuredRoots} is written next to it. measuredRoots is the
#      component's package root (llm-gateway/src/llmgateway, model-bench/modelbench,
#      falkor-chat/server/falkorchat): the directories whose files the run is authoritative for. The
#      importer refuses a sidecar without it, or with a root no report file lies under.
# falkor-chat/server needs a FalkorDB: the script starts its OWN throwaway container
# (no volume, an unused loopback port, a name unique to this run) and stops exactly that name on exit.
# It never reads or writes the shared falkordb-dev (6379) or any other store.
#
# Output: <out>/<name>/coverage.json and <out>/<name>/sidecar.json (what the importer reads),
#         <out>/summary.txt (exit code, test counts, seconds per component);
#         <work>/<name>/pytest.log (+ raw coverage data), <work>/venv-<name>, <work>/coveragerc.
# --out  where the reports land. Default <repo>/cpg/.ccg-work/coverage (inside the checkout,
#        gitignored by cpg/.gitignore): the importer refuses a report that escapes the checkout.
# --work scratch area for venvs, logs and coveragerc; must be OUTSIDE the repo.
#        Default ${TMPDIR:-/tmp}/ccg-coverage.
# Coverage is only valid at the commit it measured: run it at the commit you then refresh.
#
# The three components are three entries of ONE repository, loaded as a manifest list (paths relative
# to the checkout; add under the repository's entry in the system manifest, with the default --out):
#   coverage:
#     - {report: cpg/.ccg-work/coverage/llm-gateway/coverage.json, sidecar: cpg/.ccg-work/coverage/llm-gateway/sidecar.json}
#     - {report: cpg/.ccg-work/coverage/model-bench/coverage.json, sidecar: cpg/.ccg-work/coverage/model-bench/sidecar.json}
#     - {report: cpg/.ccg-work/coverage/falkor-chat/coverage.json, sidecar: cpg/.ccg-work/coverage/falkor-chat/sidecar.json}
# (an entry may add `format: coveragepy-json`, the only value.) With a custom --out inside the checkout,
# substitute its path relative to the checkout.
#
# Out-of-process tests and shared fixtures (ccg P3 D-9 U2b, docs/plans/connected-code-graph-p3-tests-recall.md 2.3): the pytest
# process gets the plugin ccg_cov_plugin (spawn log, fixture contexts, facts record) and runs under `bash -c 'CCG_COV_MAIN=$$ exec ..'`;
# ccg_childcov.install_hook puts the child hook, its .pth, config and the child rcfile (parallel, sigterm, patch = _exit) into the
# throwaway venv's site-packages and <work>/<name>/run, so a Python child a test starts is measured to <work>/<name>/run/child. After
# pytest exits the flag file is removed (so coverage json and post-processing start no child coverage), the script waits up to
# CCG_CHILD_WAIT (default 10) seconds for the spawned pids, and ccg_childcov.py postprocess adds each child's lines to the
# launching test's contexts. The sidecar gains `processes` {testsLaunching, testsUnmeasured, unattributedChildren} and
# `fixtures` {unattributedTests} and, when the facts record states it, `stateCoupled` {tests}; <out>/<name>/facts.json is the facts record. The summary adds the child data file count and bytes;
# the run fails when <work> exceeds CCG_WORK_LIMIT_BYTES (default 2 GB). Nothing under the component or its own venv is touched.
#
# Usage: run_coverage.sh [--out DIR] [--work DIR] [--repo-id ID] [--only NAME[,NAME]] [--children on|off]
#                        [--pytest-args "ARGS"] [-h]
#   NAME is llm-gateway | model-bench | falkor-chat
#   --children off  installs the hook inactive (no child is measured; the plugin, fixtures and facts still run). Default on.
#   --pytest-args   extra pytest arguments, split on spaces (e.g. a -k selection for a smoke run).
# Env:   PYTHON (default python3, >= 3.12)   FALKORDB_IMAGE (default falkordb/falkordb:v4.18.11)
#        COVERAGE_REPO_ID (default: the repo directory name; --repo-id wins)
# Red tests do not stop the run: they are counted in summary.txt and the coverage of the passing
# ones is still emitted.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
OUT="$REPO/cpg/.ccg-work/coverage"
WORK="${TMPDIR:-/tmp}/ccg-coverage"
REPO_ID="${COVERAGE_REPO_ID:-$(basename "$REPO")}"
ONLY="llm-gateway,model-bench,falkor-chat"
PYTHON="${PYTHON:-python3}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CHILDREN=on
PYTEST_EXTRA=()
IMAGE="${FALKORDB_IMAGE:-falkordb/falkordb:v4.18.11}"

while [ $# -gt 0 ]; do
  case "$1" in
    --out) OUT="$2"; shift ;;
    --work) WORK="$2"; shift ;;
    --repo-id) REPO_ID="$2"; shift ;;
    --only) ONLY="$2"; shift ;;
    --children) CHILDREN="$2"; shift ;;
    --pytest-args) read -ra PYTEST_EXTRA <<< "$2"; shift ;;
    -h|--help) sed -n '2,/^set -e/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "run_coverage.sh: unknown option '$1'" >&2; exit 2 ;;
  esac
  shift
done

case "$CHILDREN" in on|off) ;; *) echo "run_coverage.sh: --children takes on or off" >&2; exit 2 ;; esac
case "$WORK" in "$REPO"|"$REPO"/*) echo "run_coverage.sh: --work must be outside the repo tree" >&2; exit 2 ;; esac
(umask 077; mkdir -p "$OUT" "$WORK")   # a new .ccg-work (or any new parent) is private, not at the caller's umask
COMMIT="$(git -C "$REPO" rev-parse HEAD)"
: >> "$OUT/summary.txt"
echo "commit $COMMIT  repoId $REPO_ID" >> "$OUT/summary.txt"

DB_NAME=""
cleanup() {
  if [ -n "$DB_NAME" ]; then docker stop "$DB_NAME" >/dev/null 2>&1 || true; fi
}
trap cleanup EXIT

# component name -> repo-relative dir (also the cwd of the run)
comp_dir() { case "$1" in llm-gateway) echo llm-gateway ;; model-bench) echo model-bench ;; falkor-chat) echo falkor-chat/server ;; *) return 1 ;; esac; }
# component name -> measuredRoots (repo-relative package root written into the sidecar)
comp_root() { case "$1" in llm-gateway) echo llm-gateway/src/llmgateway ;; model-bench) echo model-bench/modelbench ;; falkor-chat) echo falkor-chat/server/falkorchat ;; esac; }
# component name -> PYTHONPATH roots (relative to the component dir)
comp_pypath() { case "$1" in llm-gateway) echo src ;; model-bench) echo . ;; falkor-chat) echo . ;; esac; }

make_venv() {  # make_venv NAME DIR
  local name="$1" dir="$2" venv="$WORK/venv-$1"
  [ -x "$venv/bin/python" ] || "$PYTHON" -m venv "$venv"
  "$PYTHON" -I - "$REPO/$dir/pyproject.toml" > "$WORK/reqs-$name.txt" <<'PY'
import sys, tomllib
p = tomllib.load(open(sys.argv[1], "rb"))["project"]
reqs = list(p.get("dependencies", [])) + list(p.get("optional-dependencies", {}).get("dev", []))
for r in reqs:
    if not r.lower().startswith("ruff"):
        print(r)
PY
  echo "pytest-cov" >> "$WORK/reqs-$name.txt"
  "$venv/bin/python" -m pip install -q --disable-pip-version-check -r "$WORK/reqs-$name.txt" coverage
}

start_db() {  # sets DB_NAME and DB_PORT
  local port
  port="$("$PYTHON" -I -c '
import socket
bad = {6379, 6390, 16390, 16400, 3000}
for _ in range(50):
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close()
    if p not in bad:
        print(p); break
')"
  DB_NAME="ccg-c4-falkordb-$$"
  docker run -d --rm --name "$DB_NAME" -p "127.0.0.1:$port:6379" "$IMAGE" >/dev/null
  DB_PORT="$port"
  local i
  for i in $(seq 1 60); do
    if redis-cli -h 127.0.0.1 -p "$DB_PORT" ping 2>/dev/null | grep -q PONG; then return 0; fi
    sleep 1
  done
  echo "run_coverage.sh: throwaway FalkorDB did not answer on $DB_PORT" >&2
  return 1
}

ccg_childcov() {  # ccg_childcov FUNCTION ARG... : call a function of ccg_childcov.py (the one source of the hook and its rules)
  "$PYTHON" -I -c 'import sys; sys.path.insert(0, sys.argv[1]); import ccg_childcov as c; getattr(c, sys.argv[2])(*sys.argv[3:])' "$HERE" "$@"
}

install_child_hook() {  # install_child_hook VENV_PYTHON RUN_DIR SOURCE ACTIVE(1|0)
  local sp
  sp="$("$1" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
  "$PYTHON" -I -c 'import json, sys; sys.path.insert(0, sys.argv[1]); import ccg_childcov as c
c.install_hook(sys.argv[2], sys.argv[3], sys.argv[4], ["*/tests/*", "*/site-packages/*"], sys.argv[5] == "1")' "$HERE" "$sp" "$2" "$3" "$4"
}

wait_children() {  # wait_children RUN_DIR : up to CCG_CHILD_WAIT s for the pids a test spawned; prints the survivors, kills nothing
  local pids p alive deadline=$(( SECONDS + ${CCG_CHILD_WAIT:-10} ))
  pids="$("$PYTHON" -I -c '
import json, sys
try:
    for ln in open(sys.argv[1] + "/spawns.jsonl"):
        if ln.strip():
            print(json.loads(ln)["pid"])
except FileNotFoundError:
    pass' "$1" | sort -u)"
  while :; do
    alive=0
    for p in $pids; do if kill -0 "$p" 2>/dev/null; then alive=$(( alive + 1 )); fi; done
    if [ "$alive" -eq 0 ] || [ "$SECONDS" -ge "$deadline" ]; then break; fi
    sleep 0.2
  done
  echo "$alive"
}

sidecar_counts() {  # sidecar_counts SIDECAR : the processes/fixtures counts as one summary phrase
  "$PYTHON" -I -c '
import json, sys
s = json.load(open(sys.argv[1]))
p, f = s.get("processes"), s.get("fixtures")
if p and f:
    print("launching %d, unmeasured %d, unattributed children %d, unattributed fixture tests %d" % (
        p["testsLaunching"], p["testsUnmeasured"], p["unattributedChildren"], f["unattributedTests"]))
else:
    print("facts record absent")' "$1"
}

stop_db() { if [ -n "$DB_NAME" ]; then docker stop "$DB_NAME" >/dev/null 2>&1 || true; DB_NAME=""; fi; }

run_one() {  # run_one NAME
  local name="$1" dir venv w o t0 rc dirty run facts survivors child_n child_bytes work_bytes limit
  dir="$(comp_dir "$name")"; venv="$WORK/venv-$name"; w="$WORK/$name"; o="$OUT/$name"
  mkdir -p "$w" "$o"
  dirty="$(git -C "$REPO" status --porcelain -- "$dir" | grep -v '^??' || true)"
  [ -z "$dirty" ] || echo "WARNING $name: tracked files modified in the working tree (coverage measures them, not HEAD): $(echo "$dirty" | wc -l) file(s)" | tee -a "$OUT/summary.txt" >&2
  make_venv "$name" "$dir"
  local envs=(PYTHONDONTWRITEBYTECODE=1 "COVERAGE_FILE=$w/.coverage" "PYTHONPATH=$REPO/$dir/$(comp_pypath "$name"):$HERE")
  if [ "$name" = falkor-chat ]; then
    start_db
    envs+=(FALKORDB_HOST=127.0.0.1 "FALKORDB_PORT=$DB_PORT")
  fi
  rm -f "$w"/.coverage*
  run="$w/run"; facts="$w/facts.json"
  rm -rf "$run" "$facts"
  install_child_hook "$venv/bin/python" "$run" "$REPO/$dir" "$([ "$CHILDREN" = on ] && echo 1 || echo 0)"
  t0=$(date +%s)
  set +e
  # COVERAGE_FILE (the main run's, for pytest-cov) is inherited by an unscrubbed child; the hook overrides it in the child, whose
  # data_file is <run>/child/.coverage (the child rcfile), never under $w/.coverage*.
  ( cd "$REPO/$dir" && env "${envs[@]}" bash -c 'export CCG_COV_MAIN=$$; exec "$@"' _ "$venv/bin/python" -m pytest -q -p no:cacheprovider \
      -p ccg_cov_plugin "--ccg-run-dir=$run" "--ccg-facts=$facts" "--ccg-component=$name" "--ccg-commit=$COMMIT" \
      --cov="$REPO/$dir" --cov-context=test --cov-report= \
      --cov-config="$WORK/coveragerc" "${PYTEST_EXTRA[@]}" ) > "$w/pytest.log" 2>&1
  rc=$?
  set -e
  stop_db
  ccg_childcov deactivate "$run"   # the flag would make every later use of the venv Python start child coverage
  survivors=0
  if [ "$CHILDREN" = on ]; then survivors="$(wait_children "$run")"; fi
  ( cd "$REPO/$dir" && env "${envs[@]}" "$venv/bin/python" -m coverage json --rcfile="$WORK/coveragerc" \
      --show-contexts -o "$w/coverage.raw.json" -q ) >> "$w/pytest.log" 2>&1
  "$venv/bin/python" "$HERE/ccg_childcov.py" postprocess --run-dir "$run" --raw "$w/coverage.raw.json" --out "$w/coverage.merged.json" \
      $([ ! -f "$facts" ] || echo "--facts $facts") --base "$REPO/$dir" >> "$w/pytest.log" 2>&1
  [ ! -f "$facts" ] || cp "$facts" "$o/facts.json"
  "$PYTHON" -I - "$w/coverage.merged.json" "$o/coverage.json" "$o/sidecar.json" "$REPO" "$dir" "$REPO_ID" "$COMMIT" "$(comp_root "$name")" "coverage.py+pytest-cov $("$venv/bin/python" -m coverage --version | head -1 | sed 's/Coverage.py, version //;s/ with.*//')" "$facts" <<'PY'
import datetime, json, os, sys
raw, out, side, repo, comp, repo_id, commit, mroot, tool = sys.argv[1:10]
facts_path = sys.argv[10] if len(sys.argv) > 10 else ""
doc = json.load(open(raw))
def rel(p):
    p = os.path.relpath(p, os.path.join(repo, comp)) if os.path.isabs(p) else p
    return comp + "/" + p
def ctx(c):
    return c if c == "" else comp + "/" + c   # node ids are rootdir (= component dir) relative
files = {}
for p, e in doc["files"].items():
    q = rel(p)
    e = {k: v for k, v in e.items() if k in ("contexts", "executed_lines", "missing_lines", "summary")}
    e["contexts"] = {ln: [ctx(c) for c in cs] for ln, cs in e.get("contexts", {}).items()}
    files[q] = e
json.dump({"meta": doc["meta"], "files": files}, open(out, "w"), separators=(",", ":"))
now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
sidecar = {"repoId": repo_id, "commit": commit, "collectedAt": now, "tool": tool, "measuredRoots": [mroot]}
if facts_path and os.path.exists(facts_path):   # the facts record: absent (a crashed run) leaves the keys out, which reads as unknown
    tests = json.load(open(facts_path))
    facts = tests
    def launches(rec):   # a launch coverage could measure if it were a Python child (the classifier's PU definition)
        return [x for x in rec["launches"] if x["pythonCapable"] or x["kind"] in ("fork", "system")]
    sidecar["processes"] = {
        "testsLaunching": sum(1 for r in facts["tests"].values() if launches(r)),
        "testsUnmeasured": sum(1 for r in facts["tests"].values() if any(x.get("dataFile") is False for x in launches(r))),
        "unattributedChildren": facts["unattributedChildren"]}
    sidecar["fixtures"] = {"unattributedTests": sum(1 for r in facts["tests"].values()
                                                   if any(f["repoDefined"] and f["scope"] in ("package", "session") for f in r["fixtures"]))}
    if "stateCoupledTests" in facts:   # absent = an old record = unknown, so the key stays out
        sidecar["stateCoupled"] = {"tests": len(facts["stateCoupledTests"])}
json.dump(sidecar, open(side, "w"))
PY
  local secs=$(( $(date +%s) - t0 ))
  child_n="$(find "$run/child" -name '.coverage.*' 2>/dev/null | wc -l)"
  child_bytes="$(du -sb "$run/child" 2>/dev/null | cut -f1)"
  echo "$name: pytest exit $rc, ${secs}s, $(grep -E '^(=+ )?[0-9]+ (passed|failed)|passed|failed' "$w/pytest.log" | tail -1)" | tee -a "$OUT/summary.txt"
  echo "$name: children $CHILDREN, $child_n data file(s), ${child_bytes:-0} bytes, $survivors process(es) still running after the wait (counted unmeasured), $(sidecar_counts "$o/sidecar.json")" | tee -a "$OUT/summary.txt"
  work_bytes="$(du -sb "$WORK" | cut -f1)"; limit="${CCG_WORK_LIMIT_BYTES:-2147483648}"
  if [ "$work_bytes" -gt "$limit" ]; then
    echo "$name: FAILED, $WORK holds $work_bytes bytes, above the limit $limit" | tee -a "$OUT/summary.txt" >&2
    exit 1
  fi
}

# coverage config shared by the three runs: line coverage, relative paths, no sources outside the component
cat > "$WORK/coveragerc" <<'EOF'
[run]
relative_files = false
omit = */tests/*, */site-packages/*
[json]
show_contexts = true
EOF

IFS=, read -ra NAMES <<< "$ONLY"
for n in "${NAMES[@]}"; do
  comp_dir "$n" >/dev/null || { echo "run_coverage.sh: unknown component '$n'" >&2; exit 2; }
  run_one "$n"
done
echo "reports under $OUT (summary.txt, <name>/coverage.json, <name>/sidecar.json); logs and venvs under $WORK"
