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
# Usage: run_coverage.sh [--out DIR] [--work DIR] [--repo-id ID] [--only NAME[,NAME]] [-h]
#   NAME is llm-gateway | model-bench | falkor-chat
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
IMAGE="${FALKORDB_IMAGE:-falkordb/falkordb:v4.18.11}"

while [ $# -gt 0 ]; do
  case "$1" in
    --out) OUT="$2"; shift ;;
    --work) WORK="$2"; shift ;;
    --repo-id) REPO_ID="$2"; shift ;;
    --only) ONLY="$2"; shift ;;
    -h|--help) sed -n '2,/^set -e/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "run_coverage.sh: unknown option '$1'" >&2; exit 2 ;;
  esac
  shift
done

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

stop_db() { if [ -n "$DB_NAME" ]; then docker stop "$DB_NAME" >/dev/null 2>&1 || true; DB_NAME=""; fi; }

run_one() {  # run_one NAME
  local name="$1" dir venv w o t0 rc dirty
  dir="$(comp_dir "$name")"; venv="$WORK/venv-$name"; w="$WORK/$name"; o="$OUT/$name"
  mkdir -p "$w" "$o"
  dirty="$(git -C "$REPO" status --porcelain -- "$dir" | grep -v '^??' || true)"
  [ -z "$dirty" ] || echo "WARNING $name: tracked files modified in the working tree (coverage measures them, not HEAD): $(echo "$dirty" | wc -l) file(s)" | tee -a "$OUT/summary.txt" >&2
  make_venv "$name" "$dir"
  local envs=(PYTHONDONTWRITEBYTECODE=1 "COVERAGE_FILE=$w/.coverage" "PYTHONPATH=$REPO/$dir/$(comp_pypath "$name")")
  if [ "$name" = falkor-chat ]; then
    start_db
    envs+=(FALKORDB_HOST=127.0.0.1 "FALKORDB_PORT=$DB_PORT")
  fi
  rm -f "$w"/.coverage*
  t0=$(date +%s)
  set +e
  ( cd "$REPO/$dir" && env "${envs[@]}" "$venv/bin/python" -m pytest -q -p no:cacheprovider \
      --cov="$REPO/$dir" --cov-context=test --cov-report= \
      --cov-config="$WORK/coveragerc" ) > "$w/pytest.log" 2>&1
  rc=$?
  set -e
  stop_db
  ( cd "$REPO/$dir" && env "${envs[@]}" "$venv/bin/python" -m coverage json --rcfile="$WORK/coveragerc" \
      --show-contexts -o "$w/coverage.raw.json" -q ) >> "$w/pytest.log" 2>&1
  "$PYTHON" -I - "$w/coverage.raw.json" "$o/coverage.json" "$o/sidecar.json" "$REPO" "$dir" "$REPO_ID" "$COMMIT" "$(comp_root "$name")" "coverage.py+pytest-cov $("$venv/bin/python" -m coverage --version | head -1 | sed 's/Coverage.py, version //;s/ with.*//')" <<'PY'
import datetime, json, os, sys
raw, out, side, repo, comp, repo_id, commit, mroot, tool = sys.argv[1:10]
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
json.dump({"repoId": repo_id, "commit": commit, "collectedAt": now, "tool": tool, "measuredRoots": [mroot]}, open(side, "w"))
PY
  local secs=$(( $(date +%s) - t0 ))
  echo "$name: pytest exit $rc, ${secs}s, $(grep -E '^(=+ )?[0-9]+ (passed|failed)|passed|failed' "$w/pytest.log" | tail -1)" | tee -a "$OUT/summary.txt"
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
