#!/usr/bin/env bash
# TP-002: refused starts. Each must exit non-zero with a cause, no listener, no marker. Uses a free port; env scrubbed except what is set here.
cd /
P=${1:?port}
run() { # label, env...
  local label=$1; shift
  out=$(env -i PATH=/usr/local/bin:/usr/bin:/bin HOME=$HOME "$@" timeout 15 /home/mauricio/prg/graphmind-ai-lab/dashboard/run.sh 2>&1); rc=$?
  echo "== $label rc=$rc"; echo "$out" | grep -v Warning | tail -3
  ss -ltn | grep -c ":$P " | sed 's/^/listeners on port: /'
}
run "COORDGRAPH_WI_ROOT set (passed through env -i, run.sh scrubs it)" DASHBOARD_PORT=$P COORDGRAPH_WI_ROOT=/tmp/x
run "DASHBOARD_PORT blank" DASHBOARD_PORT=
run "DASHBOARD_CYCLE_S=50" DASHBOARD_PORT=$P DASHBOARD_CYCLE_S=50
