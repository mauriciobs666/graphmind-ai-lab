#!/usr/bin/env bash
set -euo pipefail

# run.sh — start the dashboard from the host venv, in the foreground.
#
# Usage: dashboard/run.sh          (configure with DASHBOARD_* environment variables)
#
# Everything is resolved from this script's own location, so the working directory the
# caller happens to be in does not matter. Every COORDGRAPH_* variable is removed first: the
# coordgraph library would read COORDGRAPH_WI_ROOT into sys.path, i.e. run foreign code
# inside this LAN-facing process (the service refuses to start with one set, too). `-I`
# (isolated mode) likewise ignores PYTHONPATH and the user site, so no foreign `dashboard` or
# `coordgraph` package can be imported from the environment.

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="$HERE/.venv/bin/python"

if [ ! -x "$PY" ]; then
  echo "dashboard/run.sh: no venv at $HERE/.venv — run dashboard/setup.sh first." >&2
  exit 1
fi

scrub=()
while IFS= read -r name; do
  scrub+=(-u "$name")
done < <(compgen -e | { grep '^COORDGRAPH_' || true; })

exec env ${scrub[@]+"${scrub[@]}"} "$PY" -I -m dashboard "$@"
