#!/usr/bin/env bash
set -euo pipefail

# setup.sh — create/refresh the virtualenv for the dashboard.
#
# Idempotent. Installs the component with its `dev` extra plus the in-repo
# coordination-graph (editable), then imports both as a smoke test.
#
# Usage:
#   dashboard/setup.sh              # create/update dashboard/.venv
#   dashboard/setup.sh --recreate   # delete and rebuild .venv from scratch
#   dashboard/setup.sh --help
#
# Env overrides: PYTHON (default: python3; needs >= 3.12)

usage() {
  cat <<'EOF'
Usage: setup.sh [--recreate] [-h|--help]

  (no args)     create dashboard/.venv if missing, install the package with its
                `dev` extra and the editable ../coordination-graph
  --recreate    remove an existing .venv first
  -h, --help    show this help

Env overrides: PYTHON (default: python3)
EOF
}

RECREATE=0
while [ $# -gt 0 ]; do
  case "$1" in
    --recreate) RECREATE=1 ;;
    -h|--help)  usage; exit 0 ;;
    *)          echo "setup.sh: unknown option '$1'" >&2; usage >&2; exit 2 ;;
  esac
  shift
done

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="$HERE/.venv"
PYTHON="${PYTHON:-python3}"

if ! command -v "$PYTHON" >/dev/null 2>&1; then
  echo "setup.sh: '$PYTHON' not found on PATH. Install Python >= 3.12 or set PYTHON=." >&2
  exit 1
fi

if ! "$PYTHON" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)'; then
  echo "setup.sh: Python >= 3.12 required, found $("$PYTHON" -V 2>&1)." >&2
  exit 1
fi

if [ "$RECREATE" -eq 1 ] && [ -d "$VENV" ]; then
  echo "── removing existing venv ───────────────────────────────"
  rm -rf "$VENV"
fi

if [ -x "$VENV/bin/python" ]; then
  echo "── venv present ($("$VENV/bin/python" -V 2>&1)) ─────────────────"
else
  if [ -d "$VENV" ]; then rm -rf "$VENV"; fi
  echo "── creating venv with $("$PYTHON" -V 2>&1) ──────────────────────"
  "$PYTHON" -m venv "$VENV"
fi

echo "── installing dashboard[dev] and coordination-graph ─────"
"$VENV/bin/python" -m pip install --disable-pip-version-check \
  -e "$HERE[dev]" -e "$HERE/../coordination-graph"

echo "── smoke: importing runtime dependencies ────────────────"
"$VENV/bin/python" - <<'PY'
from importlib.metadata import version

import coordgraph  # noqa: F401 — the editable in-repo library
import dashboard  # noqa: F401 — the package itself
import falkordb  # noqa: F401 — the graph client

print(f"  falkordb   {version('falkordb')}")
print(f"  dashboard  {dashboard.__version__}")
PY

cat <<EOF

Setup OK. Next (run from the dashboard/ directory, never the repo root):
  cd $HERE && .venv/bin/pytest -q
EOF
