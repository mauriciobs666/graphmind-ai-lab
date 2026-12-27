#!/usr/bin/env bash
# Stand-in for start_server.sh and start_agent_team.sh. behaviour/<script name> may change it.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
tree="$(dirname "$here")"
echo "$(basename "$0")" >>"$tree/launches.log"
if [ -f "$tree/behaviour/$(basename "$0")" ]; then . "$tree/behaviour/$(basename "$0")"; fi
exec "$here/server/.venv/bin/python3" "$here/server/.venv/bin/uvicorn" falkorchat.app:app $UVICORN_ARGS
