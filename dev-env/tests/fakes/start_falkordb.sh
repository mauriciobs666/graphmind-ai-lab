#!/usr/bin/env bash
# Stand-in for start_falkordb.sh -d: a fake database, and its container in the fake docker's list.
set -euo pipefail
tree="$(cd "$(dirname "$0")/../.." && pwd)"
echo "start_falkordb.sh $* web=$FALKORDB_WEB_PORT" >>"$tree/launches.log"
env | sort >"$tree/start_falkordb.env"
if [ -f "$tree/behaviour/start_falkordb.sh" ]; then . "$tree/behaviour/start_falkordb.sh"; fi
/usr/bin/python3 -I "$tree/fakes/add_container.py" "$tree/bin/containers.json" falkordb-dev \
  "$FALKORDB_CONTAINER_NAME" "$FALKORDB_PORT" "$FALKORDB_VOLUME"
setsid /usr/bin/python3 -I "$tree/fakes/fakedb.py" "$FALKORDB_PORT" "$tree/db.bytes" >/dev/null 2>&1 </dev/null &
echo $! >>"$tree/pids"
