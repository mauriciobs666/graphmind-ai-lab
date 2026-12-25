#!/usr/bin/env bash
# Stand-in for cpg/infra/ccg-falkordb.sh up.
set -euo pipefail
tree="$(cd "$(dirname "$0")/../.." && pwd)"
echo "ccg-falkordb.sh $*" >>"$tree/launches.log"
env | sort >"$tree/ccg.env"
if [ -f "$tree/behaviour/ccg-falkordb.sh" ]; then . "$tree/behaviour/ccg-falkordb.sh"; fi
/usr/bin/python3 -I "$tree/fakes/add_container.py" "$tree/bin/containers.json" ccg-falkordb \
  "$CCG_FALKORDB_NAME" "$CCG_FALKORDB_PORT"
