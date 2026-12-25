#!/usr/bin/env bash
# Stand-in for cpg/infra/ccg-falkordb.sh up and down.
set -euo pipefail
tree="$(cd "$(dirname "$0")/../.." && pwd)"
echo "ccg-falkordb.sh $*" >>"$tree/launches.log"
env | sort >"$tree/ccg.env"
if [ -f "$tree/behaviour/ccg-falkordb.sh" ]; then . "$tree/behaviour/ccg-falkordb.sh"; fi
if [ "$1" = down ]; then
  exec /usr/bin/python3 -I -c 'import json, sys
found = [c for c in json.load(open(sys.argv[1])) if c["Name"] != "/" + sys.argv[2]]
json.dump(found, open(sys.argv[1], "w"))' "$tree/bin/containers.json" "$CCG_FALKORDB_NAME"
fi
/usr/bin/python3 -I "$tree/fakes/add_container.py" "$tree/bin/containers.json" ccg-falkordb \
  "$CCG_FALKORDB_NAME" "$CCG_FALKORDB_PORT"
