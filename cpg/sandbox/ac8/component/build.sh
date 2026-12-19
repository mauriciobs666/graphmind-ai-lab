#!/usr/bin/env bash
set -euo pipefail
# build.sh -- build the AC-8 real-component image `ccg-ac8-component:<hash>` (C-1001 CO-10).
#   build.sh               build it if its tag is absent (idempotent); prints the tag on stdout
#   build.sh --print-tag   print the tag, build nothing
# The tag is the first 12 hex chars of sha256 over a deterministic tar of exactly the build context: the Dockerfile, `ccg/`, `clients/` and `importers/`
# (no __pycache__, no tests), mtime 0, owner 0, sorted. Diagnostics go to stderr. Network is needed for a build (the pip pins).
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CPG="$(cd "$HERE/../../.." && pwd)"
REPO="${CCG_AC8_COMPONENT_REPO:-ccg-ac8-component}"
ctx() {   # the build context as a deterministic tar on stdout
  local d; d=$(mktemp -d); trap 'rm -rf "$d"' RETURN
  cp "$HERE/Dockerfile" "$d/Dockerfile"
  (cd "$CPG" && find -H ccg clients importers -type f -not -path '*/__pycache__/*' -not -name '*.pyc' -print0 | sort -z | tar --null --no-recursion -T - -cf - ) | tar -xf - -C "$d"
  (cd "$d" && find . -type f -print0 | LC_ALL=C sort -z | tar --null --no-recursion --mtime=@0 --owner=0 --group=0 --numeric-owner --mode='u=rwX,go=rX' -T - -cf -)
}
case "${1:-}" in
  --print-tag) printf '%s:%s\n' "$REPO" "$(ctx | sha256sum | cut -c1-12)"; exit 0 ;;
  "") ;;
  *) echo "usage: build.sh [--print-tag]" >&2; exit 64 ;;
esac
TAG="$REPO:$(ctx | sha256sum | cut -c1-12)"
if docker image inspect "$TAG" >/dev/null 2>&1; then echo "build.sh: $TAG exists" >&2; echo "$TAG"; exit 0; fi
ctx | docker build -t "$TAG" - >&2
echo "$TAG"
