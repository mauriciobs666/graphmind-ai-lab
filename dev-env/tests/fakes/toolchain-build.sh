#!/usr/bin/env bash
# Stand-in for cpg/infra/toolchain/build.sh: it only names the image, and never builds one.
tree="$(cd "$(dirname "$0")/../../.." && pwd)"
echo "build.sh $*" >>"$tree/launches.log"
if [ -f "$tree/behaviour/build.sh" ]; then . "$tree/behaviour/build.sh"; fi
[ "$*" = --print-tag ] || { echo "build.sh: unexpected $*" >&2; exit 2; }
echo "devenv-test-toolchain:1"
