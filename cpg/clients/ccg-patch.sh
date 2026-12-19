#!/usr/bin/env bash
# ccg-patch.sh: the patch of the operator's WORKING STATE against HEAD, for `ccg preview create --patch`.
#
# Usage:  ccg-patch.sh [--repo DIR] --out FILE
#   stdout: the base commit id (one line) -- pass it as `ccg preview create --repo R --base BASE --patch FILE`.
#   FILE:   `git diff --cached --binary BASE` of a TEMPORARY index holding BASE plus every tracked change and every
#           untracked, non-ignored file of the working tree. A stale FILE is removed first and FILE is written
#           atomically, so on any failure exit it does not exist.
#   exit:   0 patch written; 2 usage; 3 not a usable repository (not a repo, no commits, detached HEAD: a patch
#           against a detached HEAD has no branch to describe it); 4 nothing changed; 5 refused (not UTF-8 text by the
#           CLI's own strict decoder, or over the 16 MiB limit of `ccg.change.MAX_DIFF_BYTES`); 6 environment failure
#           (no python3, unwritable TMPDIR or FILE, a git step failed, e.g. an unreadable file).
#
# What it leaves alone: the real index, worktree, refs, HEAD and object database (new blobs go to a temporary object
# directory that is deleted on exit; the real one is only read, as an alternate). No reset, checkout, stash, clean.
# What it DOES run: `git add -A` honours the repository's own configuration, so a clean filter, core.fsmonitor and a
# post-index-change hook run against the temporary index. That is right for the operator's OWN work (the patch then
# matches what a commit would hold) and wrong for a repository whose .git/config or .gitattributes you did not write:
# never call this script on one. Diff output shape is pinned (no color, no textconv/external diff, short submodules,
# full index ids, no renames, no order file, fixed prefixes), so user diff/color config cannot change the bytes.
# Requires: bash, git >= 2.31 (`rev-parse --path-format=absolute`; `diff --no-relative` needs >= 2.28), python3 (strict UTF-8
# check), mktemp, cp, mv. A repository path containing ':' is refused (exit 6): the alternate object path splits on it.
# On SIGTERM/SIGINT the temp directory and the in-flight git child are removed; on SIGKILL the directory stays.
set -euo pipefail

MAX_DIFF_BYTES=$((16 * 1024 * 1024))
repo=. out=
tmp= child=

die() { local code=$1; shift; echo "ccg-patch: $*" >&2; exit "$code"; }

cleanup() {
  if [ -n "$child" ]; then kill "$child" 2>/dev/null || true; wait "$child" 2>/dev/null || true; fi
  [ -z "$tmp" ] || rm -rf -- "$tmp"
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

while [ $# -gt 0 ]; do
  case $1 in
    --repo) [ $# -ge 2 ] || die 2 "--repo needs a directory"; repo=$2; shift 2 ;;
    --out)  [ $# -ge 2 ] || die 2 "--out needs a file"; out=$2; shift 2 ;;
    *) die 2 "usage: ccg-patch.sh [--repo DIR] --out FILE" ;;
  esac
done
[ -n "$out" ] || die 2 "usage: ccg-patch.sh [--repo DIR] --out FILE"
rm -f -- "$out" 2>/dev/null || true       # a failure exit must not leave a stale patch behind

# The caller's git environment must not redirect what we read.
unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE GIT_OBJECT_DIRECTORY GIT_ALTERNATE_OBJECT_DIRECTORIES

GITBIN=$(command -v git) || die 6 "git is not installed"
command -v python3 >/dev/null 2>&1 || die 6 "python3 is required (it applies the CLI's strict UTF-8 check)"
top=$("$GITBIN" -C "$repo" rev-parse --show-toplevel 2>/dev/null) || die 3 "not a git repository: $repo"

# Runs git in $top as a background child so a signal can kill it; the status is the child's.
g() {
  local rc=0
  "$GITBIN" -C "$top" "$@" & child=$!
  wait "$child" || rc=$?
  child=
  return "$rc"
}

BASE=$("$GITBIN" -C "$top" rev-parse --verify --quiet 'HEAD^{commit}' 2>/dev/null) || die 3 "the repository has no commits"   # taken once
"$GITBIN" -C "$top" symbolic-ref -q HEAD >/dev/null 2>&1 || die 3 "HEAD is detached; check out a branch first"
real_objects=$("$GITBIN" -C "$top" rev-parse --path-format=absolute --git-path objects) || die 6 "cannot locate the object directory"

case $real_objects in *:*) die 6 "the repository path contains ':', which git cannot take as an alternate object directory" ;; esac

tmp=$(mktemp -d "${TMPDIR:-/tmp}/ccg-patch.XXXXXX") || die 6 "cannot create a temporary directory"
mkdir "$tmp/objects" || die 6 "cannot create a temporary object directory"
export GIT_INDEX_FILE="$tmp/index" GIT_OBJECT_DIRECTORY="$tmp/objects" GIT_ALTERNATE_OBJECT_DIRECTORIES="$real_objects"

g read-tree "$BASE" || die 6 "git read-tree failed"
g add -A || die 6 "git add failed (an unreadable file?)"
rc=0
g diff --cached --quiet -O/dev/null "$BASE" || rc=$?
case $rc in
  0) die 4 "nothing to preview: the working tree equals $BASE" ;;
  1) ;;
  *) die 6 "git diff failed" ;;
esac
g -c core.quotePath=true -c diff.suppressBlankEmpty=false diff --cached --binary --full-index --no-color --no-ext-diff --no-textconv \
  --submodule=short --ignore-submodules=none --no-renames --no-relative -O/dev/null --unified=3 --src-prefix=a/ --dst-prefix=b/ "$BASE" \
  > "$tmp/patch" || die 6 "git diff failed"

size=$(wc -c < "$tmp/patch")
[ "$size" -le "$MAX_DIFF_BYTES" ] || die 5 "the patch is $size bytes; the limit is $MAX_DIFF_BYTES (16 MiB)"
python3 -I -c 'import sys; open(sys.argv[1], encoding="utf-8").read()' "$tmp/patch" 2>/dev/null \
  || die 5 "the patch is not UTF-8 text (a changed file is not UTF-8); the CLI refuses it"

if ! { cp -- "$tmp/patch" "$out.tmp.$$" && mv -- "$out.tmp.$$" "$out"; } 2>/dev/null; then
  rm -f -- "$out.tmp.$$"
  die 6 "cannot write $out"
fi
printf '%s\n' "$BASE"
