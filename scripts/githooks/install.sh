#!/usr/bin/env bash
# Enable (or disable) the tracked pre-commit secret scan for THIS clone.
#   scripts/githooks/install.sh [--dry-run] [--uninstall] [--force]
# Sets `core.hooksPath` to scripts/githooks (repo-local config; nothing is written into .git/hooks).
set -euo pipefail

dry=0; uninstall=0; force=0
for a in "$@"; do
  case "$a" in
    --dry-run) dry=1 ;;
    --uninstall) uninstall=1 ;;
    --force) force=1 ;;
    -h|--help) sed -n '2,4p' "$0"; exit 0 ;;
    *) echo "unknown option: $a (see --help)" >&2; exit 2 ;;
  esac
done

top="$(git rev-parse --show-toplevel)"
want="scripts/githooks"
for h in pre-commit commit-msg; do
  [ -x "$top/$want/$h" ] || { echo "missing or non-executable $top/$want/$h" >&2; exit 1; }
done
cur="$(git -C "$top" config --local --get core.hooksPath || true)"

run() { if [ "$dry" = 1 ]; then echo "[dry-run] would run: $*"; else echo "+ $*"; "$@"; fi; }

if [ "$uninstall" = 1 ]; then
  if [ -z "$cur" ]; then echo "core.hooksPath is not set; nothing to do"; exit 0; fi
  [ "$cur" = "$want" ] || [ "$force" = 1 ] || { echo "core.hooksPath is '$cur', not ours; use --force to unset" >&2; exit 1; }
  run git -C "$top" config --local --unset core.hooksPath
  exit 0
fi

if [ "$cur" = "$want" ]; then echo "already enabled (core.hooksPath=$want); nothing to do"; exit 0; fi
if [ -n "$cur" ] && [ "$force" != 1 ]; then
  echo "core.hooksPath is already '$cur'; setting ours would stop those hooks running. Re-run with --force to replace." >&2
  exit 1
fi
[ -d "$top/.git/hooks" ] && ls "$top"/.git/hooks | grep -qv '\.sample$' \
  && echo "note: non-sample hooks exist in .git/hooks; they stop running once core.hooksPath is set"
run git -C "$top" config --local core.hooksPath "$want"
[ "$dry" = 1 ] || echo "enabled: every commit in this clone now runs scripts/githooks/pre-commit and commit-msg (undo: scripts/githooks/install.sh --uninstall)"
