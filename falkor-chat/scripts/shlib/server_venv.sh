# shellcheck shell=bash
# scripts/shlib/server_venv.sh — sourced, never executed. The one definition of how the two
# everyday start scripts (start_server.sh, start_agent_team.sh) prepare server/.venv, which
# they share.
#
# Call it plainly, never inside `if` or `||`: a failed install returns non-zero and relies on
# the caller's `set -e` to stop the script.
#
# ensure_server_venv <server dir> — creates <server dir>/.venv when missing (or again, when its
# creation was cut short) and installs the server into it (editable, with the dev extra) only
# when the stamp .venv/.install-stamp (manifest hash + server path + interpreter) is missing or
# stale, or when AGENT_TEAM_FORCE_INSTALL=1. Deleting the stamp forces an install too.
#
# WHY the stamp: `pip install -e` costs ~2s even as a no-op and ~16s on a cold venv, and the
# MCP client only retries a refused connect for ~7s (claude/teco/hooks/ensure-environment.sh).
#
# WHY the lock: two starts at once must not install into one venv together. It is a flock on
# the server directory itself, so it leaves no file and the kernel drops it if the holder is
# killed; pip inherits it, so an install that outlives a killed script still holds it. It is
# released before this function returns: the server started afterwards never holds it. The
# stamp is read under the lock, so the later of two starts skips pip.
#
# WHY the mark .venv/.creating: a start killed while it creates the venv leaves half of one, and
# creating on top does not repair a pip script that is there but does not work. The mark is
# there from before the creation until its end, so a marked venv is emptied and made again. A
# venv this function did not start is never marked or emptied: without pip, it only gets what
# is missing.

ensure_server_venv() {  # <server dir>
  ( _install_server_venv "$1" ) 9<"$1"
}

_install_server_venv() {  # <server dir>; fd 9 is open on that directory
  local server_dir="$1" venv="$1/.venv" stamp="$1/.venv/.install-stamp" want
  local mark="$1/.venv/.creating"
  if ! flock -n 9; then
    echo "      Another start is installing into $venv — waiting for it"
    flock 9 || return 1
  fi

  if [ -e "$mark" ]; then
    find "$venv/" -mindepth 1 ! -path "$venv/.creating" -delete || return 1
  fi
  if [ -e "$mark" ] || [ ! -e "$venv/bin/pip" ]; then
    mkdir -p "$venv" || return 1
    if [ -z "$(ls -A "$venv")" ]; then : >"$mark" || return 1; fi
    python3 -m venv "$venv" || return 1
    rm -f "$mark"
  fi

  # No venv python or no hashing tool leaves `want` empty: it never matches, so pip runs and
  # no stamp is written. A missing manifest is not caught here (its failure is masked by the
  # brace group's last command): harmless, pip then fails on it before a stamp is written.
  want="$( set -o pipefail
    { cat "$server_dir/pyproject.toml"; echo "$server_dir"; "$venv/bin/python" -V 2>&1; } 2>/dev/null \
      | sha256sum 2>/dev/null | cut -d' ' -f1 )" || want=""
  if [ "${AGENT_TEAM_FORCE_INSTALL:-}" != 1 ] && [ -n "$want" ] && [ -f "$stamp" ] \
     && [ "$(cat "$stamp")" = "$want" ]; then
    echo "      Editable install current — skipping pip"
    return 0
  fi

  rm -f "$stamp"  # a forced install that fails must not leave a stamp that says "current"
  "$venv/bin/pip" install -q -e "$server_dir[dev]" || return 1
  if [ -n "$want" ]; then echo "$want" >"$stamp" || true; fi
}
