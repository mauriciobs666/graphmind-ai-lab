# shellcheck shell=bash
# scripts/shlib/model_overlay.sh — sourced, never executed. The one definition of how
# falkor-chat's bring-up scripts pick FALKORCHAT_MODEL_CONFIG (the model overlay) when the
# caller left it unset (GAL-F0077).
#
# Call both functions plainly, never inside $(...), `if` or `||`: a refusal returns 1 and
# relies on the caller's `set -e` to stop the script.
#
# resolve_model_overlay — sets MODEL_OVERLAY_SOURCE (not exported) and prints one INFO line
# on stderr naming the file in play:
#   env     FALKORCHAT_MODEL_CONFIG is non-empty: used as-is, exported, never checked;
#   local   something exists at $HOME/.config/graphmind-ai-lab/models.json: exported. A
#           path that exists but is not a readable, non-empty regular file is refused here;
#   shared  nothing there (or no HOME): the variable is UNSET, so falkorchat/config.py
#           keeps owning the shipped default.
# A broken per-machine file never falls back to the shipped one. XDG_CONFIG_HOME is ignored
# on purpose, so every shell and the environment hook find the same file.
#
# check_model_overlay <python> — runs scripts/check_model_overlay.py on a `local` overlay
# and does nothing for the other sources. Call it once the venv exists and before anything
# that pins, seeds or loads.

# Taken when sourced: a relative BASH_SOURCE would not survive a later `cd`.
_MODEL_OVERLAY_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

_refuse_model_overlay() {  # <path> <message>
  echo "ERROR: per-machine model overlay $1: $2. Fix it, remove it, or set FALKORCHAT_MODEL_CONFIG." >&2
  return 1
}

resolve_model_overlay() {
  local dir path
  unset MODEL_OVERLAY_SOURCE  # also drops an inherited export
  if [ -n "${FALKORCHAT_MODEL_CONFIG:-}" ]; then
    # explicit choice — HOME is not even read (set -u safe)
    MODEL_OVERLAY_SOURCE=env
    export FALKORCHAT_MODEL_CONFIG
    echo "INFO: model overlay: $FALKORCHAT_MODEL_CONFIG (set by FALKORCHAT_MODEL_CONFIG)" >&2
    return 0
  fi

  if [ -n "${HOME:-}" ]; then
    path="$HOME/.config/graphmind-ai-lab/models.json"
    # The directories first: in one that cannot be searched, the file looks absent.
    # -L as well as -e: -e alone is false for a dangling symlink.
    for dir in "$HOME/.config" "$HOME/.config/graphmind-ai-lab"; do
      if [ -e "$dir" ] || [ -L "$dir" ]; then
        if [ ! -d "$dir" ] || [ ! -x "$dir" ]; then
          _refuse_model_overlay "$path" "$dir is not a searchable directory"
          return 1
        fi
      fi
    done
    if [ -e "$path" ] || [ -L "$path" ]; then
      if [ ! -f "$path" ]; then
        _refuse_model_overlay "$path" "is not a regular file"
        return 1
      elif [ ! -r "$path" ]; then
        _refuse_model_overlay "$path" "is not readable"
        return 1
      elif [ ! -s "$path" ]; then
        _refuse_model_overlay "$path" "is empty"
        return 1
      fi
      MODEL_OVERLAY_SOURCE=local
      export FALKORCHAT_MODEL_CONFIG="$path"
      echo "INFO: model overlay: $path (per-machine file)" >&2
      return 0
    fi
  fi

  # shellcheck disable=SC2034  # read by the scripts that source this file
  MODEL_OVERLAY_SOURCE=shared
  unset FALKORCHAT_MODEL_CONFIG
  echo "INFO: model overlay: $_MODEL_OVERLAY_ROOT/config/models.json (shared default)" >&2
}

check_model_overlay() {  # <python>
  [ "${MODEL_OVERLAY_SOURCE:-}" = local ] || return 0
  "$1" "$_MODEL_OVERLAY_ROOT/scripts/check_model_overlay.py" || return 1
}
