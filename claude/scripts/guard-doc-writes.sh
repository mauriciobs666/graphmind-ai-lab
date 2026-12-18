#!/usr/bin/env bash
# guard-doc-writes.sh — shared PreToolUse core for the document-scoped write guards (allow list).
#
# Callers: the thin wrappers of architect, analyst, data-scientist, security-expert (review
# guard), qa-engineer and cobb in <agent>/hooks/, wired by each agent's frontmatter `hooks:`
# (matcher `Write|Edit`). teco and tico use guard-repo-writes.sh, not this core.
#
#   guard-doc-writes.sh '<glob>|<glob>...' '<escalation message template>' [<on_mismatch>]
#
#   $1  pipe-separated allowed-path globs, matched against the resolved path (see Matching);
#       '/tmp/*' is always allowed and needn't be listed. Wrappers list each glob twice, bare and
#       with a leading '*/', so an absolute path in any repository matches.
#   $2  message shown to the human on "ask"; the literal token __PATH__ is replaced with the
#       (JSON-escaped) path as given. Keep templates free of double quotes and backslashes: the
#       message is spliced into JSON verbatim.
#   $3  optional, "ask" (default) or "pass". On a non-matching write, "ask" escalates to the
#       human and "pass" emits nothing, so the normal permission flow decides (qa-engineer).
#
# Decision: a path matching an allowed glob gets permissionDecision "allow" (an explicit approval,
# independent of the session's permission mode); a non-matching one gets "ask" or, with "pass",
# no output. Never "deny". Exit 0 for any invocation with hook input.
#
# Matching: the path is resolved with `realpath -m` first (guard-repo-writes.sh does the same), so
# `..` and symlinks cannot escape an allowed directory; a relative path resolves against the hook
# input's `cwd`, else the process cwd. If `realpath` is missing the raw path text is matched and
# `..` escapes are NOT caught: that hole stays open in that case. The message and the allow
# reason show the path as given. Linux/WSL assumption: where /tmp is itself a symlink (macOS), a
# resolved /tmp path would not match `/tmp/*`.
#
# Input: stdin JSON with .tool_input.file_path and .cwd, extracted with jq, else python3.
# Fail-open: if no path can be extracted (unparseable input, neither tool installed) the call
# proceeds with no output; the agent's prompt-level guardrail backstops.
#
# Not covered: Bash. Mutating the tree via Bash is a deliberate guardrail violation
# (prompt-guarded); drifting into code edits through the editing tools is the accidental failure
# this guard closes.
# Tests: claude/scripts/test-guard-path-writes.sh.

set -uo pipefail
set -f # no filename expansion — the allowed globs must reach `case` literally

allowed_globs="${1:?usage: guard-doc-writes.sh '<globs>' '<message template>' [ask|pass]}"
msg_template="${2:?usage: guard-doc-writes.sh '<globs>' '<message template>' [ask|pass]}"
on_mismatch="${3:-ask}"

input="$(cat)"

path=""
cwd=""
if command -v jq >/dev/null 2>&1; then
  path="$(printf '%s' "$input" | jq -r '.tool_input.file_path // empty' 2>/dev/null || true)"
  cwd="$(printf '%s' "$input" | jq -r '.cwd // empty' 2>/dev/null || true)"
elif command -v python3 >/dev/null 2>&1; then
  path="$(printf '%s' "$input" | python3 -c 'import sys,json;
try: print(json.load(sys.stdin).get("tool_input",{}).get("file_path",""))
except Exception: pass' 2>/dev/null || true)"
  cwd="$(printf '%s' "$input" | python3 -c 'import sys,json;
try: print(json.load(sys.stdin).get("cwd",""))
except Exception: pass' 2>/dev/null || true)"
fi

# Fail-open: no extractable path, let it through (prompt guardrail backstops).
[ -z "$path" ] && exit 0

# Normalise before matching: the globs are matched against the RESOLVED path, so `..` and
# symlinks can neither escape nor fake an allowed/listed directory (same `realpath -m` as
# guard-repo-writes.sh). A relative path resolves against the hook input's `cwd` (else the
# process cwd); the doubled `*/` globs then match it. `realpath` missing -> the raw text is
# matched (the old behaviour). The message and reason still show the path as given.
match_path="$path"
if command -v realpath >/dev/null 2>&1; then
  case "$match_path" in
    /*) match_path="$(realpath -m -- "$path" 2>/dev/null || printf '%s' "$path")" ;;
    *)  if [ -n "$cwd" ]; then
          match_path="$(realpath -m -- "$cwd/$path" 2>/dev/null || printf '%s' "$path")"
        else
          match_path="$(realpath -m -- "$path" 2>/dev/null || printf '%s' "$path")"
        fi ;;
  esac
fi

# JSON-string escape for the path shown in the message/reason: `\`, `"` and every C0 control
# byte (newline, tab, ... as \u00XX) so the emitted decision is always valid JSON. C locale
# (byte-wise). Linear in the path length: a hostile long path must not stall the hook (a timeout
# would be a bypass), so no per-character loop: one fast-path test, then whole-string substitutions.
json_escape() {
  local LC_ALL=C s="$1" bs='\' q='"' code c e
  if [[ $s == *[$bs$q[:cntrl:]]* ]]; then
    s="${s//"$bs"/"$bs$bs"}"
    s="${s//"$q"/"$bs$q"}"
    for ((code = 1; code < 32; code++)); do
      printf -v c '\\x%02x' "$code"
      printf -v c "$c"
      [[ $s == *"$c"* ]] || continue
      printf -v e '\\u%04x' "$code"
      s="${s//"$c"/"$e"}"
    done
  fi
  esc_path="$s"
}
json_escape_path() {
  json_escape "$path"
  shopt -u patsub_replacement 2>/dev/null || true # keep '&' in paths literal
}

IFS='|'
for glob in $allowed_globs '/tmp/*'; do
  case "$match_path" in
    $glob)
      json_escape_path
      printf '{"hookSpecificOutput":{"hookEventName":"PreToolUse","permissionDecision":"allow","permissionDecisionReason":"in-remit write (matches an allowed path) — auto-approved by guard, path: %s"}}\n' "$esc_path"
      exit 0
      ;;
  esac
done
unset IFS

if [ "$on_mismatch" = "pass" ]; then
  exit 0
fi

json_escape_path
msg="${msg_template//__PATH__/$esc_path}"

printf '{"hookSpecificOutput":{"hookEventName":"PreToolUse","permissionDecision":"ask","permissionDecisionReason":"%s"}}\n' "$msg"
exit 0
