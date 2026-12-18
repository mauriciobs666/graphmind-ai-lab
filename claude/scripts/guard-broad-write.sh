#!/usr/bin/env bash
# guard-broad-write.sh — shared PreToolUse core for the broad-implementer write guard (deny list),
# the inverse of guard-doc-writes.sh's allow list.
#
# Callers: the thin wrappers of coder and tdd-engineer (identical lists, kept in lockstep), wired
# by their frontmatter `hooks:` (matcher `Write|Edit`). Their remit is "the whole codebase, this
# task", so the core allows everything except paths that belong to another specialist's documented
# deliverable convention.
#
#   guard-broad-write.sh '<glob>|<glob>...' '<escalation message template>'
#
#   $1  pipe-separated globs OUT of the agent's remit, matched against the resolved path (see
#       Matching); a match escalates. No /tmp handling: there is no scratchpad to protect.
#       Wrappers list each glob twice, bare and with a leading '*/'.
#   $2  message shown to the human on "ask"; __PATH__ is replaced with the (JSON-escaped) path
#       as given. Keep templates free of double quotes and backslashes.
#
# Decision: a listed path gets permissionDecision "ask"; every other path gets "allow" (an explicit
# approval, independent of the session's permission mode). Never "deny". Exit 0 for any
# invocation with hook input.
#
# Matching: the path is resolved with `realpath -m` first (guard-repo-writes.sh does the same), so
# `..` and symlinks can neither evade nor fake a listed directory; a relative path resolves
# against the hook input's `cwd`, else the process cwd. If `realpath` is missing the raw path text
# is matched and `..` is NOT handled: that hole stays open in that case. The message shows the
# path as given. Linux/WSL assumption: symlinked system directories (macOS /tmp) are not special-cased.
#
# Input: stdin JSON with .tool_input.file_path and .cwd, extracted with jq, else python3.
# Fail-open: no extractable path means "allow" with no output.
# Tests: claude/scripts/test-guard-path-writes.sh.
#
# Tracing (debug only, opt-in): if $GUARD_BROAD_WRITE_TRACE names a file, every
# invocation appends one line per checkpoint (timestamp, wrapper args, raw
# stdin, extracted path, matched glob if any, and the final decision emitted)
# to that file. Unset/empty (the default) → zero tracing overhead, nothing
# written. Never write elsewhere and never fail the guard's own decision if
# the trace write fails (e.g. the directory doesn't exist) — tracing is
# strictly observational. NOTE (from the 2026-08-24 root-cause finding in
# cobb/kaizen/history.md, promoted to skills/agent-standards/claude-code.md):
# a subagent-delegated write can still hit a human confirmation prompt AFTER
# this guard emits "allow" — the auto-mode classifier reviews
# Task/Agent-delegated tool calls independently of PreToolUse hook output.
# A trace showing "decision: allow" is proof the guard did its job; it is
# not proof the human won't still be asked.

trace_file="${GUARD_BROAD_WRITE_TRACE:-}"

_trace() {
  [ -n "$trace_file" ] || return 0
  printf '[%s] %s\n' "$(date -Iseconds 2>/dev/null || date)" "$*" >>"$trace_file" 2>/dev/null || true
}

set -uo pipefail
set -f

denied_globs="${1:?usage: guard-broad-write.sh '<globs>' '<message template>'}"
msg_template="${2:?usage: guard-broad-write.sh '<globs>' '<message template>'}"

_trace "invoked; denied_globs=${denied_globs}"

input="$(cat)"
_trace "stdin: ${input}"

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
_trace "extracted path: ${path:-<empty>}"

# Fail-open: no extractable path, let it through (prompt guardrail backstops).
if [ -z "$path" ]; then
  _trace "decision: allow (fail-open — no path extracted)"
  exit 0
fi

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

IFS='|'
for glob in $denied_globs; do
  case "$match_path" in
    $glob)
      json_escape "$path"
      shopt -u patsub_replacement 2>/dev/null || true
      msg="${msg_template//__PATH__/$esc_path}"
      _trace "matched glob: ${glob}; decision: ask; message: ${msg}"
      printf '{"hookSpecificOutput":{"hookEventName":"PreToolUse","permissionDecision":"ask","permissionDecisionReason":"%s"}}\n' "$msg"
      exit 0
      ;;
  esac
done
unset IFS

_trace "decision: allow (in-remit implementer write — no glob matched)"
printf '{"hookSpecificOutput":{"hookEventName":"PreToolUse","permissionDecision":"allow","permissionDecisionReason":"in-remit implementer write — auto-approved by guard"}}\n'
exit 0
