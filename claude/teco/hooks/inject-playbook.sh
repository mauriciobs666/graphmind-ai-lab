#!/usr/bin/env bash
# PreToolUse (matcher `Bash|SendMessage|Agent|Edit|Write`) and SessionStart
# (matcher `compact|clear`) hook for the `teco` agent: delivers teco's playbooks
# at the tool event that needs them. Thin wrapper: the logic and full contract
# live in claude/scripts/inject-playbook.sh (resolved through this file's real
# path, so it also works via the ~/.claude/agents/ symlink); what triggers what
# is claude/teco/playbooks/selectors.tsv.
# The core runs as a child, never `exec`: a bash parse error in it exits 2, which
# PreToolUse reads as "block the call", and the core is live through that symlink,
# so a half-edited one would stop every matched call, its own repair included.
here="$(dirname "$(readlink -f "$0")")"
"$here/../../scripts/inject-playbook.sh" teco "$here/../playbooks"
exit 0
