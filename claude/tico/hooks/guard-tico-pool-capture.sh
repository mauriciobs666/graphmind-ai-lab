#!/bin/bash -p
# PreToolUse guard for the `tico` agent (frontmatter `hooks:`, matcher
# `mcp__falkor-chat-agent-team__.*|mcp__cypher__query`; fires for tico's delegates' calls too):
# captures into the shared pool and graph writes from another project. Thin wrapper: the logic
# and full contract live in claude/scripts/guard-pool-capture.sh (resolved through this file's
# real path, so it also works via the ~/.claude/agents/ symlink). `bash -p` and absolute paths:
# nothing from BASH_ENV, an exported function or PATH may run here.
exec "$(/usr/bin/dirname "$(/usr/bin/readlink -f "$0")")/../../scripts/guard-pool-capture.sh" tico
