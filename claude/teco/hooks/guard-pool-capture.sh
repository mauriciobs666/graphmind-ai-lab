#!/bin/bash -p
# PreToolUse guard for the `teco` agent (frontmatter `hooks:`, matchers
# `mcp__falkor-chat-agent-team__.*|mcp__cypher__query` and `Agent|Task|Skill`): captures into the
# shared pool and graph writes from another project, and, when `teco` runs as a subagent there,
# delegation and skills. Under `claude --agent teco` it fires for delegates' calls too.
# Thin wrapper: the logic and full contract live in claude/scripts/guard-pool-capture.sh (resolved
# through this file's real path, so it also works via the ~/.claude/agents/ symlink). `bash -p` and
# absolute paths: nothing from BASH_ENV, an exported function or PATH may run here.
exec "$(/usr/bin/dirname "$(/usr/bin/readlink -f "$0")")/../../scripts/guard-pool-capture.sh" teco
