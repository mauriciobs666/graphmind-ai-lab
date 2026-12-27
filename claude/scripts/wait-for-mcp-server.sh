#!/bin/bash -p
# wait-for-mcp-server.sh: `headersHelper` of the falkor-chat-agent-team server in the frontmatter of
# teco and tico. It adds no header: it waits for the server's /health, so that a server that is still
# starting is not given up on (docs/plans/dev-environment-switch.md §3.4).
#
# Claude Code runs it before each of its two attempts to connect, and waits 10 s for it without ending
# it. So it ends by itself: no request starts later than 8 s after its own start, and none takes longer
# than 1 s. It prints {} and exits 0 on every path; the connection is then tried in any case.
#
# Address: $CLAUDE_CODE_MCP_SERVER_URL, set by Claude Code, with /mcp replaced by /health. The clock is
# /proc/uptime, which a change of the system's time does not move.
#
# Nothing of the project gets in: PATH is fixed, and `bash -p` reads no BASH_ENV.
#
# Test: claude/scripts/test-wait-for-mcp-server.py

PATH=/usr/local/bin:/usr/bin:/bin

now() { read -r REPLY _ </proc/uptime; REPLY="${REPLY/./}"; }  # hundredths of a second

url="${CLAUDE_CODE_MCP_SERVER_URL:-}"
if [ -n "$url" ] && command -v curl >/dev/null 2>&1; then
  now; last=$((10#$REPLY + 800))
  # -q, --noproxy: neither the caller's .curlrc nor its proxy has a say in a local address.
  until curl -q -f -s -g --noproxy '*' --max-time 1 -o /dev/null --url "${url%/mcp}/health" 2>/dev/null; do
    sleep 0.3
    now; [ "$((10#$REPLY))" -le "$last" ] || break
  done
fi
echo '{}'
exit 0
