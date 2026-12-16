"""drive_mcp.py -- drives the real `ccg` MCP server over stdio from inside the answer container (CO-10).

    python /ac8/drive_mcp.py <question>

Spawns `python -m clients.mcp.server` as a child (the product's own entry point, with this container's environment: store, credentials directory,
broker socket and proxy variables), initializes an MCP session and calls `resolve`, `ask` (structured), `ask` (plain-language question) and `raw_query`.
Prints one line per call: `CALL <tool> isError=<bool> <first 160 characters of the text>`; exit 0 iff every call returned a result without `isError`;
exit 3 iff the only `isError` results say `model-unavailable` (no chat model loaded: the run is incomplete, not a pass); exit 1 on any other `isError`.
Nothing here opens a socket of its own.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def run(question: str) -> int:
    params = StdioServerParameters(command=sys.executable, args=["-m", "clients.mcp.server"], env=dict(os.environ))
    calls = [
        ("resolve", {"anchor": {"kind": "contract", "key": "GET /x", "contractKind": "http"}}),
        ("ask", {"request": {"useCase": "impact", "anchor": {"kind": "contract", "key": "GET /x", "contractKind": "http"}}}),
        ("ask", {"question": question}),
        ("raw_query", {"cypher": "MATCH (n:Unit) RETURN count(n)"}),
    ]
    errors: list[str] = []
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            names = sorted(t.name for t in (await session.list_tools()).tools)
            print("TOOLS " + ",".join(names))
            for tool, args in calls:
                res = await asyncio.wait_for(session.call_tool(tool, args), timeout=240)
                text = "".join(c.text for c in res.content if getattr(c, "type", "") == "text")
                print(f"CALL {tool} isError={bool(res.isError)} {json.dumps(text[:160])}")
                if res.isError:
                    errors.append(text)
    if not errors:
        return 0
    return 3 if all("model-unavailable" in e for e in errors) else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(run(sys.argv[1] if len(sys.argv) > 1 else "what breaks if the health endpoint changes")))
