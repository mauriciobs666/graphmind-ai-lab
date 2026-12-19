# The real answer-path component image of the AC-8 run (CO-10): the `ccg` clients (the MCP server of P1-25, the CLI, and the plain-language
# front of P1-26 they both embed) over their pinned runtime dependencies. Built by build.sh at a content-hash tag; the harness runs it with
# --cap-drop ALL, --read-only, no-new-privileges and the broker's uid. Nothing here touches the network at run time.
# The code sits under /srv/repo/cpg because ccg.atrest refuses a credentials directory "inside the repository" and takes the repository to be three levels above
# its own file: under /app that would be `/`, and every path would be inside it.
FROM python:3.12-slim
# git: a change anchor is held against the planted repository's commit (`ccg.change.patch_matches`), so the front reads it with the same git the host CLI does.
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir --disable-pip-version-check falkordb==1.6.2 redis==8.1.0 mcp==1.28.1 jsonschema==4.26.0 pyyaml==6.0.3
WORKDIR /srv/repo/cpg
COPY ccg /srv/repo/cpg/ccg
COPY clients /srv/repo/cpg/clients
COPY importers /srv/repo/cpg/importers
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/srv/repo/cpg
