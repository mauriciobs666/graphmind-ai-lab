// Problem guidance (FR-15): what a problem means, how to fix it, why it matters.
// A plain script (no module syntax) loaded before app.js; it exposes one global, `Guidance`.
// It holds literal text only: no request, no markup built from data, no control. A command is
// shown as selectable text and is never run by the page. The only value that ever reaches a
// command is a file path the server states was carried unaltered (`paths`), and only through
// syncCommand() below. See dashboard/README.md, "Problem guidance", before adding an entry.
const Guidance = (() => {
  'use strict';

  const FALLBACK = 'No specific guidance for this kind of problem yet. See dashboard/README.md.';
  const MAX_PATHS = 20;
  const PATH_MAX = 200;

  const w = (words) => ({ words });
  const c = (cmd) => ({ cmd });
  const ROOT = 'Run, from the repo root:';

  // key -> { means, fix: [{words} | {cmd} | {syncPaths, lead, else}], why }
  // Keys: finding:<source>|<reason or kind>, finding:*|<reason>, notice:<source>|<reason>,
  // notice:*|<reason>, banner:stale, banner:fetch-failed. Lookup is by Map, never by object key.
  const TABLE = new Map([
    ['finding:ccg-falkordb|refused', {
      means: "The database that holds the code graph (ccg-falkordb) is not running or cannot be reached.",
      fix: [
        w(ROOT),
        c('cpg/infra/ccg-falkordb.sh up'),
        w("It starts empty because it keeps nothing between restarts, so the code graph then has to be rebuilt: create the store users, then run refresh (cpg/README.md, \"Running a build and an answer\")."),
      ],
      why: "Until it is back and rebuilt, agents get no code-impact answers.",
    }],
    ['finding:ccg-falkordb|timeout', {
      means: "The code-graph database did not answer within 3 seconds; most often it is busy with a build or a heavy query.",
      fix: [
        w("Wait a minute, then run, from the repo root:"),
        c('cpg/infra/ccg-falkordb.sh status'),
        w("Do not restart it while a build may be running."),
      ],
      why: "Code-impact answers will be slow or fail meanwhile.",
    }],
    ['finding:ccg-falkordb|loading', {
      means: "The code-graph database is starting and still loading.",
      fix: [
        w("Wait a minute; it clears by itself. If it does not, run, from the repo root:"),
        c('cpg/infra/ccg-falkordb.sh status'),
      ],
      why: "Code-impact answers fail while it loads.",
    }],
    ['finding:ccg-falkordb|bad-reply', {
      means: "Something answered on the code-graph database's port, but not the way it should (another program, or a container that is not fully started).",
      fix: [
        w(ROOT),
        c('cpg/infra/ccg-falkordb.sh status'),
        w("If it reports drift, this sets lost limits again and keeps the graph:"),
        c('cpg/infra/ccg-falkordb.sh up'),
        w("Only if the drift stays and nobody is building: a clean restart (take it down, then up again) wipes the store and needs a rebuild."),
      ],
      why: "Agents cannot trust code-impact answers from it.",
    }],
    ['finding:falkordb-dev|refused', {
      means: "The shared FalkorDB (falkordb-dev: chat, the coordination graph, the other code graphs) is not running or cannot be reached.",
      fix: [
        w(ROOT),
        c('falkor-chat/scripts/start_falkordb.sh -d'),
        w("It keeps its data only up to its last save, so the most recent writes before a crash may be gone."),
      ],
      why: "Chat, this page's coordination view and agents' graph queries all stop; the chat server and the query tool show problems under it.",
    }],
    ['finding:falkordb-dev|timeout', {
      means: "The shared FalkorDB did not answer within 3 seconds.",
      fix: [
        w("Check it is listed:"),
        c('docker ps --filter name=falkordb-dev'),
        w("If it is listed but stays silent for several minutes, it may need a restart; a hung container can lose writes made since its last save, so check nobody is mid-write first."),
      ],
      why: "Everything that reads or writes graphs is slow or failing.",
    }],
    ['finding:falkordb-dev|loading', {
      means: "The shared FalkorDB is starting and still loading its data.",
      fix: [w("Wait a minute; it clears by itself.")],
      why: "Graph queries fail while it loads.",
    }],
    ['finding:falkordb-dev|bad-reply', {
      means: "Something answered on port 6379, but not as FalkorDB should (for example it asks for a password).",
      fix: [w("Check that the program on port 6379 is the one started by falkor-chat/scripts/start_falkordb.sh.")],
      why: "The graphs cannot be read or written reliably.",
    }],
    ['finding:falkor-chat|refused', {
      means: "The agents' chat server (falkor-chat, port 8200) is not running or cannot be reached.",
      fix: [
        w(ROOT),
        c('dev-env/dev-env start'),
        w("It starts what is down, FalkorDB included, and leaves the rest running. If the server is still not ready, the command says why."),
      ],
      why: "Agents cannot search or add to their shared knowledge.",
    }],
    ['finding:falkor-chat|timeout', {
      means: "The agents' chat server did not answer its health check within 4 seconds (busy, stuck, or the connection never completed).",
      fix: [
        w("Wait a minute: one slow search can hold it for half of that. If it stays, look in its log (~/.local/state/graphmind-ai-lab/agents-server.log). A server that is stuck has to be stopped first, because dev-env start restarts nothing that runs. This stops only this server, at once:"),
        c('systemctl --user stop graphmind-agents-server'),
        w("It cuts off what the server is still doing, without listing it: a document an agent is storing may stay unfinished and has to be sent again, and open agent sessions may have to reconnect. Then, from the repo root:"),
        c('dev-env/dev-env start'),
      ],
      why: "Agents' knowledge searches are slow or stuck.",
    }],
    ['finding:falkor-chat|http-5xx', {
      means: "The agents' chat server runs but reports that it is not working, most often because it cannot reach FalkorDB.",
      fix: [
        w("If falkordb-dev is also unhealthy, repair that first; the server recovers by itself. Starting what is down, from the repo root, restarts nothing that runs:"),
        c('dev-env/dev-env start'),
        w("If the error stays, read the server's log (~/.local/state/graphmind-ai-lab/agents-server.log)."),
      ],
      why: "Agents' knowledge searches may fail while it is in error.",
    }],
    ['finding:falkor-chat|bad-reply', {
      means: "Something answered at the chat address, but not with the expected \"healthy\" reply (another program, or a wrong address).",
      fix: [w("Check that the dashboard's DASHBOARD_FALKOR_CHAT_URL (default: this machine, port 8200) points at the chat server.")],
      why: "The dashboard cannot tell whether chat works.",
    }],
    ['finding:falkor-chat|invalid-config', {
      means: "The chat address the dashboard was given is not a usable web address.",
      fix: [w("Correct DASHBOARD_FALKOR_CHAT_URL in the dashboard's settings and restart the dashboard (dashboard/README.md).")],
      why: "Chat is not being checked at all.",
    }],
    ['finding:cypher-mcp|refused', {
      means: "The graph-query tool agents use (cypher MCP server) cannot reach FalkorDB, or found no graph there.",
      fix: [w("If falkordb-dev is also unhealthy, run falkor-chat/scripts/start_falkordb.sh -d. If it is healthy, check FALKORDB_HOST and FALKORDB_PORT in the cypher entry of .mcp.json.")],
      why: "Agents cannot query any graph.",
    }],
    ['finding:cypher-mcp|timeout', {
      means: "The graph-query tool did not finish its test query in time (Docker may be slow or stuck).",
      fix: [
        w("Check Docker answers:"),
        c('docker ps'),
        w("Wait a minute; if it stays, look in the dashboard's log."),
      ],
      why: "Agents' graph queries may hang.",
    }],
    ['finding:cypher-mcp|bad-reply', {
      means: "The graph-query tool started but its answer was not what was expected.",
      fix: [w("Look in the dashboard's log for the cause (~/.local/state/graphmind-ai-lab/dashboard.log if dev-env started it).")],
      why: "Agents' graph queries may return wrong or no results.",
    }],
    ['finding:cypher-mcp|image-not-built', {
      means: "The graph-query tool's container image is missing or out of date (any edit under cypher-mcp/ makes the old one unusable).",
      fix: [w(ROOT), c('cypher-mcp/build.sh')],
      why: "Agents' graph queries fail until it is built.",
    }],
    ['finding:cypher-mcp|docker-unreachable', {
      means: "The dashboard cannot reach Docker, which the graph-query tool runs in.",
      fix: [w("Start Docker; check with docker ps. If Docker runs but the dashboard cannot find it, add its folder to DASHBOARD_PATH (dashboard/README.md).")],
      why: "Agents' graph queries fail if Docker is really down.",
    }],
    ['finding:cypher-mcp|command-changed', {
      means: "The cypher entry in .mcp.json no longer has the form the dashboard knows.",
      fix: [w("Restore it to bash -c 'exec \"$CLAUDE_PROJECT_DIR/cypher-mcp/docker-run.sh\"'; if the change is intended, see dashboard/README.md.")],
      why: "The dashboard no longer tests the tool agents actually use.",
    }],
    ['finding:cypher-mcp|invalid-config', {
      means: "The FalkorDB host or port in the cypher entry of .mcp.json is not valid.",
      fix: [w("Correct the host or port in that entry.")],
      why: "The graph-query tool cannot be tested, and may not work.",
    }],
    ['finding:*|unexpected', {
      means: "A check failed in a way the dashboard does not recognise.",
      fix: [w("Look in the dashboard's log (~/.local/state/graphmind-ai-lab/dashboard.log if dev-env started it).")],
      why: "That service's state is unknown: treat it as down until checked.",
    }],
    ['notice:*|timeout', {
      means: "The dashboard could not finish checking this source in time, so it does not know its state.",
      fix: [w("Wait for the next check (about 15 seconds). If it persists, the checked service is hung: see Health.")],
      why: "Nothing shown for this source is current.",
    }],
    ['notice:*|no-fresh-result', {
      means: "The dashboard has no recent result for this source (it has just started, or its checker stopped).",
      fix: [w("Wait a minute after a start. If it stays, look in the dashboard's log (~/.local/state/graphmind-ai-lab/dashboard.log if dev-env started it).")],
      why: "An all-clear here would be false, so none is shown.",
    }],
    ['notice:*|unexpected', {
      means: "Reading this source failed in a way the dashboard does not recognise.",
      fix: [w("Look in the dashboard's log (~/.local/state/graphmind-ai-lab/dashboard.log if dev-env started it).")],
      why: "What this area shows may be missing something.",
    }],
    ['notice:coordination|graph-unreadable', {
      means: "The database copy of the coordination files cannot be read, or is empty.",
      fix: [w("Check that falkordb-dev is running (see Health). If it runs but the graph is empty, it must be rebuilt from the files with the coordination graph's rebuild command, run as a dry run first (see coordination-graph/README.md; not offered here as a copy-ready command).")],
      why: "Waiting and Execution cannot be shown, so nothing waiting on you would be seen.",
    }],
    ['notice:coordination|registry-unreadable', {
      means: "The work-item registry (.work-items/registry.jsonl, the list of items and their dependencies) cannot be read.",
      fix: [w("Check the file exists in the repo and is readable.")],
      why: "Blocked work cannot be told, so an empty list would wrongly read as \"nothing blocked\".",
    }],
    ['notice:initiatives|timeout', {
      means: "The efforts list was cut short because reading the files took too long, so some efforts show less than they should.",
      fix: [w("Wait for the next refresh. If it keeps happening, check how busy this computer is.")],
      why: "Stages and dates of some efforts may be missing for now.",
    }],
    ['notice:initiatives|graph-unreadable', {
      means: "The database copy of the coordination files cannot be read, so the efforts list is incomplete.",
      fix: [w("Check that falkordb-dev is running (see Health).")],
      why: "Efforts and their status cannot be shown.",
    }],
    ['notice:initiatives|registry-unreadable', {
      means: "The work-item registry (.work-items/registry.jsonl) cannot be read.",
      fix: [w("Check the file exists in the repo and is readable.")],
      why: "The list of efforts cannot be built.",
    }],
    ['notice:git|invalid-config', {
      means: "The dashboard's git setting is not valid, so last-changed dates cannot be read.",
      fix: [w("Correct the git setting described in dashboard/README.md.")],
      why: "Every effort's last-changed date reads not recorded.",
    }],
    ['finding:coordination|question', {
      means: "A unit of work is paused and waiting for your answer.",
      fix: [w("Read the question in the details and answer it where the work is being coordinated; the ledger shown records it.")],
      why: "That unit, and anything that needs it, stays stopped until you answer.",
    }],
    ['finding:coordination|unplanned-requirement', {
      means: "A requirement is approved but not yet designed: no plan exists for it.",
      fix: [w("This needs a design plan written; the expected plan file is in the details.")],
      why: "Approved work sits idle until it has a plan.",
    }],
    ['finding:coordination|needs-changes', {
      means: "A review asked for changes to a document that is still open.",
      fix: [w("Ask the document's owner to revise it and have it reviewed again. It clears when the document is archived or superseded, or the latest verdict changes.")],
      why: "Work may be built on a document with known problems.",
    }],
    ['finding:coordination|blocked-unit', {
      means: "A unit of work cannot start because work it needs is not finished.",
      fix: [w("Finish or unblock what it waits on (named under \"waiting on\").")],
      why: "The unit, and what follows it, stall.",
    }],
    ['finding:coordination|blocked-item', {
      means: "A backlog item cannot start because an item it depends on is not finished.",
      fix: [w("Finish or unblock the item it waits on (named under \"waiting on\").")],
      why: "The item, and what follows it, stall.",
    }],
    ['finding:coordination|graph-drift', {
      means: "The database copy of the coordination files is behind the files themselves (called drift), so the lists on this page may be wrong or incomplete.",
      fix: [{
        syncPaths: true,
        lead: "Run, from the repo root, one command per file named below (coordination-graph/setup.sh must have been run once):",
        else: "For files without a command (more than 20, or a name that cannot be pasted safely), coordination-graph/coordgraph.sh sync --changed --confirm coordination brings every changed, new or \"stale-parser\" file (stored by an older reader) up to date; a file that no longer exists needs its own sync command or drift to list it. A name shown as [redacted] is hidden by the dashboard, so it gets no command: the owner runs the sync from the repo and finds the real file name there.",
      }],
      why: "A question waiting on you, or a blocked item, could be missing from this page.",
    }],
    ['finding:shop-spend|spend-warning', {
      means: "The estimated cost of the shop's paid model calls, test runs included, has passed another step (every US$5 unless the shop is set otherwise). The shop keeps running: a warning never stops it.",
      fix: [w("If this much is expected, run, from the repo root, the whole command shown in the details as \"to dismiss\" (it names the record if this page reads one at its own path). It clears the notice here and on the presenter page, and this row goes within a minute. If it is not expected, stop the shop first.")],
      why: "Every paid call is real money, and the shop does not stop by itself.",
    }],
    ['finding:shop-spend|spend-unknown', {
      means: "Some of the shop's paid model calls ended without a known cost (for example no answer in time, or a model without a known price), so the real total may be higher than the one shown.",
      fix: [w("Compare with the provider's own usage page if the amount matters. Then run, from the repo root, the whole command shown in the details as \"to dismiss\" (it names the record if this page reads one at its own path); this row goes within a minute and comes back if another call has an unknown cost.")],
      why: "Unknown costs are not in the total, so the next spending warning may come late.",
    }],
    ['notice:shop-spend|record-unreadable', {
      means: "The shop's spending record cannot be read: it is busy or damaged, its writer was stopped while saving, it is of another version, or its path (DASHBOARD_SHOP_SPEND_DB, or a link) leads to a file that is not there.",
      fix: [
        w("Wait a minute: a running shop repairs an interrupted save by itself. If it stays, run, from the repo root (it shows the total, repairs an interrupted save, or says what is wrong; if DASHBOARD_SHOP_SPEND_DB is set, put FALKORCHAT_SPEND_DB= and that path in front):"),
        c('falkor-chat/scripts/shop_spend.sh'),
        w("If that works and this stays, check that the dashboard's DASHBOARD_SHOP_SPEND_DB and the shop's FALKORCHAT_SPEND_DB name the same file (when unset, both use the same default), and that no link on the way to it is broken."),
      ],
      why: "A spending warning may be waiting that this page cannot show.",
    }],
    ['finding:test-seams|test-seams-enabled', {
      means: "The dashboard is running with its test settings on (DASHBOARD_TEST_SEAMS=1), so its environment can steer what it reports.",
      fix: [w("Unset DASHBOARD_TEST_SEAMS and restart the dashboard.")],
      why: "What the dashboard reports can be faked.",
    }],
    ['banner:stale', {
      means: "The dashboard's own checks have stopped refreshing, so nothing shown is current.",
      fix: [w("Wait a minute: the dashboard process exits after about two minutes of this, and if dev-env started it, it is started again. If it does not come back, run dev-env/dev-env start from the repo root.")],
      why: "A clear area could be false while the data is old.",
    }],
    ['banner:fetch-failed', {
      means: "This page cannot get data from the dashboard (it stopped, restarted or is unreachable).",
      fix: [w("Reload the page. If that does not help, run dev-env/dev-env start from the repo root; after a restart of the computer nothing starts by itself (dashboard/README.md).")],
      why: "What is shown may be out of date.",
    }],
  ]);

  const isStr = (x) => typeof x === 'string';
  const filled = (x) => isStr(x) && x.trim() !== '';

  function element(tag, cls, text) {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  // The shell-safe form of one repo path, or null when the page will not offer a command for it.
  // A second layer on top of the server's rule (`paths`): a forged snapshot cannot yield one.
  // Only printable ASCII (0x20-0x7e) gets a command: look-alike and invisible characters never do.
  const PRINTABLE_ASCII = /^[\x20-\x7e]+$/;

  function syncCommand(path) {
    if (!isStr(path) || path === '') return null;
    if (path.length > PATH_MAX) return null;
    if (!PRINTABLE_ASCII.test(path)) return null;
    if (path.includes('\\')) return null;
    if (path.includes('[redacted]')) return null; // the server's mask token: not a real file name
    if (path[0] === '-') return null;
    if (path[0] === ' ' || path[path.length - 1] === ' ') return null;
    // an empty segment covers a leading '/' and a trailing '/'
    if (path.split('/').some((seg) => seg === '' || seg === '.' || seg === '..')) return null;
    const quoted = "'" + path.replace(/'/g, () => "'\\''") + "'";
    return 'coordination-graph/coordgraph.sh sync --confirm coordination ' + quoted;
  }

  function wellFormed(entry) {
    if (!entry || !filled(entry.means) || !filled(entry.why)) return false;
    if (!Array.isArray(entry.fix) || entry.fix.length === 0) return false;
    return entry.fix.every((item) => {
      if (!item || typeof item !== 'object') return false;
      if (item.syncPaths === true) return filled(item.lead) && filled(item.else);
      if ('words' in item) return filled(item.words);
      return filled(item.cmd);
    });
  }

  function fallbackNode() {
    return element('p', 'guidance fallback', FALLBACK);
  }

  // Whole paths the server stated, at most MAX_PATHS strings; anything else counts as none.
  function pathsOf(finding) {
    const list = finding && finding.paths;
    if (!Array.isArray(list) || !list.every(isStr)) return [];
    return list.slice(0, MAX_PATHS);
  }

  function fixNodes(item, finding) {
    if (item.syncPaths !== true) {
      return [item.cmd !== undefined ? element('code', 'cmd', item.cmd) : element('p', null, item.words)];
    }
    const cmds = pathsOf(finding).map(syncCommand).filter((s) => s !== null);
    const nodes = [];
    if (cmds.length) {
      nodes.push(element('p', null, item.lead));
      for (const s of cmds) nodes.push(element('code', 'cmd', s));
    }
    const count = Number(finding && finding.detail ? finding.detail.count : NaN);
    if (!Number.isFinite(count) || count - cmds.length > 0 || cmds.length === 0) {
      nodes.push(element('p', null, item.else));
    }
    return nodes;
  }

  function block(entry, finding) {
    const dl = element('dl', 'guidance');
    const fix = element('dd');
    for (const item of entry.fix) for (const n of fixNodes(item, finding)) fix.appendChild(n);
    const rows = [['What it means', element('dd', null, entry.means)], ['How to fix it', fix], ['Why it matters', element('dd', null, entry.why)]];
    for (const [name, dd] of rows) {
      dl.appendChild(element('dt', null, name));
      dl.appendChild(dd);
    }
    return dl;
  }

  // keys: one key, or candidates in order (first hit wins). Always returns a node.
  function render(keys, finding) {
    for (const key of Array.isArray(keys) ? keys : [keys]) {
      if (!TABLE.has(key)) continue;
      const entry = TABLE.get(key);
      return wellFormed(entry) ? block(entry, finding) : fallbackNode();
    }
    return fallbackNode();
  }

  function forFinding(f) {
    const source = f && f.source;
    if (!isStr(source)) return fallbackNode();
    if (f.kind === 'service-unhealthy') {
      const reason = f.detail && f.detail.reason;
      if (!filled(reason)) return fallbackNode();
      return render(['finding:' + source + '|' + reason, 'finding:*|' + reason], f);
    }
    return render('finding:' + source + '|' + f.kind, f);
  }

  // The exact shapes of the producer's notice text (compose._notice): "no fresh result from
  // <source>" and "<label> unreadable: <reason>" where the label is the source (the
  // coordination source reads "coordination graph").
  const LABEL = new Map([['coordination', 'coordination graph']]);

  function noticeReason(n) {
    if (n.text === 'no fresh result from ' + n.source) return 'no-fresh-result';
    const head = (LABEL.has(n.source) ? LABEL.get(n.source) : n.source) + ' unreadable: ';
    if (n.text.startsWith(head) && n.text.length > head.length) return n.text.slice(head.length);
    const incomplete = n.source + ' incomplete: ';
    if (n.text.startsWith(incomplete) && n.text.length > incomplete.length) return n.text.slice(incomplete.length);
    return null;
  }

  function forNotice(n) {
    if (!n || !isStr(n.source) || !isStr(n.text)) return fallbackNode();
    const reason = noticeReason(n);
    if (reason === null) return fallbackNode();
    const exact = 'notice:' + n.source + '|' + reason;
    // a wildcard says the source's state is unknown; an incomplete list is not that
    return render(n.text.startsWith(n.source + ' incomplete: ') ? [exact] : [exact, 'notice:*|' + reason], null);
  }

  function forBanner(kind) {
    return render('banner:' + kind, null);
  }

  return Object.freeze({ forFinding, forNotice, forBanner, render, syncCommand, keys: () => [...TABLE.keys()], lookup: (key) => TABLE.get(key) });
})();
