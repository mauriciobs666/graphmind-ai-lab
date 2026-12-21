# Dashboard initiatives round: security review (git subprocess, document reads, redaction, page 2 browser code)

> **Status:** active · **Owner:** `security-expert` · **Tracks:** GAL-F0057

**Lens:** 1 (code/app), targeted, advisory. **Artifact:** `dashboard/dashboard/checks/gitdates.py`, `efforts.py`, `initiatives.py`, `waiting.py` (redaction), `registry.py`, `compose.py`, `model.py`, `web/app.js`, `web/initiatives.js`, `web/index.html`, `server.py`, `run.sh` at HEAD `c9c546b2`, against `docs/plans/dashboard4.md` §2 and §6 (items a to e). The previous pass (`docs/reviews/dashboard-guidance-security.md`) and the unit gates in `docs/reviews/dashboard-initiatives-impl.md` were read; only what this round adds or changes is judged. Root `REVIEW.md` applied; there is no `dashboard/REVIEW.md`.

**Verdict: approve with suggestions.** No blocker: no input I could build made git run a program, read or write outside the root, follow a link out, leak a plain credential, or add a write path. Two majors are availability problems, not exposure: the Initiatives check has no deadline of its own, and two of its inner loops are quadratic in input an author of the repo controls (M1, M2). M1 is cheap to close and should be closed before the feature's close.

CPG: not applicable — a small stdlib Python component reviewed by execution on scratch repos; no code-graph question was asked.

Method: all runs on scratch copies under the session scratchpad (scratch git repos, a scratch registry built with the component's own `tests/effortfakes.py`, a scripted graph, `python3 -I`-style isolated runs from the dashboard venv). Not run: any server on any port, port 8300, `falkordb-dev`, the real tree or graph. `server.py` and `run.sh` have no change since the first dashboard round (`git log`), so headers, CSP and the Host allowlist are the previously reviewed ones.

## Findings

### M1 (major, confirmed): a long `##` line in a history file stalls the Initiatives check for minutes to hours

`efforts.delivery_heading_efforts` reads each history file up to `HISTORY_MAX_BYTES` (16 MiB, `efforts.py`) and hands the text to `coordgraph.history.delivery_headings`. That function does `line[: m.start()].rstrip().endswith(",")` once per delivery-verb match, so a single heading line with many matches copies the line prefix per match: quadratic in the line length.

Evidence (scratch, `docs/HISTORY.md` holding one line `## ` + `x delivered ` repeated; `InitiativesCheck.run()` end to end): 1.0 MB took 4.2 s, 2.0 MB took 15.4 s, which is already over the check's 12 s budget (`initiatives.py` `timeout_s`). The curve is about n^1.9, so 16 MiB is on the order of 10 minutes or more per cycle. Directly on `delivery_headings`: 262 KB 0.075 s, 1 MB 1.8 s. Any of the shapes `history_files` accepts works (`docs/HISTORY.md`, `<top>/docs/HISTORY.md`, `<top>/kaizen/history.md`, two-level variants). The earlier "3 MB single-line header" test covered headers, not history lines.

Why it matters: `scheduler.run_cycle` stores `timeout` and, because the worker thread cannot be cancelled and a check is single-flight (`prev.is_alive()` then `_store(source, "timeout")`, `continue`), no new worker starts until the old one finishes. Page 2 reads "initiatives unreadable: timeout" for the whole stall, one core is pinned (the daemon thread competes for the GIL with the HTTP handlers), and the 120 s watchdog does not fire, because a timed-out check is re-stamped fresh each cycle by design. The Summary shows nothing (`areas = ()`), so the owner on page 1 sees a healthy dashboard. A restart does not help while the file stays. Who can trigger it: anyone who can write a tracked-shape file in the working tree (an agent, a merge, a generated history). No remote path: the service is view-only.

Fix (any one closes the stall, two is better):
1. In `delivery_heading_efforts`, drop or truncate lines longer than a few KiB before calling `delivery_headings` (a heading is a short line; `text = "\n".join(l[:4096] for l in text.splitlines())`), and lower `HISTORY_MAX_BYTES` to what the largest real history needs (the largest real file is far below 16 MiB; measure and add a margin).
2. Fix the quadratic at its source in `coordination-graph/coordgraph/history.py` (compare `line[:m.start()]` by index, not by copy). That belongs to the `coordination-graph` owner; the dashboard should not depend on it.
3. Add a planted test: a history file with a 2 MB single heading line must finish the check in under the budget. No current test can fail on this class (`REVIEW.md`: a check that cannot fail).

### M2 (major, confirmed by measurement; not reachable at today's size): the document and effort work is unbounded and quadratic

- `efforts.matched_docs` calls `slug_matches` (a regex-backed `_slug_bases`) for every effort × document pair. Measured 3.8 µs per pair: 2,000 efforts × 20,000 documents took 152 s; 200 efforts × 100,000 documents took 79 s (790 s extrapolated for 2,000). The real tree (68 efforts × about 990 documents) is about 0.25 s, so nothing shows today. The 12 s budget is crossed at about 3 million pairs, for example 300 efforts and 10,000 documents.
- `efforts.scan_docs` costs about 155 µs per document (20,000 documents 3.10 s): 100,000 documents is about 15.5 s, over the budget on its own.
- Consequence is the one in M1 (uncancellable worker, page 2 stuck on `timeout`, silent Summary). The check has no cooperative deadline anywhere in `InitiativesCheck._report`; only the git pass has one.

Fix: index the documents once by slug base (`dict[str, list[Doc]]` built in one pass; `matched_docs` becomes a lookup) so the pass is O(E + D); give `_report` a monotonic deadline checked between phases and inside the document loop, and return a closed `timeout` reason itself instead of relying on the scheduler to abandon a thread. Cap the number of documents scanned (and say so in a notice) the way the git output is capped.

### m1 (minor, confirmed): credential redaction is bypassed by an invisible character that is not in the strip list

`waiting._INVISIBLE` strips soft hyphen, zero-width, word joiner and bidi marks, and those splits are masked (verified for `ghp_`, `AKIA`). Characters outside that class are kept, break the token for the regex, and render invisibly or as a space, so the secret still looks whole: tag characters U+E0000 to U+E007F, variation selectors (U+FE0F), combining grapheme joiner (U+034F), U+180E, Hangul filler (U+3164), braille blank (U+2800), U+2028/U+2029 and the ideographic space. Planted `ghp_...` and `AKIA...` with one such character inside: **not masked** in `free_text` output (U+2028 and U+3000 leave a `ghp_` token unmasked; `AKIA` is masked there because of its own split rule). The same set also lets a title hide text (tag characters render nothing).

Real impact is small: it needs a deliberate obfuscation by someone who already holds the secret, and everything shown is the owner's own data. It is still a hole in the stated best-effort rule.

Fix: strip by Unicode category before redacting (`Cf`, `Cc`, `Co`, `Cn`, plus `Mn` of the variation-selector block and `Zl`/`Zp`) and add U+3164, U+2800, U+180E, U+034F explicitly; add a planted test per character.

### m2 (minor, confirmed): other credential shapes that pass through `free_text`

Not masked in my battery: an empty-user URL password (`redis://:pw1@h`, because `_URL_PASSWORD` needs a non-empty user), `glpat-` GitLab tokens of 20 characters, `ASIA` keys, `Basic <base64>` and `password: value` (the last three are documented in `README.md`/`AGENTS.md`). A split with a plain space or NBSP and an `AKIA` token with a hyphen inside also pass; those are unreadable as credentials anyway. Everything else in the battery was masked: `ghp_`, `github_pat_`, `npm_`, `sk-`, `sk_live_`, `AIza`, JWT, `postgres://u:pw@`, `Bearer`, PEM (with and without newlines), base64 of a key pair, Azure `AccountKey=`, Slack webhook, a 40-hex string, padding before and after, and soft hyphen / zero-width / bidi splits.

Fix: allow an empty user in `_URL_PASSWORD` (`[^\s:/@]*:`), add `glpat-[A-Za-z0-9_-]{20,}`.

### m3 (minor, inferred from code): the same document name is masked in `docs` but not where page 2 copies Execution findings

`initiatives._row` masks a credential-shaped file name in `docs` (`redact(d)`), but the copied `graph-drift` finding on page 2 carries `plain(d.path)` unredacted (`checks/drift.py:76`, and its `paths` list), and `plain` is the stated policy for paths. A document named like a token that also drifts therefore shows whole on page 2 and on the Summary. I could not plant it without the real graph (see "Not tested"). Either mask in both places or document that the masking in `docs` is cosmetic. `id`, `slug` and `component` (registry values) are also `plain` by design.

### m4 (minor, theoretical): a regular file swapped for a FIFO between `is_file()` and `open()`

`waiting._safe_file` checks `resolve().is_file()`, then `_read_head` and `delivery_heading_efforts` open the path in a separate step. A FIFO named like a document is correctly ignored when it is already there (planted `fifo.md`: skipped, no hang), as are `/dev/zero` and `/etc/passwd` symlinks, a symlink to a document outside the root, a directory named `x.md`, and a symlinked `docs/` or `docs/<kind>` directory (all absent from `scan_docs`). Only a race that replaces the file with a FIFO in that window blocks `open()` forever, with the M1 consequences. It needs write access and a lucky interleaving, so I did not try to win it.

Fix: open once with `os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)` and test `stat.S_ISREG(os.fstat(fd).st_mode)` on the descriptor.

### n1 (nit): stale statements and small mismatches

- `dashboard/AGENTS.md` ("only `checks/probe_mcp.py` may import `subprocess`") and the `probe_mcp.py` docstring ("The only module in the package that imports `subprocess`") are stale: `checks/gitdates.py` is the second one (the guard test `tests/test_guards_readonly.py` already allows both). Fix at the spec/context close.
- The JS gate rejects more than 2,000 rows (`initiatives.js` `MAX_ROWS`), while the server has no row cap: a 2,001st registered feature makes page 2 read "unexpected reply". Measured payload is 9.2 MB at 2,000 maximum-size rows (compose plus serialize 0.03 s), 23 MB at 5,000. Bandwidth, not CPU. Cap rows server-side with a notice, or raise both.
- A hostile `.git/config` can blank every date silently: a filter driver name containing `=` (`[filter "x=y"]`) makes `filter_overrides` return `None`, so every `changed` reads "not recorded" with only a log line (`notes`), not a page notice; 20,000 filter drivers make the argv too long (`OSError 7`) and give `git unreadable: unexpected` (visible). Both fail closed and only degrade. Consider surfacing the first as a notice.
- Integrity, not a security boundary: a document header decides which effort it belongs to, and `touch` on an uncommitted document sets its "last changed" to now. An author of the repo can therefore make an effort look fresh or archived. That is the "files are the truth" model; I record it so nobody reads the page as tamper-proof.

## What was checked and held (scope items a to e)

**(a) git subprocess.** Positive control first: a naive `git status` and `git -P log -p --ext-diff --show-signature` on the same planted repo fired the marker program. Under `last_changes` nothing ran, and the `.git` tree (bytes and mtimes) was identical afterwards. The plant: `core.fsmonitor`, `core.pager`, `core.sshCommand`, `core.hooksPath` (fsmonitor-watchman, post-index-change, reference-transaction, pre-commit hooks), `core.editor`, `core.askPass`, `core.gitProxy`, `core.attributesFile`, `core.alternateRefsCommand`, `core.untrackedCache`, `diff.external`, `diff.d.textconv/command`, `filter.f` clean/smudge/process, a dotted driver name `filter."a.b"`, `log.showSignature` with `gpg.program`, an `alias.log` override, `uploadpack.packObjectsHook`, `include.path`, `includeIf gitdir:`, a `.gitattributes` with `filter`, `diff`, `text eol`, `ident`, and a self replace ref. Layouts: `.git` as a file pointing at another repository's gitdir (that repo's hostile fsmonitor and filter did not fire), `.git` as a symlink, `core.worktree` elsewhere (refused: "root is not the repository top level"), `extensions.worktreeConfig` with a hostile `config.worktree`, executable hooks in `.git/hooks` with `gc.auto=1` and `gc.autoDetach=false`, driver names with a space, quote, backslash and uppercase, and 20,000 drivers. A dirty file with the same size (so git compares content, which is what runs a clean filter) was present in every case; the clean filter fires on a naive `git ls-files -m` and not under `last_changes`. `--literal-pathspecs` and `--` hold for file names `*glob?.md`, `:(top)x.md`, `-dash.md` and a leading-colon directory (all dated correctly). Names with newline, tab, quote and a 240-character name are quoted or dropped by git and read "not recorded" or are excluded from `docs`; commit messages, author names (planted with a bidi mark and a token) and error text never enter the output (the format is `%x00%cI` plus names; the author is never requested). 40,000 untracked 84-character names (about 4 MB of output) still returned dates in 0.05 s; over the 4 MiB cap the call fails closed. The environment is built from scratch (`GIT_CONFIG_GLOBAL=/dev/null`, `GIT_CONFIG_NOSYSTEM=1`), `PATH` is the configured list so a repository-local `git` is never found, and the only verbs are `rev-parse`, `log`, `ls-files`, `diff-index` and `config --get-regexp`.

**(b) document-read surface.** Reads are bounded (16 KiB per document head) and nothing from a document's body ever reaches the page: only the header's tokens (resolved through the registry) and the file name do. A 100,000-character header line, 16 KiB of `**`, backticks, `GAL-` runs, pipes and a table-heavy head took under 3 ms in `parse_header`, `find_tables`, `_has_unit_table` and `_reviews_tokens` (no regex blow-up). A 300-level directory under a docs kind is not walked (only `<top>/docs/<kind>/*.md`). The one slow path is the history read (M1).

**(c) `localStorage` `dashboard.initiatives.view.v1`.** Static analysis only (see "Not tested"); the U5 gate ran about 40 stored values in a browser. `readPrefs` caps the raw value at 512 characters, parses with `JSON.parse` in a `try`, requires `Object.hasOwn(o, 'v')` and `v === 1`, takes each field through `Object.hasOwn` (a `__proto__` key becomes an own property of the parsed object and is never read), checks `sort` and `stage` against the select's own option values, accepts `component` only as a string of at most 200 characters used only as a strict-equality lookup key (reset to "All components" unless it names a current component), and takes `attention` only when `=== true`. Nothing from storage reaches the DOM except through the select's value. The key holds four view choices, no server data. localStorage is keyed by scheme, host and port, and the server serves no other page or writable path on its origin, so another host:port cannot collide or write it; page 1 has no key of this name.

**(d) redaction of everything the page can now show.** Planted through the real `InitiativesCheck` and `compose` (scripted graph, real registry, real git): credential shapes in a registry title, a document file name (two shapes), a document `Tracks:` header, a paused question and status text, a unit's `needs`, a backlog item marker, title and `dependsOn`, a PEM block, a soft-hyphen-split `ghp_`, a bidi-wrapped `AKIA`, a JWT, `postgres://svcuser:Sup3rS3cret@...`. The five distinctive substrings were absent from the composed body (2.4 KB). Titles, `waiting` and `blocked.by` go through `free_text`; `docs` through `redact`; git failure text becomes a closed class (analyst gate U3 also planted fake `git` binaries that print a credential). Gaps are m1 to m3.

**(e) `initiatives.js` sends nothing.** `grep` for `fetch`, `XMLHttpRequest`, `sendBeacon`, `WebSocket`, `EventSource`, `new Image`, `import(`, `.src`, `.href`, `innerHTML`, `outerHTML`, `insertAdjacent`, `.style`, `eval`, `localStorage`: no hit in `initiatives.js`. Every dynamic string goes through `ctx.el` (`textContent`); the only data in an attribute is `dataset.id`, `dataset.state`, `dataset.flagged` and `dataset.key` on elements (the stylesheet has no `attr()` or `url()`). A `javascript:` document path is text, never an anchor. Bidi controls are stripped server-side (the model also requires printable ids and paths); the Unicode gaps are m1. The only network call in the page is `app.js`'s own `fetch(API, {method:'GET', credentials:'omit'})`. CSP is unchanged (`default-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'`), so even a regression could not post off-origin; the new asset is served by the existing flat-name rule and `web/` holds only the five expected files.

**View-only guarantee.** No new write path: the check reads through `connect_readonly` and `ro(...)`, git uses read verbs only (hash identical before and after), `server.py` still answers only GET and HEAD, and no route was added. The registry reader is the existing `ReadOnlyIdentity`.

## What is solid

The git wrapper is the strongest part of the round: closed verb list, scratch environment, process-group kill, capped output, fail-closed on every parse doubt, and a stamp never clamped. Symlink handling in the scan (`resolve()` against `real_root/path`) held against every layout I planted. The row and model validation is strict on both sides (Python model and the JS gate with its own caps, count cross-checks and a coverage that must equal the rows' own).

## Not tested

- Any browser behaviour: I did not drive Chromium, so (c) and the DOM claims in (e) rest on code reading plus the U5 gate's executed probes. No hostile `localStorage` value was injected by me.
- No dev server was started on a scratch port (no HTTP-level run), so request amplification was measured on `compose` plus `json.dumps` only, not through sockets; the 120 s watchdog and single-flight rule were read from `scheduler.py`/`AGENTS.md`, not run.
- Nothing ran against the real graph or the real registry: `graph-drift` redaction (m3) and the live drift path are inferred from `checks/drift.py`.
- The race in m4 was not attempted.
- 100,000-document and 2,000-feature trees were extrapolated from 20,000-document and per-pair measurements, not built whole.

## Open questions

- For `coordination-graph/` owner: the quadratic in `coordgraph.history.delivery_headings` (M1) also runs in the coordination graph's own sync; worth a separate look.
- Should a stuck Initiatives check surface on the Summary? The plan chose page 2 only (`areas = ()`); with M1 and M2 that means a pinned core with a clean Summary.

### Proposed REVIEW.md lines

Target: root `REVIEW.md`, heading "Always check" (source: M1 and M2 above).

- A check or collector that reads files it does not control and feeds them to a parser is run once with a planted worst-case input per axis (one very long line, one very large file at the read cap, very many small files) and its wall time compared with its own budget; a cap on bytes is not a cap on work. The planted run is a test, not a one-off.
