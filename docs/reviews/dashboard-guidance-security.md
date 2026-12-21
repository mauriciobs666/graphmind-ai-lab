# Dashboard guidance round: security review (command rendering)

> **Status:** archived · **Owner:** `security-expert` · **Tracks:** GAL-F0056

**Lens:** 1 (code/app), targeted, advisory. **Artifact:** the guidance round's `dashboard/dashboard/web/guidance.js`, `web/app.js`, `model.py` (`is_whole_path`, `Finding.paths`), `checks/drift.py` (`_whole`), `server.py` (CSP, methods), against `docs/plans/dashboard3.md`, FR-15/AC-13/FR-12 of `docs/requirements/dashboard.md`. G1/G2 results (`docs/reviews/dashboard-guidance.md`) and the earlier pass (`docs/reviews/dashboard-security.md`) were read; their proven points are not repeated. Root `REVIEW.md` applied; no `dashboard/REVIEW.md` checked.

CPG: not applicable — no `cpg_dashboard` graph exists and ccg does not cover `dashboard/`; the paths were traced by hand and by execution.

**Verdict: approve with suggestions.** No blocker, no major. The command a reader pastes is byte-exact the path the server stated, quoted correctly, and the page's second filter holds against everything I could forge. Two minors concern what the reader *sees* versus what is pasted (invisible and look-alike names) and one defence-in-depth gap (dot segments).

**Method (all by execution, scratch only).** A throwaway `127.0.0.1:<ephemeral>` fixture server and the repo's headless Chromium rig (`tests/test_web_page.py` classes), served forged snapshots. Nothing touched port 8300, a shared service or a graph; no `coordgraph` command was run (its argument handling was read, not executed). `python3 -I` / venv `-I`; no curl. Scripts: `/tmp/claude-1000/s/633203830962/scratchpad/attack.py`, `attack2.py`.

## Findings

### Minor

**m1. Invisible and look-alike characters pass both filters, so the command the reader sees can differ from the file they believe it names (confirmed).**
Evidence: the page offered a command for `a\u3164b.md` (Hangul filler), `a\u2800b.md` (braille blank), `a\u034fb.md` (combining grapheme joiner), `a\ufe0fb.md` (variation selector), `a\U000e0100b.md`, `a\u1160b.md`, a path starting with combining `\u0301`, and `docs/\u0430.md` (Cyrillic `а`). `is_whole_path` and `_whole` accept all of them too (`model.py:71`, `drift.py:49-52`: `isprintable()` and `plain()==path`; U+3164, U+2800, U+034F, U+FE0F are letters/marks/symbols, not format controls, so `\p{C}` and `isprintable` do not catch them). Two files `docs/reviews/x.md` and `docs/reviews/x<U+3164>.md` render identically.
Why it matters: a collaborator commit can add a file whose name looks like an existing one; the reader cannot tell which command syncs which. Impact is bounded and I could not make it worse than confusion: the pasted string is byte-exact (bash re-parse of every offered command returned argv equal to the original path, 5 words each), and `sync` on a covered file only rewrites the coordination graph with what the hook would write anyway. A leading combining mark also attaches visually to the opening quote, hiding it. So: low severity, not exploitable to run anything.
Fix: offer a command only when the path is printable ASCII (`/^[\x20-\x7e]+$/`); any other whole path goes to the `else` words (already the designed fallback, count logic exists). If non-ASCII names are legitimate in this repo, instead refuse paths containing `\p{M}`, `\p{Lo}` fillers (U+115F/1160/3164), U+2800, and variation selectors, and show a "non-ASCII name" cue. Mirror the rule in `is_whole_path` only if the server should also stop listing them in `paths`; the page-side rule alone suffices because the page is the sink. Test: the corpus above, each must give no `code.cmd`.

**m2. The page accepts dot segments, empty segments, trailing `/` and surrounding spaces (confirmed offered; unreachable from a real producer).**
Evidence: offered: `docs/../../etc/passwd`, `docs/./x.md`, `a//b.md`, `x.md/`, ` lead.md`, `trail .md`, `~`, `~root.md`, `=x.md`, `%x.md`. The server cannot emit most (paths come from `discover`, rooted, no dot segments), so this needs a forged snapshot, which also needs control of the server. Traced the sink: `commands_store.sync_cmd` -> `_relative` (only absolute paths are resolved; the page refuses a leading `/`) -> `sync.sync_paths`: a path not in `parser.found` is `skipped: not a covered file`, or, if the file is gone **and** equals a stored `Source` name, deleted from the graph (`sync.py:112-116`). Never a file write, never outside the coordination graph; `..` cannot name anything outside the repo because membership is by exact discovered path. `~`/`=`/`%` are inside single quotes so are not expanded (bash re-parse confirmed).
Fix (defence in depth, one line in `syncCommand`): reject a path whose `/`-split has an empty, `.` or `..` segment, or that ends with `/` or has leading/trailing space.

### Informational

**i1. Credential-shaped file names (FR-12).** `paths` is deliberately unredacted (`waiting.plain` contract), and a name such as `docs/reviews/sk-...md` appears in `detail.files` already; the delta is that `paths` is not clipped to 600 characters (up to 20 x 200). No new class of leak and the LAN no-login exposure is the accepted earlier decision. No change required; if the owner wants it, have the page refuse a command when the server-side `redact(path) != path`, accepting that the name stays visible in `files`.

**i2. Shell behaviours inferred, not run** (theoretical): interactive history expansion (`!`) is suppressed by single quotes in bash/zsh; fish accepts `'\''`; the page rejects backslash so no fish `\\` ambiguity. Non-interactive bash parsing was verified.

## Verified, held (execution)

- **Quoting round trip.** 50 hostile paths (`'` `"` `$HOME` `` `id` `` `;` `|` `&` `>` `*` `{1,2}` `#` `!!` `$'x'` `~`), each offered command re-parsed with `bash -c printf '%s\0' <args>` and `shlex`: argv equals the original path, exactly 5 words. Refused: leading `-` (`-`, `--`, `- x.md`), leading `/`, any `\p{C}` (bidi `U+202E`, `U+2066`, ZWSP, soft hyphen, tag chars, `U+2028`), any `Zs` except space (NBSP, ideographic space), backslash, 201+ characters (200 offered; counted in code points, equals Python's `len`).
- **Selection and clipboard.** `.cmd` is `user-select: all`, no `::before/::after` content (computed `none`). Click then `Ctrl+C` in Chromium: `getSelection().toString()`, `navigator.clipboard.readText()` and the cloned fragment's HTML all equal the visible text exactly: no trailing newline, no adjacent hidden text.
- **Prototype keys.** `source`/`kind`/`reason`/notice text of `__proto__`, `constructor`, `hasOwnProperty`, `toString`, and `detail["__proto__"]` (own key via JSON): every lookup is a `Map`, result is the fallback line, no exception, `Object.prototype` unpolluted, console clean. Hostile `*` source and HTML-looking reason also fall back.
- **DOM injection.** Payloads `<img onerror>`, `<svg onload>`, `<script>` in paths, titles, detail values, sources, reasons and notice text: `window.__pwn` stayed undefined; zero injected `img/svg/script/b` under `main`. All guidance nodes use `textContent` (`element()`), including the fallback and both banners; the page's source-guard tests cover the sinks.
- **CSP and origin.** `default-src 'self'` plus `frame-ancestors/base-uri/form-action` served on every response (`server.py:48`); `guidance.js` is a same-origin static asset (`index.html:9`, `.js` in the allowlist, `nosniff`); GET/HEAD only, other methods 405.
- **Shape and DoS.** `paths` as a number, string, or array-like object, or an array with `5`/`null`: the whole snapshot is rejected as "unexpected reply" (`validFinding`), not partially rendered. 5,000 paths of 150 characters: 41 commands (20 per finding plus one other), render fast. A lone surrogate in a path is refused by `\p{C}` (and by `ensure_ascii` JSON upstream). `detail.count` of `1e999` falls to the `else` text, no loop.

## What's solid

- Two independent filters (server `_whole`, page `REJECT`) with the page as the sink; the page stricter than the server in the safe direction (Python `isprintable` and ICU `\p{C}` can disagree only on unassigned code points, where the page refuses).
- Literal-text-only guidance table, `Map` lookups, `Object.freeze` export, no data-built markup, no link or handler from data.
- Quoting helper is correct and minimal; `--confirm coordination` in the command means a mismatched graph key refuses.

## Open questions

1. Are non-ASCII file names legitimate anywhere in the covered tree (`docs/**`, ledgers)? If not, m1's ASCII-only rule is the simplest closure (for the implementers).
2. i1: does the owner want credential-shaped names withheld from commands? Default recommendation: no change.

## Pass 2

Commit `84b76ec9` (`guidance.js` `syncCommand`). Re-ran the original corpus (`attack.py`, 50 paths, forged snapshots in headless Chromium on a scratch port, bash/shlex round-trip assert) plus direct `Guidance.syncCommand` probes.

**Verdict: approve.** No new findings.

- **m1: fixed.** Offered now: only printable-ASCII paths. Not offered: U+3164, U+2800, U+034F, U+FE0F, U+E0100, U+1160, leading U+0301, Cyrillic `а`, `é` x200 (the former batch of 14/16/6 offered shrank to 8/10/2, all ASCII). The regex has no `m` flag, so `$` does not admit a trailing newline; `\n` is refused.
- **m2: fixed.** Not offered: `docs/../../etc/passwd`, `docs/./x.md`, `a//b.md`, `x.md/`, `/abs`, leading and trailing space (`' lead.md'`, `'trail '`), `-x`. Offered and round-tripped exactly (argv equals path, 5 words): `a b.md`, `it's.md`, `~x.md`, `$(id).md`, and the earlier shell-metacharacter set.
- **Residual:** `trail .md` (space inside) is offered, correctly quoted. A 200-character ASCII path is offered, 201 refused.
