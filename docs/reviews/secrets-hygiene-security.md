# Secrets hygiene: is anything secret committed or about to be, and what prevents an accident

> **Status:** active · **Owner:** `security-expert` · **Tracks:** GAL-F0046

Lens 3 (secrets/infra-hardening audit), advisory only. Dispatched 2026-12-20 on the stakeholder's request: "I dont want my secrets accidentally committed". Offline, read-only: no network, no provider contact, no git write, no tree change. No secret value appears in this report: hits are given as path, line or commit, shape, and at most first 4 and last 2 characters or a length.

## Scope and verdict

Reviewed: the whole working tree including untracked and gitignored paths; the full history of every ref (`git log --all -p`, 2,029 commits, plus the one stash and 177 unreachable commits and 4 unreachable blobs); sensitive-looking filenames across all history including deleted files; prevention (ignore rules, hooks, CI, scanners); the llm-gateway install and runbook flow; agent and MCP configs.

**Verdict: approve with suggestions.** No live secret found in the tree or in history. Every key-shaped hit is a documentation example, a redaction-test probe, or an `sk-ant-FAKE-` form. Nothing stops the *next* accident, though: there is no pre-commit hook or CI scan and `.gitignore` covers only `.env` and `.pypirc` of the common secret filenames. That matters now because the runbook's D14 step puts a real provider key on this machine.

CPG: not applicable here (lens 3 is a secrets audit, not a code-security review).

## Findings

### Major

**M1. No control stops a secret being committed.** Confirmed.
- `.git/hooks/` has only the stock `*.sample` files; `core.hooksPath` unset; no `.github/`, `.gitlab-ci.yml` or `.pre-commit-config.yaml`; `gitleaks`, `trufflehog` and `detect-secrets` are not installed (`which` finds none).
- `.claude/settings.json` hooks are only the coordination-graph sync (PostToolUse). The guard scripts under `claude/scripts/` and `claude/*/hooks/` police write paths and destructive operations, not content. The deny rules there cover only the session-footer commit/PR patterns.
- The only barrier today is the agents' "commit by explicit path, never `git add -A`/`.`/`commit -a`" rule (`claude/AGENTS.md:136`, `claude/docs/SPEC.md:361`). It is prompt-level and does not bind a human running `git add -A`.
- Fix (devops): see the prevention proposal below.

**M2. `.gitignore` leaves the usual secret filenames unignored.** Confirmed with `git check-ignore`.
- Ignored today: `.env`, `.envrc`, `.pypirc`, `.streamlit/secrets.toml`, `*.log`, `.claude/settings.local.json`, `cpg/.audit`, `cpg/.ccg-work`, `cpg/.cpg-artifacts`.
- **Not ignored**: `.env.local`, `.env.prod` (only the exact name `.env` is), `*.pem`, `*.key`, `id_*`, `credentials*`, `secrets.*`, `*.token`, `.netrc`, `.npmrc`, `*.rdb`, `*.ipynb` (outputs), and any local `gateway.toml` or `*.cred` placed in-repo.
- Why it matters: a stray `git add -A` (or an unaware human) would take any of them. The real-key paths in the design are outside the repo (`/var/lib/llmholder/keys/`, `~/.config/llmgateway/`), so this is defence in depth, not a present leak.
- Fix (devops): add the patterns, keeping the existing `!cpg/tests/data/config/repo1/.env` negation (see M1 proposal).

### Minor

**m1. A tracked `.env` is deliberate.** `cpg/tests/data/config/repo1/.env` is tracked via a `.gitignore` negation (commit `0d7326d2`). Its values are synthetic (`API_KEY` starts `abc1`, `WS_ID` is a demo id). Any scanner needs an allow-list for this path, or it will fire on every run.

**m2. `backup/pre-secret-fix` is a local-only pre-rewrite copy of history** (tip `5c29e110`, 2026-10-31; 47 of its 48 commits beyond the merge-base `6590e033` have patch-equivalent twins in `main` under different hashes; it is on no remote branch, `git branch -r --contains` finds nothing). Evidence of what the earlier "fix" was: the backup commit `ae0b2103` and its `main` twin `f325b1f9` differ in two lines of `docs/plans/connected-code-graph-bundle-spec2.md`, where a realistic-looking `sk_live_51…` (36 chars) in a test table and a Slack-webhook-shaped URL were replaced with `sk_live_FAKE-…-EXAMPLE-…` and `…EXAMPLEexample…`. Both are synthetic examples of the redaction tests, not live keys (I did not test them against anything), so I classify the incident as a scrub of look-alike values, probably to satisfy a push scanner. Consequences: (a) `main` was rewritten once already, so the 5 local-ahead commits are the only ones not on `origin` and any later purge is a second rewrite; (b) that branch still carries the old look-alike values in its objects, so pushing it (or `git push --all`/`--mirror`) would re-publish them and could trip a push scanner. Keep it local, or delete it only on the stakeholder's decision (not done here). Open question 1 below.

**m3. Local filesystem paths and identity in tracked files.** 105 tracked files contain `/home/mauricio`; commit metadata carries a personal email and a GitHub noreply email. Not a credential. Commits `857f6587` and `bebfb7bb` already genericized part of this; the rest is stakeholder's call if the repo is ever made public.

**m4. Residue outside the repo (report only).** `~/.cache/ccg-broker-tests/` holds 18 temp dirs with 25 key/cred files; the two I opened start `sk-ant-FAKE-` (45 bytes). They are test fakes, outside the repo, and cannot be committed by repo-relative `git add`. `~/llmgw-tier2`, `~/.config/llmgateway`, `/var/lib/llmholder` and `/etc/llmgateway` do not exist yet, so no real key is installed at review time. No `ANTHROPIC*`/`OPENAI*` variable in the environment.

### Nit

- Untracked clutter that a `git add -A` would pick up: `resume_*.sh` (5 files, 71 bytes each, no secret content) and `skills/skills` (an absolute symlink into the repo). Not secrets; should be ignored or removed by their owner.
- `opencode/agents/tank/opencode.json:9` carries `"apiKey": "lm-studio"`, the documented LM Studio placeholder, not a credential.

## Evidence

**Working tree** (tracked, untracked and ignored; excluding `.venv`, `node_modules`, `__pycache__`, vendored `corpora`): key-shape scan for Anthropic, OpenAI, GitHub, AWS, Google, Slack, Stripe, JWT, private-key header, URL credentials, bearer headers, Hugging Face, plus a generic `*key/token/secret/password = <20+ chars>` assignment scan. 79 distinct (file, shape) hits, all classified:
- Documentation examples: `AKIAIOSF…LE` (AWS docs example), `ghp_16C7…4a` (GitHub docs example), the jwt.io sample JWT, the `xoxb-…EXAMPLE` and `sk_live_` strings in `docs/plans/connected-code-graph-bundle-spec2.md` and `docs/reviews/connected-code-graph-bindvalue.md`.
- Redaction-test probes: `dashboard/tests/test_text_safety.py`, `docs/test-reports/dashboard*-evidence/hostile.json` and `tp_hostile.py`, `cpg/tests/test_config_extractor.py`, `cpg/tests/test_bundle.py`, `cpg/tests/test_assemble_rows.py` and `test_writer_rules.py`. The `ghp_…R8` (40) and `ghp_…I3` (37) values have no "fake" word in them, but sit in `probe`/screen-must-withhold test inputs; I classify them as test fakes by context, not by content. I did not test them against any provider.
- `sk-ant-FAKE-…` forms: `llm-gateway/tests/**`, `cpg/tests/test_broker_startup_process.py`, `test_gateway_suite_fr8.py`, `docs/plans/anthropic-api-adoption.md`, `docs/reviews/llm-gateway-security.md`.
- URL-with-credential hits: `postgres://user:…@` and `http://…@` test strings and docs; `S3cr3tPass@db.internal` is a test fixture.
- Ignored work areas: `cpg/.ccg-work` (9.4 GB, 84k files) and `cpg/.audit`, `cpg/.cpg-artifacts`, `.claude/`, `claude/*/.claude/`, `coordination-graph/.state`, `.work-items`: no real-shape hit that is not a copy of a tracked file. Four `sk-…` matches there are Norwegian words inside Go `golang.org/x/text` tables. Private-key headers under `.ccg-work/corpora` are vendored upstream test certificates (gin, pistache), not ours. `cpg/.audit/*.jsonl` contain no `sk-ant`, `Authorization` or `Bearer`. `.claude/settings.local.json` has permissions only, no env or secret.
- No `*.rdb`, `kubeconfig`, `.netrc`, `.npmrc`, `.pypirc`, `id_*`, `.kdbx` or notebook anywhere in the repo or its ignored dirs (the FalkorDB `*.rdb` search covered `/` on this filesystem). Tracked `.env*` files are the four examples plus the synthetic fixture `.env`.

**History**: added lines of every commit on every ref (50 distinct key-shaped values), each present in the current tree and each classified as above; no value exists only in history. Sensitive filenames ever committed: `.env.example` files, `.streamlit/secrets.toml.example` and `deprecated/salesperson/.env.example` (deleted since; examples), and the fixture `.env`. Unreachable commits and blobs (177 and 4), the stash (a falkor-chat repository diff): nothing key-shaped except the same docs examples (the unreachable blob is an earlier copy of the bindValue advisory). The backup branch's own commits (the pre-rewrite copy, see m2) were scanned too: 5 hits, all documentation examples, one of them (the `sk_live_51…` look-alike) absent from `main`.

**Config and docs**: `.mcp.json` env blocks carry host and port only. `kiro/.kiro/agents/falkor-chat-demo.json` and the `opencode/` configs carry no key. `falkor-chat/server/.env.example` and `cpg/fixtures/system1/fx-svc/.env.example` hold example ids only. `cpg/ccg/gateway/gateway.sample.toml:26` and `llm-gateway/deploy/RUNBOOK.md:336` carry only `key_ref = "/var/lib/llmholder/keys/anthropic.key"`, a path. The uncommitted RUNBOOK and `config.py` diff adds no key-shaped text.

**Key-handling flow, as written** (`llm-gateway/deploy/RUNBOOK.md:354`, `:384-386`; `install.sh:22,139-146`; `docs/plans/llm-gateway-local-install.md`): the test key is generated at runtime with `umask 077` into `$SCRATCH` (`~/llmgw-tier2`, outside the repo) and shredded. The real key is typed with `read -rs` into a shell variable, piped via `printf` (a builtin, so not in `argv` or process listing) to `install.sh holder-account --key-from-stdin`, which writes it `0600` under `/var/lib/llmholder/keys/`. `umask 077` throughout. Caller credentials go to `~/.config/llmgateway/callers/*.cred`. None of these paths is inside the repo, so a repo-scoped `git add` cannot reach them. The residual route is human error (pasting a key into a chat, a doc or an agent prompt).

## What is solid

- Real-key paths are outside the repo by design, and the sample config carries references only.
- Key entry is hidden-input and stdin-only, never an argument.
- Test fakes follow one convention (`sk-ant-FAKE-`), so an allow-list is cheap.
- The commit flow by explicit path, and the dashboard's own credential masking (AC-10), both exist.
- No history rewrite is needed today.

## Prevention proposal (one small `devops` change)

1. **`.gitignore`**: add `.env.*` (keep `!.env.example` and the existing `!cpg/tests/data/config/repo1/.env`), `*.pem`, `*.key`, `*.p12`, `*.pfx`, `id_rsa*`, `id_ed25519*`, `credentials*`, `secrets.*`, `*.token`, `*.cred`, `.netrc`, `.npmrc`, `*.rdb`, `kubeconfig`, `*.kdbx`, `gateway.toml`. Check the effect with `git check-ignore -v` on a list of sample names, and `git ls-files -ci --exclude-standard` that no tracked file now matches (the fixture `.env` and the vendored-test certs under `cpg/fixtures` or `model-bench`, if any, are the ones to watch).
2. **A stdlib-only staged-diff scanner**, run as `.git/hooks/pre-commit` (or a tracked script plus `git config core.hooksPath`). It reads `git diff --cached -U0`, only added lines, and blocks on: the shapes listed in this report, plus a `*_KEY/_TOKEN/_SECRET/_PASSWORD` assignment of 20+ characters of key-alphabet. Allow-list: any value containing `FAKE`, `EXAMPLE` or `example`; the documented examples (`AKIAIOSFODNN7EXAMPLE`, `ghp_16C7…` from GitHub docs, the jwt.io sample); and paths `cpg/tests/`, `dashboard/tests/`, `llm-gateway/tests/`, `docs/test-reports/*evidence*/`, `docs/reviews/`, `docs/plans/` where the redaction tests plant probes (an allow-list of paths is weaker; prefer per-value allowing and add the `ghp_`/`xoxb-` probes to a small checked-in allow-list file). It must also block added files by name (the M2 list) and print file, line and shape, never the value. Pattern source: the 13 shapes in this review; a first run against the history gave 0 unexplained hits, which is the acceptance bar.
3. **Tests for the scanner**: one per shape (blocked), one per allow-list entry (passes), and an assertion that its output never contains the matched value.
4. Hooks do not travel with a clone: keep the script tracked and have the `core.hooksPath` line in the setup doc. Server-side enforcement does not exist (the remote is a plain SSH remote, and I did not check whether it is public); a CI scan would be a later addition.
5. Agent side (route to `cobb`, not urgent): the commit-by-path rule is the only agent control; a PreToolUse content guard on `git commit` is possible but unnecessary once the hook exists.

## What to do now (ranked)

1. Nothing to rotate or purge: no live secret found. No history rewrite is recommended; one is not warranted without a secret.
2. Build the prevention change above before the D14 real-key step.
3. Do not paste a provider key into a chat session, a prompt or a doc: Claude Code transcripts under `~/.claude/projects/` and the `ws:agent-team` workspace store text verbatim, and neither is scanned by anything. Use the hidden `read -rs` flow only.
4. If a secret is ever found committed: rotate at the provider first; confirm non-destructively with `git log --all -S'<first-8-chars>' --oneline` and `git branch -a --contains <sha>`; only then consider a rewrite (`git filter-repo`), which needs the stakeholder's decision and a force-push to the remote (`origin`, 5 local commits are unpushed, so the rest of history is already there).

## Not scanned, and why

- `~/.claude/projects/**` transcripts and other home-directory files: outside the repo and out of scope. They may hold anything typed in a session.
- The full content of the `ws:agent-team` workspace: one semantic probe ("API key token password credential") returned no credentials, but that is a similarity search, not a scan, and I read only the top 8 results.
- Vendored third-party code in `cpg/.ccg-work/corpora`, `.venv`, `node_modules`: skipped for the generic scans (private-key-header scan only on `corpora`; it hit upstream test certs).
- Binary files and any added line longer than 4,000 characters in the history scan (the scan truncated those lines); 20-character floor on the generic assignment shape, so short passwords are not covered.
- Whether the GitHub repo is public, and what is already on the remote beyond `origin/main`: offline by instruction.
- Mutated or `git gc`-pruned history: not examined beyond `fsck --unreachable`.

## Open questions

1. (stakeholder) Confirm what the "secret fix" behind `backup/pre-secret-fix` was. I could only reconstruct a scrub of look-alike test values (m2). If any real credential was involved and has not been rotated, this review cannot see that, and it would be live in that branch's objects.
2. (stakeholder) Is `origin` a private repository? It decides how much weight the personal-email and home-path items carry.
3. (`devops`) Hook location: `.git/hooks` per clone or a tracked `core.hooksPath` directory? The second survives a fresh clone.
