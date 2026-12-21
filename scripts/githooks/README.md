# githooks: staged-diff secret scan

A `pre-commit` hook (staged content) and a `commit-msg` hook (the message) that stop a secret from being committed by accident. Stdlib-only Python 3.12,
no dependencies. It lives in tracked `scripts/githooks/` (the repo has no root build, and a
tracked directory survives a fresh clone, unlike `.git/hooks`).

## Enable it (one command, idempotent)

    scripts/githooks/install.sh --dry-run   # prints what it would change
    scripts/githooks/install.sh             # sets repo-local core.hooksPath=scripts/githooks
    scripts/githooks/install.sh --uninstall # turns it off again

Hooks do not travel with a clone: run the installer once per clone. It refuses to replace a
different `core.hooksPath` unless you pass `--force`.

## What it checks

`commit-msg` runs the same matcher over the commit message (comment lines skipped).

Only the lines **added** by the staged change (`git diff --cached -U0`) plus the names of newly
added files. Removed and untouched lines never block a commit.

| Rule | Shape |
|---|---|
| anthropic-key, openai-key | `sk-ant-...`, `sk-...` (32+ chars, mixed letters and digits) |
| github-token, github-pat | `ghp_`/`gho_`/`ghu_`/`ghs_`/`ghr_`, `github_pat_` |
| aws-access-key | `AKIA`/`ASIA` + 16 |
| google-api-key, slack-token, stripe-live-key | `AIza...`, `xox[abprs]-`, `sk_live_`/`rk_live_` |
| private-key-header | `-----BEGIN ... PRIVATE KEY-----` |
| url-credentials | `scheme://user:password@host` (not `user:pass@`, `${VAR}`, a bare port) |
| bearer-token | `Authorization: Bearer <20+ chars>` |
| secret-assignment | a name ending `_KEY`/`_TOKEN`/`_SECRET`/`_PASSWORD` set to 20+ chars of high entropy |
| secret-assignment-bare | `password:`, `token=`, `"apiKey":` style names with no underscore suffix: 20-64 chars, mixed case plus digit, entropy 4.4+ (stricter, so code identifiers do not fire) |
| sensitive-filename | a newly added `.env`, `.env.*`, `*.pem`, `*.key`, `id_rsa*`, `credentials`/`secrets` (extensionless or `.json .yaml .yml .toml .env .txt .ini .cfg`), `*.token`, `*.cred`, `.netrc`, `.npmrc`, `*.rdb`, `gateway.toml`... (`.example`/`.sample`/`.pub` excepted) |

A blocked commit prints `path:line  rule  fingerprint` only (length, plus first 2
characters for values of 20+ chars). **The value is never printed**, so a failing hook cannot leak
it into a terminal or log.

## Allowed forms

- A value containing `fake`, `example`, `placeholder`, `dummy`, `redacted` (case-insensitive), e.g. the `sk-ant-FAKE-...` test-key form and the AWS documentation example. A placeholder word elsewhere on the line does not waive a real key.
- **Human only.** An inline marker `# secret-scan: allow <reason>` (reason required, any comment syntax). It waives only the heuristic rules (secret-assignment, secret-assignment-bare, url-credentials, bearer-token), **never** a provider-key shape (`sk-ant-`, `sk-`, `ghp_`, `github_pat_`, AKIA/ASIA, AIza, xox, `sk_live_`, PEM headers).
- **Human only.** An entry in `secret-scan-allow.txt`: `sha256:<hash of the value> <reason>` (documentation examples, redaction-test probes; the file stores no values) or `path:<glob> <reason>`. Hash a value with `printf '%s' '<value>' | python3 scripts/githooks/secret_scan.py --hash`.

## Escape hatch and agents

A false positive: fix it with an allow form above (a human decision). Last resort for a human: `git commit --no-verify`.
**Agents must never add a marker, never add an allow entry and never use `--no-verify`.** On a block an agent stops and reports the finding (path, line, rule) to its human.

## What it does not catch

- A secret typed into a chat, a prompt or a transcript (`~/.claude/projects/`, `ws:agent-team` store text verbatim, unscanned).
- Anything already pushed or already in history; it never reads history.
- Short or low-entropy passwords (20-char floor on assignments), secrets without a recognisable shape or name, secrets split across lines, base64/encoded blobs, binary files.
- Content hidden by `git commit --no-verify`, by a clone where the installer was not run, or by a non-git route (copy to a server, upload).
- A worktree or checkout at a commit that has no `scripts/githooks/` directory runs no hook (git finds nothing at the relative `core.hooksPath`).
- It is not server-side: there is no CI and no remote check.

The root `.gitignore` also ignores the usual secret filenames (`.env.*`, `*.pem`, `*.key`, ...) so
`git add -A` does not stage them in the first place; the scan is the second layer.

## Tests

    cd scripts/githooks/tests && python3 -m pytest -q     # needs pytest; e.g. cpg/.venv/bin/python

Includes a positive control per rule (values built at runtime), the allowed forms, a never-print-the-value
check, added-lines-only, a real hook run in a scratch repo, and mutation checks on a copy.
