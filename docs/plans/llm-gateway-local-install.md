# llm-gateway: a local-only dev mode (no sudo, no holder)

> **Status:** active · **Owner:** `architect` · **Tracks:** GAL-F0046 · **Extends:** `docs/plans/llm-gateway.md`

`docs/plans/llm-gateway.md` stays authoritative. This note states what a one-laptop, local-providers-only user needs of it. Full hardening is deferred, not dropped (section 5). No code changes are made by this note.

## 1. Why free-prose ccg fails today (read from code)

| Need | Where | Fails when |
|---|---|---|
| `gateway.toml` at `/etc/llmgateway/gateway.toml` (`LLMGATEWAY_CONFIG` moves the path only) | `interpret.py:default_wiring` -> `ConfigSource(resolve_path(library=True))` | absent or not owner-protected: `ModelError` "no usable owner configuration" (`interpret.py:_config`) |
| Owner-protected: `O_NOFOLLOW`, file uid in `{0}` (`config.py:PRODUCTION_TRUSTED_UIDS`, the only value `default_wiring` uses), mode `& 0o022 == 0`, every ancestor uid `{0}` and not group/other-writable | `ownercheck.py:read_owner_file` | any user-owned file; no env var or option reaches `trusted_uids` |
| Installed manifest `/etc/llmgateway/ccg/system.yaml` (fixed `DEFAULT_MANIFEST`, same `{0}` check): start-up check and `local-only` scope markers | `startup.InstalledManifest`, `manifestmarkers.ManifestMarkers` | same |
| Call sites `ccg_interpret`, `ccg_summarize`, each a `chain` of providers whose URLs the manifest lists | `startup.check` | missing call site. `RUNBOOK.md` step 3's base file has only `[deployment]`, so even the full runbook does not make ccg work until it is built from `cpg/ccg/gateway/gateway.sample.toml` |
| The egress broker, started by hand; `ModelRun` opens a broker `answer` run and the call goes broker -> local model | `interpret.py:ModelRun`, `broker/server.py:main` | not running |

Not needed for a local-only run: holder, `llmholder`, service, caller credentials, the code root, any unit. `server.py:_parse` requires `--require-owner-protected` only together with `--key-holder-socket`. `install.sh owner-files` cannot be used alone: every subcommand first runs `guard_code_root` (runs only from `/opt/llmgateway/deploy/`).

## 2. Options

| | A. Full runbook | B. Two root-owned files, hand-installed | C. Dev mode (recommended now) |
|---|---|---|---|
| Needs | 17 sudo steps, `llmholder`, unit, `/opt` | about four `sudo install` commands | no sudo, nothing under `/etc` |
| Code change | none | none | one small unit (section 4) |
| Stops a same-uid agent editing config/manifest | yes | yes | **no** |
| Hosted provider / key | supported | not set up | **made impossible in this mode** |
| AC-5 / FR-8 | open until tier 2 passes | not applicable (no key) | not applicable (no key) |

B is the intermediate step if a root-owned file is wanted without the runbook: `sudo install -d` for `/etc/llmgateway` and `/etc/llmgateway/ccg`, then `sudo install -m 0644 -o root -g root` for each file (read each first; install from a path only you control; `owner-files` is unusable without the code root). It needs no code change.

## 3. Dev mode (C): what the user does

1. Create `~/.config/llmgateway/gateway.toml` from `cpg/ccg/gateway/gateway.sample.toml`, reduced to `[deployment] local_endpoints`, `[providers.lmstudio]` (Ollama later: its own provider, URL and manifest entry), `[scope_sources.ccg-manifest]` and the two `[call_sites.*]`. Delete `[providers.anthropic]`, `[holder]`, `[[run_bounds]]` and every holder key. `chmod 0700 ~/.config ~/.config/llmgateway` and `chmod 0600` the file, and keep `$HOME` not group/other-writable (the ancestor walk refuses a 0775 home).
2. Export `CCG_GATEWAY_DEV_LOCAL=1` in the shell that runs ccg (explicit and per shell, never a default).
3. Start the broker as today: `cd cpg && .venv/bin/python -m ccg.broker.server --system ccg/system.yaml`.
4. Ask ccg a free-prose question. Each run prints a stderr banner "gateway DEV-LOCAL mode: owner checks trust uid <n>; hosted providers refused".

The manifest read in dev mode is the checkout's `cpg/ccg/system.yaml` (its location derived from the installed `ccg` package, not an env path). Its inert `anthropic` entry is harmless: no chain may reach it.

**Residual, unsoftened.** In this mode the owner check protects nothing against an agent running as your uid: it can rewrite the config, the manifest, the checkout code or the broker, and widen what a *local* call may reach (any loopback address its edited config lists, or any local-only repo it flips). The mode is a convenience for a laptop with no key and no hosted use, and a tripwire against accident. What it does guarantee, structurally, is that **no hosted call and no key** can exist in it (section 4, guards G1-G4).

## 4. The code change (one unit, about 80 lines plus tests)

- `llm-gateway/src/llmgateway/config.py`: `dev_local_source(path) -> ConfigSource` using `trusted_uids={0, os.getuid()}`, wrapped so `get()` raises `ConfigError` unless the parsed file passes **G1**: every provider's `base_url` is `http` with a loopback IP literal (`is_local`); no provider has `key_ref`, kind `anthropic`, `pinned_models` or an `https` URL; no `[holder]` table, no `holder_socket`/`holder_uid`, no `[[run_bounds]]` hosted bounds; every call-site and override chain step names only such a provider. Refused, not ignored.
- `cpg/ccg/front/interpret.py:default_wiring`: when `CCG_GATEWAY_DEV_LOCAL` is exactly `1`, build the wiring from `dev_local_source` (default path `~/.config/llmgateway/gateway.toml`, `LLMGATEWAY_CONFIG` still overriding), a `ManifestMarkers`/`InstalledManifest` with `trusted_uids={0, os.getuid()}` and the checkout manifest path, and print the banner. **G2:** if `/etc/llmgateway/gateway.toml` exists, refuse to start (one mode at a time; the full install wins by removing the variable).
- `cpg/ccg/gateway/startup.py`, `manifestmarkers.py`: no logic change beyond receiving the injected uids and path (both already take them as constructor arguments).
- Already structural, to be asserted by tests rather than built: **G3** the holder and service read only the root config with env ignored and uid `{0}` (`config.resolve_path(library=False)`), so a dev file can never authorise a key; **G4** a hosted step from a caller's process raises `HostedFromCallerProcess` before any socket opens (`transport.py`), and the broker's `--key-holder-socket` requires `--require-owner-protected` (uid `{0}`), so the broker cannot forward hosted either.

Tests (red to green): the variable unset leaves every current refusal unchanged (user-owned file still refused); set, a user-owned config with a loopback `lmstudio` chain works end to end through a broker double; each G1 violation (hosted URL, `key_ref`, `[holder]`, a hosted chain step, a non-loopback host, a hostname) is refused; G2 refuses with `/etc` config present (anchor seam); a group-writable home refuses; the banner prints; G3 and G4 assertions on holder/service path resolution and `HostedFromCallerProcess`. Mutation check: dropping any G1 clause fails a test.

## 5. Upgrade path (a hard guard, not a convention)

Before any hosted provider or key exists: unset `CCG_GATEWAY_DEV_LOCAL`, delete `~/.config/llmgateway/gateway.toml`, and do the full runbook (code root, `holder-account`, `owner-files` with a config carrying the hosted provider and `[holder]` ceilings, `caller`, holder unit, root `check`, broker restarted with `--key-holder-socket`). Re-verify with the tier-2 suite (`tests/deploy`, `-m deploy`), including AC-5 and the Docker-group decision made before any real key (runbook step 0), then the live smoke (step 13). The guards enforce this: a key needs the holder, which reads only the root config (G3); the library cannot call hosted without the holder (G4); the dev config cannot name a hosted step (G1); and dev mode refuses to run once the root config exists (G2). AC-5, FR-8 and D14 stay open, recorded not applicable, not passed.

## 6. Decisions for the stakeholder

| # | Decision | Default |
|---|---|---|
| 1 | Dev mode (C) now, or B (four sudo commands, no code) | C |
| 2 | Opt-in by shell variable `CCG_GATEWAY_DEV_LOCAL=1` (an agent in your shell can also set it; accepted as the residual) | variable |
| 3 | Dev manifest = checkout `system.yaml` (loses the local-only flag's tamper-resistance in dev) | accept |
| 4 | Fix the runbook step-3 base config gap (a docs change, separate from this unit) | yes |
