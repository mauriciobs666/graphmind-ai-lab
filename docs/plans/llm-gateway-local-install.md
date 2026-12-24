# llm-gateway: a local-only dev mode (no sudo, no holder)

> **Status:** superseded · **Owner:** `architect` · **Tracks:** GAL-F0046 · **Extends:** `docs/plans/llm-gateway.md` · **Superseded by:** `docs/plans/simple-hosted-key.md`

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
| Hosted provider / key | supported | not set up | no key exists; every hosted attempt fails closed |
| AC-5 / FR-8 | open until tier 2 passes | not applicable (no key) | not applicable (no key) |

B: `sudo install -d` for `/etc/llmgateway` and `/etc/llmgateway/ccg`, then `sudo install -m 0644 -o root -g root` per file (read each first; install from a path only you control; `owner-files` is unusable without the code root). No code change. **Move from C to B the moment a second user, a key or any network exposure appears.**

## 3. Dev mode (C): what the user does

1. Create `~/.config/llmgateway/gateway.toml` from `cpg/ccg/gateway/gateway.sample.toml`, reduced to `[deployment] local_endpoints`, `[providers.lmstudio]` (Ollama later: its own provider and manifest entry), `[scope_sources.ccg-manifest]` and the two `[call_sites.*]`. `chmod 0700 ~/.config ~/.config/llmgateway`, `chmod 0600` the file; `$HOME` must not be group/other-writable (the ancestor walk refuses 0775).
2. Export `CCG_GATEWAY_DEV_LOCAL=1` in the shell that runs ccg. **Agents must never set this variable**; only the human does, per shell.
3. Start the broker as today: `cd cpg && .venv/bin/python -m ccg.broker.server --system ccg/system.yaml`.
4. Ask a free-prose question. A stderr banner and a notice carried in the answer (stderr is invisible under MCP) say: DEV-LOCAL mode; owner checks trust uid `<n>`; hosted refused; **the manifest is also user-editable and the broker reads the same checkout file, so its R5/R6 policy is no longer an independent copy**; a loopback address can be forwarded off the machine (for example WSL mirrored networking), so loopback is not proof of "local".

The manifest read is the checkout's `cpg/ccg/system.yaml` (located from the installed `ccg` package, no env path). Its inert `anthropic` entry is unreachable: no chain may name it.

**Residual, unsoftened.** The owner check protects nothing against an agent running as your uid: it can rewrite the config, the manifest, the checkout code or the broker, and redirect a *local* call to any loopback address it lists or flip a repo out of `local-only`. The mode is a convenience for a laptop with no key and no hosted use, and a tripwire against accident. What holds structurally: no key exists, and every hosted attempt fails closed (no holder exists in this mode; a broker with no holder never forwards hosted: `server.py` R7 without a `hosted_exchanger` ends `upstream-error`).

## 4. The code change (one unit, 80-120 lines plus tests)

- `llm-gateway/src/llmgateway/config.py`: `dev_local_source(path)` returns a **`ConfigSource` subclass** (`GatewayWiring.current()` tests `isinstance(..., ConfigSource)`) with `trusted_uids={0, os.getuid()}`. Its `get()` runs **G2** then parses, then **G1**, raising `ConfigError` on any violation.
- **G1, an explicit loopback allow-list, not `is_local`** (on a protected config `is_local` means "listed in the file's own `local_endpoints`" and admits a LAN address). Every provider table and key is allow-listed by name; every `base_url` passes `parse_origin` (canonical `scheme://host:port`), is `http`, and its host passes `_is_loopback_literal` (`config.py`, a strict helper to expose or reuse); every `local_endpoints` entry is loopback, else refused; no `key_ref`, `pinned_models`, `anthropic` kind, `[holder]`, `holder_socket`/`holder_uid`, `[[run_bounds]]`. Walk every provider and every chain location (`chain`, `local_chain`, each `[[scope_overrides]]` chain, string and mapping steps) by reusing `cpg/ccg/gateway/startup.py:call_site_providers`; a step naming an unknown provider is refused. Refused, never ignored.
- **G2, on every `get()`** (not only when wiring is built): `os.stat` of `/etc/llmgateway/gateway.toml` and `/etc/llmgateway/ccg/system.yaml`; anything other than `ENOENT` (including `EACCES`) refuses. The message tells the human to remove the opt-in from profile files and MCP env blocks; it does not name the variable as the way past.
- `cpg/ccg/front/interpret.py`: `default_wiring` builds the dev wiring when `CCG_GATEWAY_DEV_LOCAL` is exactly `1` (path `~/.config/llmgateway/gateway.toml`, `LLMGATEWAY_CONFIG` overriding) with `ManifestMarkers`/`InstalledManifest` given `trusted_uids={0, os.getuid()}` and the checkout manifest path; emits the banner and the answer notice. `ModelRun._config` catches the `ConfigError` from `get()` and raises `ModelError` with the reason in `detail`.
- `cpg/tests/conftest.py`: an autouse fixture `monkeypatch.delenv("CCG_GATEWAY_DEV_LOCAL", raising=False)`.
- **G3** (already structural, assert only): the holder and service read only the root config, env ignored, uid `{0}` (`config.resolve_path(library=False)`). **G4** restated: ccg uses `BrokerTransport`; only `DirectTransport` raises `HostedFromCallerProcess` (`transport.py`), so that is not ccg's guard. The test asserts the broker path: a broker with no holder answers a hosted request `upstream-error`, and `--key-holder-socket` still requires `--require-owner-protected` (uid `{0}`).

Tests (red to green): variable unset leaves every current refusal (user-owned file refused); set, a loopback `lmstudio` chain works through a broker double; a probe over the G1 axes (hosted URL, LAN `local_endpoints`, `key_ref`, non-canonical URL, unknown key, bad provider in `chain`, `local_chain`, an override, a mapping step) is refused; **mutation check:** swapping the helper for `is_local`, or dropping any walked location, fails a test; G2 refuses when either `/etc` file exists and on `EACCES` (anchor/stat seam), re-checked on a second call; group-writable home refuses; banner and notice present; `ModelError.detail` carries the reason; G3 and G4 assertions.

## 5. Upgrade path (a hard guard)

Before any hosted provider or key exists: remove the variable from profile files and MCP env blocks, delete `~/.config/llmgateway/gateway.toml`, do the full runbook (code root, `holder-account`, `owner-files` with a config carrying the hosted provider and `[holder]` ceilings, `caller`, holder unit, root `check`, broker restarted with `--key-holder-socket`), re-verify with the tier-2 suite (`-m deploy`) including AC-5 and the Docker-group decision (runbook step 0), then the live smoke (step 13). Enforced by: a key needs the holder, which reads only the root config (G3); the dev config cannot name a hosted step (G1); dev mode refuses to run once either root file exists (G2); hosted fails closed without a holder (G4). AC-5, FR-8, D14 stay open, recorded not applicable, not passed.

## 6. Decisions and open items

| # | Item | Default |
|---|---|---|
| 1 | Dev mode (C) now, or B | C |
| 2 | Opt-in by shell variable (an agent in your shell could set it; accepted as the residual, stated in the banner) | variable |
| 3 | Dev manifest = checkout `system.yaml` (tamper-resistance lost in dev) | accept |
| 4 | Separate docs unit, under any option: fix `RUNBOOK.md` step 3's base `gateway.toml` (no `ccg_interpret`/`ccg_summarize` call sites, so `startup.check` fails even after the full runbook) | do |
| 5 | Open: does dev mode unblock the `run --real` free-prose steps and the AC-24 rig? From the code and `cpg/README.md`: `run --real` is blocked because the offline component image does not carry the gateway, not because of the owner check, so dev mode alone does not unblock it; the AC-24 harness (`cpg/eval/tools/ac24_smoke.py`) runs on the host through `ModelRun`, so dev mode plausibly unblocks it, but whether a user-editable config is acceptable for a pre-registered held-out run is unverified and is the owner's call | record in `docs/BACKLOG.md` C-1001 |
