# llm-gateway

Common LLM gateway: library core, key-holding process, service and client. Design:
`docs/plans/llm-gateway.md` (repo root); requirements: `docs/requirements/llm-gateway.md`;
delivery ledger: `docs/plans/llm-gateway-coordination.md`. Live spec, of the simple key mode only:
`docs/DESIGN.md` (here).

- **Built (D1-D13, in `src/llmgateway/`):** types; ownercheck, config, failures; records, policy;
  engine, transport, providers (lmstudio, ollama, openai_compat, anthropic); load; key holder,
  ledger, framing, `deploy/install.sh`; service, single-file client, `HolderTransport`. The
  ccg side is in `cpg/`: `cpg/ccg/gateway/` (`BrokerTransport`, start-up check), the interpreter's
  calls through it (`cpg/ccg/front/interpret.py`), the broker's holder forward
  (`cpg/ccg/broker/holderclient.py`, `server.py`) and the cross-component suites
  (`cpg/tests/test_gateway_suite_fr*.py`).
- **Simple key mode (`GAL-F0079`, plan `docs/plans/simple-hosted-key.md`) is built for hosted
  model-bench runs and for ccg's plain-language questions;** the owner's steps are in `README.md`,
  "Simple key mode". `simplekey.py` (key rules, transport, client, spending record), `spend.py`,
  `simplekey_cli.py` (owner commands), `bin/simple-key`, `bin/spend`, `guard/hosted_guard.py`.
  What bites:
  - **Of the mode's commands an agent runs only `simple-key check` and `bin/spend`** (a hosted
    model-bench run: `model-bench/AGENTS.md`). `setup`, `key`, `guard`, `limit` and
    `apply-ccg` are the owner's, with every option; never run them on the real home.
  - **No hosted call is sent without `limits.json`** (`docs/plans/simple-hosted-key2.md` §3.1,
    §3.2). A test that sends needs one in its home (`save_limits`, `limited` in
    `tests/simple_key_env.py`); a child process must also patch `pwd.getpwuid` to that home.
  - **`setup` and `apply-ccg` read `cpg/ccg/system.yaml` and `cpg/ccg/gateway/gateway.simple.toml` in
    this checkout.** With one missing, or a manifest not in the plain form (its head comment), `apply-ccg`
    refuses; `setup` still does the guard and the test key, leaves ccg's settings as they are, gives
    the reason in its last line and exits 1. Neither notices that `cpg/.venv` lacks `llmgateway`.
  - **Both may restart the account's real broker (`cpg/infra/ccg-broker.sh`), so a test replaces
    `simplekey_cli._CPG`.** `tests/conftest.py` points it at nothing; a test that needs ccg's part uses
    a copy with `FakeBroker` (`tests/simplekey_harness.py`). In another suite or a child process nothing
    does this for you.
  - **The installed guard is the one of the last commit**, never the working copy. A change to
    `guard/hosted_guard.py` counts only once it is committed and the owner has run `simple-key setup`.
    Before the commit `simple-key check` only warns; from the commit until that `setup` it reports a
    fault, and no new key can be saved. The guard is one file and imports nothing from here.
  - **`tests/private_dir_block.py` fails any test that opens the real `~/.config/llmgateway`.** It does
    not reach child processes: a launcher calls `install_in_child()` itself (`simplekey_launcher.py`,
    `guard_launcher.py`). model-bench's suite uses the same file by path.
  - **`tests/simple_key_cases.json` is written by hand for two implementations:** `simplekey.py` here
    and `cpg/ccg/broker/simplekey.py`, which must not import `llmgateway`. A change of a key, price or
    record rule starts there, and both suites have to pass.
  - **Two proofs run by hand** (`tests/proof/`). `broken_guard_proof.py` starts real `claude -p`
    sessions, which use the account's quota: repeat it when the hook entries change or `check` warns
    about a new Claude Code version, then update `CLAUDE_PROVEN`. `shell_comparison_run.py --seed <n>`
    compares the guard with real bash: run it after a change to how the guard reads commands.
- **Parked by the stakeholder; start none of it:** the root-owned install and its tier-2 run (D14,
  needs a human `sudo`), that install's live hosted proof, the falkor-chat and decision-models
  adoptions, the usage reports, and the gateway feature's close.
- **Not supported:** embeddings (refused at first delivery), `tools` on an Anthropic provider without
  `wire_profile = "haiku-5-5"` (the call fails naming them), grammar passthrough
  (`Request.response_format` is JSON-schema or `json_object` only; FR-18 names a grammar field).
- **Run tests with `llm-gateway/` as the working directory:**
  `../model-bench/.venv/bin/pytest -q -p no:cacheprovider` (or `.venv/bin/pytest` after
  `setup.sh`); from the repo root pytest picks the monorepo `rootdir`. `live` and `deploy` are
  deselected by default. Stdlib only, Python 3.12, `src/` layout.
- **The whole suite can take over half an hour when other sessions run tests too**; the guard and
  `simple-key` tests take most of it. Run the files you touch first. Give each run its own short
  `--basetemp` and delete it afterwards: parallel runs delete each other's folders, and with a long
  path the holder's socket cannot be created.
- **The client is byte-copied** by components that cannot import outside their folder
  (`src/llmgateway/client.py`); `tests/test_client.py` pins its sha256 (`0d1424d2...`) and its
  imports. Change it deliberately and tell every copy's owner.
- `Request` has no model or provider field and refuses unknown fields; keep it so (owner
  configuration chooses both). `run_id` is validated against the record alphabet.
- **Configuration is owner-protected and re-read per call.** A file failing the check collapses
  to loopback-only local providers. `provider_is_hosted` (config) is the one definition of
  hosted: a `key_ref`, a non-local kind or a non-local origin make a provider hosted.
- **Records are advisory and metadata-only:** prompt/response text only when every resolved scope
  opts in. Floats are value-identical on the wire, not text-identical (`1e-7` goes out `1e-07`).
- **Deploy needs a human `sudo`.** The holder and service run only from the root-owned code root
  `/opt/llmgateway`, never from this checkout; implementers never run `sudo`/`install.sh`.
