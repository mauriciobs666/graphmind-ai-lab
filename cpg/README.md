# cpg — Code Property Graph and the connected code graph (C-1001)

`cpg/` holds two things:

- **Durable CPG reload artifacts** for the Joern-built `cpg_<component>` graphs, in
  `.cpg-artifacts/` (gitignored, local only). The `cypher` MCP server that queries them is the
  top-level `cypher-mcp/`, not this directory.
- **The `ccg` Python package** (C-1001, the connected code graph): ids, bundle
  schema and validators, then the P1 pipeline: extractors, pack runtime, linker, assembler, store loader, refresh, the
  answer engine and renderers, the egress broker and its offline sandbox, and four clients (MCP, CLI, plain-language
  front, raw read-only query) over a dedicated `ccg-falkordb` store. It answers impact, depends-on, tests-for-change and test-map questions; per-AC
  status and what is open: `docs/test-reports/connected-code-graph-p1-closure-report.md`, `docs/BACKLOG.md` C-1001.
  Evaluation harnesses, fixtures and the frozen P0 spikes sit beside it (Layout).

## Setup

CPython 3.12, no other version: the Joern normalizer refuses the rest (`require_runtime`,
`extractors/joern/normalize/core.py`). The venv lives at `cpg/.venv`, which the repo-root `.venv` rule ignores.

If the system has no `python3.12`, use a python-build-standalone release (github.com/astral-sh/python-build-standalone,
`cpython-3.12.*-x86_64-unknown-linux-gnu-install_only.tar.gz`): check it against the release's `SHA256SUMS`, unpack its
`python/` folder as `~/.local/share/cpython-<version>` (no `sudo`, nothing on `PATH`), and write
`~/.local/share/cpython-<version>/bin/python3.12` for `python3.12` below. The venv needs that folder to stay where it is.

```bash
cd cpg
python3.12 -m venv .venv
.venv/bin/pip install -e '.[dev]'          # default suite
.venv/bin/pip install -e '.[dev,live]'     # + falkordb-py, for live tests and store spikes
.venv/bin/pip install -e '.[dev,spike]'    # + py-tree-sitter and ten grammars, frontend-fitness spike
.venv/bin/pip install -e '.[dev,live,spike,extract,engine]'   # + P1 extractors and engine
.venv/bin/pip install -e '.[dev,broker]'        # the egress broker needs only the `dev` pins
.venv/bin/pip install -e ../llm-gateway         # plain-language questions (section below); not in the extras, repeat it for a new venv
```

Every dependency is declared once in `pyproject.toml`'s extras, at exact pins, by each phase's one
intake step (P0 plan §5.2; P1-01, `docs/plans/connected-code-graph-p1.md` D8); P1-03 and P1-29 each edit it
once more (D8). A step that finds a dependency missing stops and asks `teco`.

| Extra | Contents | Used by |
|---|---|---|
| `dev` | `pytest`, `jsonschema`, `pyyaml` | the default suite, and bundle, pack and manifest validation |
| `live` | `falkordb` 1.6.x (V17), `redis` | `live` tests; store spikes S13, S17, S20–S22 |
| `spike` | `tree-sitter` + grammars `python`, `typescript`/`tsx`, `javascript`, `java`, `kotlin`, `c_sharp`, `go`, `c`, `cpp` | S25–S27 frontend fitness (`docs/plans/connected-code-graph-p0-ml.md` §5.2, §11 N6) |
| `extract` | `tree-sitter` + `tree-sitter-bash` | P1 shell extractor (`docs/plans/connected-code-graph-p1-extraction.md` P1-10) |
| `engine` | `mcp` 1.28.1 (the SDK `cypher-mcp/` runs) | the `ccg` MCP server (`clients/mcp/server.py`) |
| `broker` | `jsonschema`, `pyyaml` (the `dev` pins verbatim) | P1 egress broker (`ccg/broker/`): manifests load through `load_manifest`, records validate against `egress-audit-v1.schema.json` |

## Tests

Always run with `cpg/` as the working directory. From the repo root, pytest picks the monorepo
as `rootdir` and ignores this `testpaths`.

```bash
cd cpg
.venv/bin/python -m pytest                                    # default: -m "not live"

export CCG_CONFIG_DIR=<scratch dir> CCG_FALKORDB_PORT=<free port>
infra/ccg-falkordb.sh --throwaway up
CCG_REQUIRE_LIVE=1 .venv/bin/python -m pytest -m live         # without CCG_REQUIRE_LIVE a missing store is a skip
infra/ccg-falkordb.sh --throwaway down
```

Two markers are registered in `pyproject.toml`:

- `live`: needs Docker, a throwaway store or Joern. **Deselected by default** (`addopts` carries
  `-m "not live"`); a command-line `-m` overrides it.
- `slice`: an equivalence or conformance gate whose oracle is the frozen `spikes/vertical-slice/` code or the gitignored
  `.ccg-work/` artifacts. Selected by default; a skip because the oracle artifact is absent is reported **unrun, never
  green** (`docs/plans/connected-code-graph-p1.md` D9). Run only these with `-m slice`.

The live tier stands up its own throwaway stores (`infra/ccg-falkordb.sh --throwaway`), never `falkordb-dev` or the
`ccg-falkordb` the MCP server reads.

## Layout

| Path | What |
|---|---|
| `pyproject.toml` | packages `ccg*`, `extractors*`, `clients*`; pytest `testpaths=["tests"]`; markers `live`, `slice` |
| `ccg/ids.py` | canonical tuple → 32-hex id: the one place hashing is defined (bundle spec §3.1–§3.2) |
| `ccg/bundle.py` | bundle JSONL read, validate and write with deterministic order; the reference validator, and the one implementation of the BS2 gates (bundle spec §2, §5, §8 as amended by BS2); `parse_bind_url` and the `bindParts` rules V1–V6 (spec5 §9); `HOST_LANGS` (the one definition) and rule S6a (`-bundle-spec6.md`: an empty `sandboxAuditIds`, valid only for a host-extractor unit, needs every `file.lang` equal to the unit's) |
| `ccg/valuehash.py` | `entry_hmac(key, domain, value)`: the keyed, domain-separated hash of `-bundle-spec5.md` §2 (conformance: §9.1); computes only, never reads a key; the `bindParts` tags, `host_kind`, `bind_parts`, `bind_parts_usable`, `mount_prefix_hmac` |
| `extractors/common/writer_rules.py` | the writer done-condition (P1-07, F-10), the only place an extractor decides W2, W3, W4, the `launchFact` argv through `gate_argv` (SA-1; the one allow-listed exception is `mcp_exec_launch_path`, P1-11b) and `valueHash`/`defaultHash` (an AST tripwire plus the `audit_records` backstop); and `bindParts` (only `bind_parts_fields`, gated by `bind_parts_allowed`; W6/W7 in `bind_value`); tests `tests/test_writer_rules.py`, `tests/test_valuehash.py`, `tests/test_bindparts.py` (spec5 §9 conformance + in-suite mutation pass) |
| `ccg/schemas/bundle-v1.schema.json` | per-record shapes (JSON Schema 2020-12), one `$defs` entry per record type: necessary, not sufficient |
| `ccg/broker/` | the egress broker (P1-29, `docs/plans/connected-code-graph-egress-spec3.md` §2–§5): `policy.py` rule table and mode resolution, `runs.py` tokens, `audit.py` the single writer of `egress.jsonl`, `addr.py` address validation and S6, `structured.py` the upstream exchange, `framing.py`, `server.py` the process, `control.py` behind `infra/ccg-broker.sh`, `codecheck.py` the pause on uncommitted broker code, `simplekey.py` hosted calls with the saved key, `client.py` `BrokerClient` (the only module another component imports) |
| `sandbox/ac8/` — harness | the AC-8 part 1 harness (`docs/plans/connected-code-graph-egress-spec3.md` §8, `-egress-spec4.md`; real-run record `docs/test-reports/connected-code-graph-p1-ac8-real-report.md`): `run.sh` (`detector-control`, `pre-e`, `run`, `verify`) builds a scenario network with **no route out**, a logging detector, the broker under `strace`, the components and the §7.3 escape probes; `window.py` is the zero-`conn` verdict, `assertions.py` rows 8.1-8.16 and P-a..P-i (exit 0/1/3: `pass`/`fail`, `vacuous`, `unrun`), `controls.py` the in-run controls. |
| `sandbox/ac8/` — real run | **`run.sh run --real`** (exit 0 is the acceptance) uses a real store and component image. **Its free-prose steps (`cli-ask-prose`, `cli-ask-prose-test-map`, `mcp-session`) are recorded blocked and not run: they go through the model gateway, which the offline component image does not carry, so the run ends `incomplete` (exit 3), never `pass`, until that image carries the gateway and a configuration (open item, `docs/BACKLOG.md` C-1001)**; `build_witness.py --preview` adds the P3 preview witness (P-i). It does not show the host-side refresh load/swap. Everything it creates is `ccg-ac8-<id>-*`, removed by exact name. Tests: `tests/test_ac8_*.py`, `sandbox/tests/test_ac8.sh` (live), mutants `sandbox/tests/mutants_ac8.{py,sh}` |
| `ccg/schemas/egress-audit-v1.schema.json` | the broker's `policy`, `decision` and `close` records, closed enums, P1 values only |
| `tests/` | durable-code tests |
| `infra/` | `ccg-falkordb.sh`, the dedicated FalkorDB instance (`infra/README.md`), `ccg-broker.sh` ("Egress broker" below), and `toolchain/` |
| `.ccg-work/` | scratch for corpora, bundles and exports (gitignored) |
| `ccg/atrest.py` | bundle-at-rest and key custody: `infra/README.md` § "Bundle-at-rest", which replaces `docs/plans/connected-code-graph-bundle-spec3.md` §13 F-1's default; `sweep_stale_tmp(system, older_than_s=3600)` removes only `.<unit>.<build>.bundle.jsonl.<8 or 16 hex>.tmp` regular files older than the threshold from that system's bundle directory (descriptor-relative, no link followed; `write_private` draws 8 hex digits, `bundle.write_bundle` 16); the same sweep and `prune_orphans` cover the per-unit state record `<unit>.state.json` (`write_unit_state`/`read_unit_state`/`clear_unit_state`: four closed value-free fields, 0600, atomic) |
| `ccg/sysname.py` | the one module that forms system names, store keys and per-system ACL users (`docs/plans/connected-code-graph-p1-graph.md` §7); `tests/test_sysname.py` |
| `ccg/manifest.py`, `ccg/units.py` — manifest and units | system manifest loader (egress section checks S1-S5, `canonical_endpoint`) and unit discovery; `ccg/system.yaml` is this repository's manifest (`promptBearingMarkdown` = the census scope of `eval/eval-manifest.yaml`, equality tested), `fixtures/system1/system.yaml` the fixture system's; schemas `ccg/schemas/system-manifest-v1.schema.json`, `egress-v1.schema.json` (`docs/plans/connected-code-graph-egress-spec3.md` §4.2). |
| `ccg/manifest.py`, `ccg/units.py` — golden | The unit golden `tests/golden/system-units.json` is regenerated with `.venv/bin/python -m ccg.units --golden`; `discover_units(..., commit=)` lists the commit's tree through `ccg.gitsafe`, so a staged or work-tree-deleted path never makes a unit |
| `ccg/gitsafe.py` | the one way to run `git` against a repository under analysis (spec6 security review m3): `git(repo, *args, paths=, timeout=, max_output=)`, `command()` and `environment()` for a streaming caller. It strips `GIT_*` and host configuration, overrides the command-running settings, uses no shell, enforces a timeout, a stdout cap and a read-only subcommand allowlist, and refuses (`UnsafeRepository`) a repository with a `.git` file/symlink, `commondir`, alternates or grafts. `units._git_files`, `blame.git` (so `build.py`) and `extractors/joern/run.py` use it; a new git call goes through it (`tests/test_gitsafe.py`, which also guards that no module runs bare `git`) |
| `extractors/joern/` — staging | Joern raw-fact extraction: `run.py` stages a unit (the commit's own tree through `git ls-tree`/`git cat-file`, never `git archive`, minus every descendant same-language unit root), then parse, content check, astgen (javascript) and `extract.sc`, each through `sandbox/offline-run.sh --mode offline`, and returns the raw-facts path and `sandboxAuditIds`; it writes no bundle. |
| `extractors/joern/` — standalone and tests | Standalone: `.venv/bin/python -m extractors.joern.run --root <rootPath> --language python\|javascript --commit <sha> --work <dir below .ccg-work/>` (`refresh` discovers units itself). Tests: `tests/test_joern_run.py`; the equivalence to the slice, `tests/slice/` (`-m slice`, skips when the gitignored oracle is absent). Detail: `extractors/joern/README.md` |
| `extractors/joern/normalize/` — normalizer files | Facts-to-bundle normalizer, ported from the slice's `normalize.py` and equal to its stored bundles through named deltas (`tests/slice/test_normalize_equivalence.py`): `core.py`, `python.py`, `javascript.py`, `blame.py` (`git blame` outside the sandbox; shallow clone refused) and `assemble_bundle.py` (`build_bundle(unit, raw, repo, commit, *, system, root, build)` writes only through `ccg.atrest.write_bundle`). |
| `extractors/joern/normalize/` — what bites | What bites: a Joern name link is never `confirmed` (the dropped targets go to `report["nameLinked"]`); a non-UTF-8 source file fails its unit with `SourceRefused`; **JSX tags are `possible` call sites**; `Symbol.changeCount` (P3 C5a) is a lower bound over `blame.CHANGE_WINDOW_DAYS` (90). `NORMALIZER_VERSION` 0.8: an older bundle lacks the JSX references until `refresh` rebuilds it. Tests: `tests/test_normalize_*.py`, `tests/test_fstring_constants.py`; every delta: `extractors/joern/README.md` |
| `extractors/indexers/` — scip.py | Indexer adoption (P1-15, code part; the corpus measurement and the `ccg-p1-indexer-v1` record are not built): `scip.py` parses a SCIP index (stdlib protobuf decoder, hostile-input bounds) to `(file, line, col) -> targets` |
| `extractors/indexers/` — run.py | `run.py` runs one indexer at a time through `sandbox/offline-run.sh --backend container --mode offline --frontend scip-typescript\|scip-python` (never `joern`) in its own staged directory with the operator-provisioned dependencies copied in, `CCG_TOOLCHAIN_IMAGE` set to the `indexer` image (`indexer_image_tag()` prints the tag, builds nothing) and an outer wall-clock bound of `SBX_INDEXER_WALL_S` + 90 s (exit 124 raises `RunnerTimeout`); absent dependencies return `Degraded` (`headers-unavailable`) and run nothing; `load_provisioned(system, unit_id)` finds the operator's directory (see "Indexer dependencies" below). |
| `extractors/indexers/` — tests | Tests: `tests/test_scip_parse.py`, `tests/test_indexers_run.py` (`live` ones use the real runner), golden `tests/data/scip/real_ts.*` |
| `extractors/joern/normalize/merge_scip.py` — merge rule | The SCIP merge rule of `docs/plans/connected-code-graph-p1-ml.md` §2.2: `merge_scip` upgrades or confirms a call site from SCIP's target; on a disagreement the site keeps `possible`/`name-match` with no target and both sides surface through `CALLS_NAME` (`MergeResult.candidates` is a merge-time report, not a bundle input); never drops a candidate; reports SCIP-only calls instead of minting records |
| `extractors/joern/normalize/merge_scip.py` — edge cases | leaves a site on a line with a character above U+FFFF before the callee alone (`astral_skipped`); `name_linked=report["nameLinked"]` adds the Joern targets the normalizer dropped. Tests: `tests/test_scip_merge.py`, `tests/test_scip_merge_name_linked.py` |
| `extractors/shell/` — extraction | Shell extractor (P1-10, `tree-sitter-bash`, extra `extract`): `extract_shell(unit_root, files, *, repo_id, unit_id, history=None, warnings=None)` returns `file`/`symbol`/`param`/`callsite`/`valueSet`/`constant`/`data` records (no header; P1-44's assembly adds it): one `<script>` symbol per file, function symbols, `$1..$N`/`$@` params, a call site per command (`eval`, computed names and `${!n}` are `possible`/`shell-dynamic`), value sets with reaching definitions. |
| `extractors/shell/` — limits | Writes no `configEntry`/`launchFact`; secret-shaped values are withheld; a file is parsed, never run; bounds and the parse-error limit: `extractors/shell/README.md`. Tests: `tests/test_shell_extractor.py`, fixtures `tests/data/shell/` |
| `extractors/markdown/` | Prompt/Markdown extractor: classifies `.md` as `prompt-md` or `doc` by the `promptBearingMarkdown` globs of the manifest path `load_globs(path)` is given (required, no default; production passes the system manifest, the eval manifest is an eval/fixture input; the loader fails on an absent or changed manifest); a `doc` gets a `<document>` symbol only; a `prompt-md` gets mention call sites (`possible`/`prompt-mention`, bare tool names from an optional `known_tools` set), fenced code ignored. Tests: `tests/test_markdown_extractor.py`, fixtures `tests/data/markdown/` |
| `extractors/config/` — schema entries | Config extractor: `schemaEntry` records from `.sql` (P3; the assembler adds `DEFINED_BY`, also for query-site `CREATE INDEX`/`TABLE`, and env `WRITES` by name from Compose, env, Dockerfile and `.mcp.json` entries) |
| `extractors/config/` — config entries | `configEntry`/`launchFact` records from JSON/YAML/TOML/INI/`.env`, Compose, `.mcp.json`, Kiro agents and Dockerfiles (`extract_config`; one derivation row per spec3 §5.17 format in `formats.py`); every writer rule (W1-W4, argv gate, hashes, link-local withholding) comes from `extractors/common/writer_rules`. |
| `extractors/config/` — what bites | What bites: a repo-root `.mcp.json` server launched as `bash`/`sh -c 'exec "$CLAUDE_PROJECT_DIR/<path>"'` emits `command = <path>`, every other `bash -c` string stays redacted; parsers are bounded and never execute anything. Tests: `tests/test_config_extractor.py`, fixtures `tests/data/config/` |
| `packs/graph-clients-shell/` — Cypher from shell | Cypher run from shell (P3 A4a): any command with a `GRAPH.QUERY`/`RO_QUERY`/`PROFILE` argument, the text two arguments after it (`argAfter`, also used by `graph-clients` for Python `execute_command`), wrappers lifted to their callers; Python heredoc `query`/`ro_query` calls arrive in the same shape. |
| `packs/graph-clients-shell/` — sweeps | `tests/test_expected_scripts.py` holds every script of the repository to a site or an entry in `tests/data/query_script_exceptions.yaml`; `tests/test_query_sweep.py` is the same sweep for Python call sites over a build's stored bundles against `tests/data/query_site_exceptions.yaml` (its `LIMIT_PATTERNS` hold the unread shapes). |
| `packs/graph-clients-shell/` — gate build | For a gate build: `cd cpg && CCG_SWEEP_BUNDLES=.ccg-work/bundles/<system> .venv/bin/python -m pytest tests/test_query_sweep.py -p no:cacheprovider`; without the variable that test is skipped as UNRUN. Tests: `tests/test_shell_queries.py` |
| `packs/python-env/` | the environment names Python reads (P3 A4a): `os.getenv`, `os.environ.get`/`pop`/`setdefault`/`[...]` as `READS env:<NAME>` (kind `env_var`, names only, never values), a name followed through helpers to their callers, an unreadable one on `env:unresolved`; the mapping is told by the call's `externalTarget`, the subscript call sites come from `extract.sc` (`extractors/joern/README.md`). Not read: `"X" in os.environ`, a mapping passed in as a parameter. Tests: `tests/test_env_reads.py` |
| `packs/test-frameworks/` — test facts | the test map's test facts (P3 C1, C2b): TS/JS tests (an anonymous callback only when passed directly to a test call, so an inner callback of an e2e body carries no `testKind`), pytest `test*` functions, shell `test*.sh`; kind `e2e` by directory or marker, `integration` by marker, else `unit`. |
| `packs/test-frameworks/` — assembler | The assembler writes `testKind` on the `Symbol` (a unit test whose static `CALLS` reach crosses a `Link` becomes `integration`) and wires pytest fixtures by parameter name; the pack also carries the `TestClient` HTTP consumer lifting. |
| `packs/test-frameworks/` — predicates and tests | The exact predicates, the lost forms and the not-read cases are in the `pack.yaml` comment (the one home). The `Test` label is not loaded (only `testKind`). Tests: `tests/test_pack_test_frameworks.py`, `tests/test_assemble_tests.py`, live `tests/test_ts_tests_staging.py` (`CCG_TSTESTS_LIVE=1`) |
| `importers/coveragepy/` — read_run | the runtime half of the test map (P3 C3): `read_run(report, sidecar, repo_id=, fmt=)` reads a coverage.py JSON report written with `show_contexts` (`pytest --cov-context=test`, then `coverage json --show-contexts`) plus a sidecar `{repoId, commit, collectedAt, tool, measuredRoots}` into a `Run`; `measuredRoots` is a required non-empty list of distinct repository-relative directories (a malformed one, or one with no report file under it, is `coverage-sidecar-invalid`). |
| `importers/coveragepy/` — manifest key | A repository names its runs with the manifest key `coverage`: one `{report, sidecar, format?}` mapping or a list, one per measured component (`format` only `coveragepy-json`). The assembler writes a `CoverageRun` node (`merged` when its commit is the built commit, else `stale`: listed, no edges) and, for a merged run, `Test -RAN-> Symbol`. |
| `importers/coveragepy/` — live checkout | Files are read from the **live checkout**, also for a preview, and a missing or invalid file stops the call at once (`CoverageInputError`), so they must exist before `ccg preview`. Any commit makes a run stale in this monorepo: produce coverage at the commit you then refresh |
| `importers/coveragepy/run_coverage.sh` — outputs and options | runs the llm-gateway, model-bench and falkor-chat/server suites one at a time under `coverage.py --cov-context=test` and writes, per component, `coverage.json` and `sidecar.json` under `--out` (default `cpg/.ccg-work/coverage`, gitignored); `--work` (default `${TMPDIR:-/tmp}/ccg-coverage`, must be outside the repo) holds the venvs, logs and `coveragerc`. |
| `importers/coveragepy/run_coverage.sh` — manifest list | The three outputs are one manifest `coverage:` list (in the script header). A run is valid only at the commit it measured. |
| `importers/coveragepy/run_coverage.sh` — child processes | Python children a test starts are measured too and attributed to the launching test (`--children off` turns that off, `--pytest-args "..."` narrows the run); the sidecar gains `processes`, `fixtures` and, when known, `stateCoupled`, and `<out>/<name>/facts.json` carries `stateCoupledTests`; `CCG_CHILD_WAIT` (10 s) and `CCG_WORK_LIMIT_BYTES` (2 GB) tune the wait and the size failure |
| `importers/coveragepy/ccg_statecoupled.py` | the declared state-coupled test predicate P (pure, stdlib `ast`; `docs/plans/connected-code-graph-p3-tests-recall-state-coupled.md` 2.1): `state_coupled(module_source)` returns the `(class or None, function)` pairs of the test functions that read module state another function mutates or read the source text of the code they judge; `scan_source` adds each test's clause. The coverage plugin runs it once per test module at collection; expected output on the three measured components: `tests/fixtures/statecoupled/appendix.txt` |
| `packs/shell-mcp-call/` | Shell consumer of an MCP tool: `mcp-call <tool>` and the unquoted `eval mcp-call <tool>` as `CONSUMES mcp_tool` (`call`, `eval-call` rules; a literal tool is `confirmed/key-match`, an unknown one `possible/runtime-built`); a file-only pack scoped by `callKind: command`, not in the rule-pack spec; `negatives.yaml` maps each rule to named shell snippets run through the real extractor; known limits (a leading flag is taken as the tool, prefix wrappers under-matched) are pinned by tests. Tests: `tests/test_pack_shell_mcp_call.py` |
| `packs/python-http-client/` — verbs | Python HTTP consumer: `requests`/`httpx` verbs `get\|post\|put\|patch\|delete`, `urllib.request.Request`/`urlopen` as `CONSUMES http` through `ownSite` liftings, each with `wrapperSite` (a wrapper whose own template names a resource is the consumer, its callers are not). |
| `packs/python-http-client/` — seeds | Each verb has an untyped `unresolved` seed and a **typed** `external` seed with the exact `externalTarget` `requests.py:<module>.<verb>` / `httpx.py:<module>.<verb>` (never a glob), gated by the file importing `requests` or `httpx`. |
| `packs/python-http-client/` — live status | The `requests.py` shape is observed on the fixture build only; **`httpx.py:<module>.<verb>` is assumed, pinned by synthetic rows, untested live**. The live guard is `tests/test_fixtures.py::test_p1_51a_*` (`-m live`). Tests: `tests/test_pack_python_http_client.py`, `tests/test_packrt_wrapper_site.py` |
| `packs/ts-mcp-client/` | TypeScript MCP-client consumer: `client.callTool({ name })` as `CONSUMES mcp_tool` through the `ts-call-tool` lifting (seed: the SDK's own `callTool`, `unresolved`, argument `a0.name`, gated by the file importing `@modelcontextprotocol/sdk/**`; the lifted role is spelled `url` because that is the only name the schema carries, it holds the tool name). Its `urlBindings` read `new URL(...)` with `scope: unit`. Known limits pinned by tests: any other literal `URL` in the unit adds an alternative to every `mcp_tool` consumer of the unit; a bare `@modelcontextprotocol/sdk` import (no subpath) is not the gate. Tests: `tests/test_pack_ts_mcp_client.py` |
| `extractors/common/errors.py` | the one `SourceRefused` every extractor raises (re-exported by `normalize.core`); message carries the path only |
| `ccg/packrt/` — key rules | the pack runtime (P1-16, `docs/plans/connected-code-graph-p1-linking.md`): `run_packs(bundles, packs) -> PackFacts` evaluates the declarative `packs/*/pack.yaml` over unit bundles; no pack-specific code (guarded by `tests/test_packrt_generic.py`); `urlBindings` are the linker's. An `http` consumer key with a `{?}` segment and no literal segment (`GET /{?}`) is keyless `possible`/`runtime-built`; the `fetch` pack's seed is gated to JS/TS source files (a Python `x.fetch(y)` is no Web API call). |
| `ccg/packrt/` — lifted query text | The embedded query text (`graph-clients`, `lift_text`) is lifted to the call that holds it, and an *unresolved* Python call to a method defined once in the caller's own class counts as a caller (`Corpus.name_linked_callers`), so the lifted fact is always `possible`/`name-match`, never `confirmed`. |
| `ccg/packrt/` — tests | Tests: `tests/test_packrt_*.py`, `tests/test_p1_55_*.py`; equivalence to the slice oracle `tests/slice/test_packrt_conformance.py` (`-m slice`; skipped when the gitignored oracle is absent, which is unrun, not green); `CCG_PACKRT_PACKS_FROM_SPEC=1` runs the runtime tests against the spec's pack blocks |
| `ccg/linker/` — matchers | the linker (P1-17, `docs/plans/connected-code-graph-p1-linking.md`): `matchers.py` (`exact`, `path-template`, `glob`/`prefix`/`regex` and pattern `keyForm`s over `keyNorm` strings that are never re-normalized; a regex-key guard refuses by default a pattern that could blow up, with a text cap of 256 characters and an 800-pair budget per link run) |
| `ccg/linker/` — link.py | `link.py` (`link(facts, bundles, *, packs=(), bindings=None) -> Links`: one `Link` per (provider, consumer symbol) keyed by the provider's `keyNorm`, per-site `Via` status and reason by the O-9 rule) and |
| `ccg/linker/` — bind.py | `bind.py` (`Binder`, the `Bindings` provider: URL, env/Compose and launch binding over `bindParts` under the system key; lexical only; link-local/metadata hosts never bindable; a mention binds only through an `.mcp.json` of its own repository). |
| `ccg/linker/` — tests | Tests: `tests/test_linker_{matchers,link,bind,bind_launch,bind_real_shapes}.py`, `tests/slice/test_linker_conformance.py` (`slice`-marked; its 8200 real-output row is a strict `xfail`). Thresholds and binder rules: the module docstrings |
| `ccg/assemble/` — build_rows | the assembler (P1-18, `docs/plans/connected-code-graph-p1-linking.md`; contract `docs/plans/connected-code-graph-p1-graph.md`): `build_rows(bundles, links, facts, system=..., packs=...) -> GraphRows` turns stored bundles, the linker's `Links` and the pack runtime's `PackFacts` into node and edge rows and the `:Snapshot` row (`snapshot.py`: `bundleHash`, `codeHash`, `packSetHash`, `manifestHash`). |
| `ccg/assemble/` — rows only | **Rows only: it writes to no database** (the loader does). It refuses a bundle the audit check, the version rule or the header schema rejects (`BundleRefused`, a value-free code of `FAIL_REASONS`), a broken `Link` and a provider that is not a `Symbol`; inputs are `bundle.read_bundle` output (record bodies are not re-checked: a malformed one raises a raw `KeyError`) |
| `ccg/assemble/` — unattested units | `GraphRows.unattested_units` lists the host-extractor units (a report field, not a graph row); `Unit.flowAvailable` comes only from `ccg/registry/flow-availability.yaml`. |
| `ccg/assemble/` — tests | Tests: `tests/test_assemble_rows.py`; equivalence to the slice `tests/slice/test_assemble_equivalence.py` (`-m slice`, skips when the gitignored bundles are absent: unrun, not green) |
| `ccg/sandbox_audit.py` | `check_sandbox_ids(header, audit_dir) -> list[str]` (`[]` means valid, never attested; an empty `sandboxAuditIds` is valid for a `HOST_LANGS` unit in `offline` mode) and `attestation(header, audit_dir)` (`sandboxed` / `host-unattested` / `invalid`) (`docs/plans/connected-code-graph-egress-spec3.md` §5.3-§5.4): exactly one schema-valid, `refused: false`, exit-0, `offline` record per `sandboxAuditIds` entry in the runner's `sandbox.jsonl`; no broker dependency. Exit 124 is refused either way (the error compares `durationMs` with the 1800 s cap) |
| `ccg/store/` — ddl | the store (P1-19; contract `docs/plans/connected-code-graph-p1-graph.md` §4, §7): `ddl_v1.cypher` (22 indexes before the load, 14 `UNIQUE` constraints after) |
| `ccg/store/` — loader.py | `loader.py` (`load(store, rows, system, report)` loads the empty `ccg_<s>__build_<id>`, `:Snapshot` last; owns build keys only; edges are `CREATE`d, never `MERGE`d) |
| `ccg/store/` — swap.py | `swap.py` (`swap(build_conn, verdict_conn, system, build_id)`: the lock, `RENAME build live`, stamp check) and |
| `ccg/store/` — acl.py | `acl.py` (`create_users(admin, system)` makes the four `ccg_<role>_<s>` users; **a second call rotates the passwords** and drops any hand-added grant; secrets go only through `ccg.atrest.write_acl`). |
| `ccg/store/` — ready.py | `python -I -m ccg.store.ready`: ccg can read its store, one line per known system (`system=<name> graph=present`, `empty` or `unknown reason=…`; exit 0/1/2). It makes the ACL users itself, and only when the store refuses the engine password or the credentials file is missing. A store on another port needs its own `CCG_CREDENTIALS_DIR`, or no users are made. `--check` only reads: where users would be made it answers `store-auth`. Tests: `tests/test_store_ready.py`, `-m live` `tests/test_store_ready_live.py` (restarts its throwaway) |
| `ccg/projects.py` | which system a directory belongs to, the one lookup: `python -I -m ccg.projects --for DIR` (exit 0 and `system=… manifest=… root=…`, TAB-separated; `none` and exit 3) or `--all`. A second repository is added in its `sources()` only. Tests: `tests/test_projects.py` |
| `ccg/store/` — refusals | The loader refuses any indexed string over 4,096 UTF-8 bytes or edged with ASCII whitespace (`claude/graph-dba/falkordb-quirks.md`). |
| `ccg/store/` — tests | Tests: `tests/test_loader_unit.py`, `tests/test_loader_swap_unit.py`, `tests/test_acl_unit.py`, and `-m live` `tests/test_{loader,acl}_live.py`, `tests/test_fuzz_idhash_live.py` against a **throwaway** instance only (`CCG_FALKORDB_PORT` + a scratch `CCG_CONFIG_DIR`); a gate runs `CCG_REQUIRE_LIVE=1 pytest -m live tests/test_loader_live.py` and asserts `0 skipped`, because without the switch a missing instance skips and exits 0 |
| `ccg/staleness.py` | the closed `FAIL_REASONS` of `Unit.failReason` (`docs/plans/connected-code-graph-p1-graph.md` §1 G4); `unit_staleness(unit, head, repo=, mode="files"\|"commits")` compares a unit's built commit with the **local** clone's head (files changed under the unit root, or commits behind; no fetch; `HEAD_NOTE` = "head is the local clone's"), `local_head(repo)` reads that head. Tests: `tests/test_staleness.py` |
| `ccg/indexed.py` — predicate | the one predicate for a string the store's index cannot hold (`docs/plans/connected-code-graph-p1-linking.md` P1-18b): `check(value)` -> `None` or a value-free `Unindexable(reason, size, limit)` for text over 4,096 UTF-8 bytes, edged by an ASCII whitespace character, empty, not valid Unicode or not a string (falkordb v4.18.11 does not index it, or trims it on store but not on lookup), plus the one list of indexed properties read from `ccg/store/ddl_v1.cypher` (`BUNDLE_SOURCES`; an unmapped index fails the import). |
| `ccg/indexed.py` — classify_bundle | `classify_bundle` applies it per bundle: a bad value fails ONLY its unit (`bundle:unindexable`); the loader's preflight is the fail-closed backstop. `build_rows` drops an unindexable `ContractPoint.keyNorm` and the `Link` that carries it (`dropped["cp-unindexable"]`, `dropped["link-cp-unindexable"]`); `rows._clean` never alters a string (an identity value is refused or kept exactly). |
| `ccg/indexed.py` — tests | Tests: `tests/test_indexed.py`, and `-m live` `tests/test_indexed_live.py` (a **throwaway** instance only) |
| `ccg/refresh.py` — refresh() | the refresh (P1-20; orchestration layer, see `ccg/build.py`): `refresh(system, scope=None, override=None, *, target=...) -> RefreshReport`; `scope` selects which units are **rebuilt**, the graph always holds every manifest unit (an out-of-scope unit comes from its last good bundle with its carried status in a per-unit state record). |
| `ccg/refresh.py` — stages | Stages: sweep, discover units from each repository's **commit**, `build_units`, resolve, link, `build_rows`, `load`, `swap`. A failed unit keeps its last good bundle as `stale-kept` with one `FAIL_REASONS` code; a unit with none is `not-mapped`. |
| `ccg/refresh.py` — report | The report holds counts, codes, ids and a failed unit's exception class and record type, per-stage wall time, peak RSS and the host's `MemAvailable` low-water mark. Retention runs after the swap; a failure there is counted, never raised. `override` opens one broker `refresh` run first. |
| `ccg/refresh.py` — conftest and tests | `tests/conftest.py` points `CCG_CREDENTIALS_DIR`/`CCG_CONFIG_DIR` at a per-test tmp dir and refuses any write under the real `~/.config/ccg`. Tests: `tests/test_refresh.py`, `tests/test_refresh_{scope,lock}.py`, `tests/test_refresh_live.py` (`-m live`, throwaway only) |
| `ccg/build.py` — header | build dispatch by unit kind (P1-44; orchestration layer: with `ccg/refresh.py`, the only `ccg` modules that may import `extractors`, pinned by `tests/test_linker_bind.py` L1; `docs/plans/connected-code-graph-p1-linking.md`): |
| `ccg/build.py` — build_unit | `build_unit(unit, repo, commit, system, ctx)` picks the extractor (python/javascript -> Joern run + normalizer; shell; config; markdown), writes one bundle through `ccg.atrest` and returns a `BundleResult`; a failure fails that unit alone with one value-free code (`build:shallow-clone`, `extract:timeout`, `extract:failed`, `bundle:invalid`), and for the refresh report the exception's class and record type (`fail_detail`); an unknown kind raises `UnknownUnitKind`, a `commit` that is not a full object id `InvalidCommit`. |
| `ccg/build.py` — bounds | A non-Joern unit validates the paths it selects before writing and is bounded by blob sizes (`MAX_*`; a config blob over 8 MiB is skipped and counted). A host bundle's `sandboxAuditIds` is `[]` (`attestation()` reports it `host-unattested`). Tests: `tests/test_build_dispatch.py`; `tests/test_build_live.py` (opt-in, real runner) |
| `ccg/render/` — renderers | the answer renderers (P1-24, `docs/plans/connected-code-graph-p1-answers.md`): `render_text`/`render_markdown` turn a canonical answer into the grouped text and the Markdown impact report, plus a review's sections (`review_sections`, `review_counts_line`) with deterministic templates; every `DATA_FIELDS` value goes through `answer.fence_data`, the F-4 fields through `answer.mask_identifier` first; minted fields (reason codes, `endpoint`, `lang`, `repoId`, ports) are printed as given, so callers run `answer.validate` before `render_*`. |
| `ccg/render/` — summary_input | `summary_input` is the aggregate-only text a plain-language summary may be built from (it raises `AnswerError` on invalid input). Tests: `tests/test_render.py`; goldens `tests/golden/render/` |
| `ccg/engine/` — reader.py | the answer engine's reader layer and anchors (P1-21, `docs/plans/connected-code-graph-p1-answers.md`; texts `docs/plans/connected-code-graph-p1-graph.md` §5, role §7): `reader.py` `CypherReader(db, system)` / `.for_system(system, host, port)` is the only code that reads the store: `GRAPH.RO_QUERY` as `ccg_engine_<s>`, one query text per name from the closed `QUERIES` table (a name outside it is refused before any call; parameters only) |
| `ccg/engine/` — reply bounds | a reply that fills `RESULTSET_SIZE` raises `ResultTooLarge`, never truncates; `QUERY_TIMEOUT_MS` on every call must not exceed the instance's `TIMEOUT_MAX`. |
| `ccg/engine/` — anchors.py | `anchors.py`: `resolve_location(reader, repo, path, line=None, symbol=None)` (a tie it cannot break is `ambiguous` with `options`, never a pick), `resolve_symbol`, `resolve_symbol_by_name`, `resolve_contract`, `resolve_config` (a launch entry is never an anchor). Everything read is untrusted text carried as data. |
| `ccg/engine/` — tests | Tests: `tests/test_engine_reader.py`, `tests/test_engine_anchors.py`, `-m live` `tests/test_engine_reader*_live.py` (**throwaway** instance only) |
| `ccg/engine/bfs.py`, `ccg/engine/state.py` — walk | the answer engine's walk (`docs/plans/connected-code-graph-p1-answers.md` P1-22; rows `docs/plans/connected-code-graph-graph.md` §6.2 + `-answer-spec2.md` §3.3, §3.5, §4): `bfs.walk(reader, anchor, state, column=, bound=)` is a level-synchronous BFS that **interprets `bfs.ROWS`, a table of 49 `Row` records**, reading only through `Reader.read`. |
| `ccg/engine/bfs.py`, `ccg/engine/state.py` — bounds | The bounded result is everything reachable within the bound (`-answer-spec2.md` §4.1); `config.LEVEL_GUARD` (64, raises `WalkError`) stops every cycle; `config.DEFAULT_DEPTH_BOUND` (2) cuts rows and `Walk.unexplored` counts the cut edges; **the mention bound** (`config.MENTION_BOUND` 1) cuts a `prompt-mention` hop that would arrive past distance 1 (`docs/plans/connected-code-graph-p1-noise-fix.md`). |
| `ccg/engine/bfs.py`, `ccg/engine/state.py` — flow-dependent | **A data chain through a site that reads one name and writes another is `possible`/`flow-dependent`** (`bfs.FLOW_DEPENDENT_RULE`; python flow is unavailable). `bfs.ALGORITHM_VERSIONS` pins each walk version (shipped: 1.5); a row changed without a bump makes `Walk.version()` raise. |
| `ccg/engine/bfs.py`, `ccg/engine/state.py` — not walked | **Not walked in P1, on purpose:** depends-on `BOUND_BY ->` and `CONSUMES ->`, `VIA ->` in `arg(i)` state, and a `Param` `<-` then `CALLS <-`. **The `Ret` summary is context-insensitive.** |
| `ccg/engine/bfs.py`, `ccg/engine/state.py` — tests | Tests: `tests/test_engine_{state,bfs,bfs_rows,bfs_guards,bfs_bound,bfs_pins}.py`, `tests/test_engine_data_walk.py`, `tests/slice/test_engine_equivalence.py`, `-m live` `tests/test_engine_bfs_live.py` (**throwaway** instance only) |
| `ccg/engine/flow.py` — row gate | the flow fallback of the walk (`docs/plans/connected-code-graph-p1-answers.md` P1-23 behaviour (1); `-answer-spec2.md` §5, `-p1-ml.md` §3.5): a `Row` of `bfs.ROWS` carries a `gate` (whose `Unit.flowAvailable` it needs) and a `labelled` bit; `flow.Units` reads each reached unit's flag and language once per walk (an absent or non-boolean flag reads false; a missing `Unit` row or language raises `GraphDataError`). |
| `ccg/engine/flow.py` — flag-false units | In a flag-false unit `DATA`/`CONTROLLED_BY`/`arg(i)` rows are not followed, and only the closed exits of the `function` state (impact `CALLS <-`, `CALLS_NAME <-`, `TO <-`; depends-on `HAS_CALL ->`) are `possible`, `flow-unavailable:<lang>`. |
| `ccg/engine/flow.py` — candidate_table | `candidate_table(name)` returns the row table of a candidate walk for `bfs.walk(table=...)`, an engine argument and never a request field; only the shipped table has an `algorithm.version`. `bfs.candidate_counts(reader, pairs)` returns `None` ("N unknown") for a pair with no row, never `1` or `0`. |
| `ccg/engine/flow.py` — tests | Tests: `tests/test_engine_flow.py`, `-m live` `tests/test_engine_flow_live.py` (**throwaway** instance only) |
| `ccg/engine/group.py` — group_items | grouping, folding and the two questions over the walk's items (`docs/plans/connected-code-graph-p1-answers.md` P1-23c; `-answer-spec.md` §5.1, §5.4, §6; `-p0-ml.md` §8.3): `group_items(items, facts, units, fold_languages)` orders `Walk.items()` by the §6 rule (repository, the unit's `rootPath`, unit, distance, confirmed before possible, path, line, subject id; raw code points, never a locale), distance being the walk's inter-function count, never recomputed. |
| `ccg/engine/group.py` — folding | An item whose own arrival is a `CALLS_NAME`/`resolution-unverified` hop is another candidate of a resolved site; when that unit's language is in `fold_languages` the candidates become one `other-possible-callees` group, else they stay in `items`; a fold moves items and drops none. |
| `ccg/engine/group.py` — folds | `folds(correct, n)` / `fold_languages(measured)` are the only place the precision figure is read (`Fraction(19, 20)`, at least 60 resolved sites), so renderers receive none. |
| `ccg/engine/group.py` — listing | `listing(reader, anchor, question=)` runs the `impact` or `depends-on` column. Tests: `tests/test_engine_group.py` |
| `ccg/engine/staleness.py` — staleness block | the answer's `staleness` block and `stamp` (`docs/plans/connected-code-graph-p1-answers.md` P1-39a; `-answer-spec2.md` §3.5, §4.3; FR-7/7a, AC-9/9b): `unit_entries(reader, ids)` is one `units` read giving each unit's `builtCommit`/`builtAt` and the state refresh recorded (`fresh`; `stale-kept` = last good build + `failedAt` + `reason`; `not-mapped` = `reason` only), `reason` being a value-free `ccg.staleness.FAIL_REASONS` code |
| `ccg/engine/staleness.py` — chain_units | `chain_units(items, facts)` selects the units on the items' chains; `staleness_block(reader, items, facts, extra_units=)` adds the builder's lifted/bound units and refuses a `Unit` hop whose unit is not `not-mapped`; `stamp(reader)` is the `:Snapshot` id with `verdictLogOffset` 0 and no clock. Every value is graph data: malformed ids, commits, times and reasons are refused with static messages (`GraphDataError`). Tests: `tests/test_engine_staleness.py` |
| `ccg/engine/tests_map.py` — test answers | the two test use cases (P3 C5b, `docs/plans/connected-code-graph-p3.md` §3.3, §4.3; score `docs/plans/connected-code-graph-ml.md` §8.4): `build_test_answer(reader, anchors, question=)` answers `tests-for-change` and `test-map` with a `testMap` section (schema 1.3, `recipe.algorithm.id` `tests-reach-v1`) from a **reverse call reach** (`reverse_reach`; no depth bound but `LEVEL_GUARD`, which errors rather than truncates), not the impact walk. |
| `ccg/engine/tests_map.py` — runtime data | **Runtime data is scoped to what a run measured:** an entry has `runtimeData: true` only when a merged run lists a `measuredRoots` directory that is a path prefix of its `.py` path on a `/` boundary, or a test has a `RAN` edge to it; otherwise an anchor of that kind is listed in `testMap.unmeasuredAnchors`, and a graph built before the roots were recorded has null roots. |
| `ccg/engine/tests_map.py` — cap | **Cap:** `confirmed` tests are never capped; at most `TESTS_POSSIBLE_MAX` = 200 `possible` ones are listed (`ccg/answer.py`), with `testMap.possibleTestsCap` always present. A stale run is listed, never merged. |
| `ccg/engine/tests_map.py` — renderers and tests | Renderers: `ccg/render/common.py` `test_map_sections`. Tests: `tests/test_engine_tests_map.py`, `tests/test_answer_testmap.py`, `tests/test_clients_testmap.py`, `tests/test_render_testmap.py`, `tests/test_front_testmap.py` |
| `possibleTestsWindow`, notice `test-evidence-not-measured` (P3 D-9, `docs/plans/connected-code-graph-p3-tests-recall.md` 2.1, 2.3) — window | a structured `tests-for-change`/`test-map` request on a symbol or location anchor may carry `possibleTestsWindow` `{offset >= 0, limit 1..TESTS_WINDOW_MAX}` (`TESTS_WINDOW_MAX` = 2000, `ccg/answer.py`): it lists `possible` tests `[offset, offset+limit)`, adds `testMap.possibleTestsTotal`, and the Markdown prints the next-window hint; **a window repeats the `code` section on every page**, so page by offset and read `code` once. An absent window keeps the default (cap 200). |
| `possibleTestsWindow`, notice `test-evidence-not-measured` (P3 D-9, `docs/plans/connected-code-graph-p3-tests-recall.md` 2.1, 2.3) — notice | The notice `test-evidence-not-measured` rides an answer whose merged run's sidecar records tests that coverage cannot measure (child processes it cannot follow, an unattributable fixture) or that are state-coupled (`importers/coveragepy/ccg_statecoupled.py`, a declared class counted as unmeasured, never as a miss); a run that predates the record says the question is unknown. Tests `tests/test_possible_cap.py`, `tests/test_render_testmap.py` |
| `ccg/engine/answer_build.py` — build_answer | the answer builder (P1-39b, `docs/plans/connected-code-graph-p1-answers.md` P1-39 behaviours (0)-(3), (5), (6); `-answer-spec2.md` §3, §4.3, §5, §7; `-answer-spec.md` §4-§6): `build_answer(reader, anchor, question=, measured=, table=)` takes a resolved anchor, re-reads it from the snapshot (a missing or changed anchor is a `BuildError`, never an empty answer) |
| `ccg/engine/answer_build.py` — walk and fold | walks, groups and folds (`FOLD_MEASURED`: today `javascript` and `go` fold), reads the evidence the hops carry (an unknown `candidate_count` is a `BuildError`, never `1`), builds `staleness` and the stamp, NFC-normalizes and strips every string, validates (`ccg.answer.validate`, V1-V19) and returns the canonical document (`ccg.answer.canonicalize`). `facts_bytes` is byte-identical for one request run twice and across rebuilds from the same commits. |
| `ccg/engine/answer_build.py` — table | `table=` is an engine-internal candidate row table: V18 refuses the hops it does not define, so a candidate answer is measured through `Walk.items()`, not a document. Documented limit against AC-5: the `Ret` summary is context-insensitive. Tests: `tests/test_engine_answer.py`, `tests/test_engine_answer_v18.py`, and `-m live` `tests/test_engine_answer_live.py` (**throwaway** instance only) |
| `ccg/delta.py`, `ccg/engine/review.py` — delta.py | the review (P3 D1, D2b; `docs/plans/connected-code-graph-p3.md` §3.4): `delta.py` computes a preview's removed contract points (see Previews) |
| `ccg/delta.py`, `ccg/engine/review.py` — review.py | `review.py` answers `useCase: "review"` (schema 1.4): the head impact walk merged with the base walk, the head test map (`testImpact`), `existing` (impacted code untested in the base too; listed only with `showExisting`, always counted in `existingCount`), `brokenContracts` from `review_delta` and `configWiring`; base-side reads are recorded as `base_<name>` so the recipe replays them on `recipe.baseOverlay`. |
| `ccg/delta.py`, `ccg/engine/review.py` — security and tests | Security is not analysed (`securityNotAnalysed`). A table counts as removed only when all its writers or definers are gone. A range review is large (13.5 MB of Markdown, 12,119 items on 2026-12-20; backlog). Tests: `tests/test_delta.py`, `tests/test_review.py`, `tests/test_answer_review.py`, `tests/test_clients_review.py`, `tests/test_render_review.py` |
| `clients/ccg-patch.sh` | `ccg-patch.sh [--repo DIR] --out FILE`: writes the patch of the working state against HEAD (tracked changes plus untracked, non-ignored files; real index, worktree and refs untouched) and prints the base commit id, for `preview create --repo R --base BASE --patch FILE`. Exit 0 written, 2 usage, 3 not a usable repository (including detached HEAD), 4 nothing changed, 5 refused (not UTF-8, over `MAX_DIFF_BYTES` 16 MiB), 6 environment failure. It runs the repository's own git configuration and hooks: only on your own repository. Tests: `tests/test_patch_recipe.py`, `tests/test_cli_patch_bytes.py` |
| `clients/common.py`, `clients/cli/main.py`, `clients/mcp/server.py` — shared code | the clients' shared code, the CLI and the MCP server (`docs/plans/connected-code-graph-p1-answers.md` P1-25). |
| `clients/common.py`, `clients/cli/main.py`, `clients/mcp/server.py` — Client | `common.Client(system)` offers `ask` (a structured request `{useCase: impact\|depends-on\|tests-for-change\|test-map\|review, anchor}`; a `change` anchor serves the test use cases and, with the preview's `overlay` in the request, **`review`**; `--fail-on` is refused for both; a plain-language `question=` goes to the front below), `resolve`, `refresh` and `raw_query` (`GRAPH.RO_QUERY` as `ccg_raw_<s>`, a time limit on every call). |
| `clients/common.py`, `clients/cli/main.py`, `clients/mcp/server.py` — errors | Typed errors carry a `code` (`not-built`, `bad-request`, `anchor-ambiguous`, `anchor-unresolved`, `raw-refused`, `store-error`, `store-auth`, `model-unavailable`, ...). |
| `clients/common.py`, `clients/cli/main.py`, `clients/mcp/server.py` — system and store | System: `--system`, else `$CCG_SYSTEM`, else the default manifest's; FalkorDB: `$CCG_FALKORDB_HOST`/`$CCG_FALKORDB_PORT` (default `127.0.0.1:6390`, 6379 refused). |
| `clients/common.py`, `clients/cli/main.py`, `clients/mcp/server.py` — CLI | CLI: `cd cpg && .venv/bin/python -m clients.cli.main [--system S] ask --request JSON\|--question Q [--format json\|text\|markdown] [--fail-on possible\|any]`, `resolve`, `refresh` (see Refresh triggers), `raw`, `preview create\|drop`, `ask --overlay ID` (see Previews); exit 0 ok / 1 `--fail-on` tripped / 2 typed error (JSON on stderr) / 3 `--fail-on` and the answer is `ambiguous`/`unresolved`; no `ccg` console script exists. |
| `clients/common.py`, `clients/cli/main.py`, `clients/mcp/server.py` — MCP | MCP: `.venv/bin/python -m clients.mcp.server` (stdio), tools `ask`, `resolve`, `refresh`, `raw_query`, `preview`; a typed error is a tool error with the CLI's `{"error": ...}` payload. Tests: `tests/test_clients.py`, `tests/test_pin_replay.py`, `tests/test_no_network.py` (the import boundary, `-egress-spec3.md` §10.1) |
| `ccg/front/` — parsers and front | The plain-language front (P1-26, `docs/plans/connected-code-graph-p1-answers.md`): `parsers.py` (deterministic routes, `file:line`, `path::symbol`, qnames), `resolve.py` (draft to ids and ranked options, fabrication guard), `__init__.py` (`Front`: parsers first, then the interpreter; `answer(summary=True)` adds the summary) |
| `ccg/front/` — interpret.py | `interpret.py` (`ModelRun`: one broker `answer` run per question, opened at the first model call, its calls made through the gateway; `Interpreter`: one grammar-constrained call at a fixed sampler, an invalid reply is never repaired) |
| `ccg/front/` — cache and summary | `cache.py` (in-process, `cacheBypass` neither reads nor writes), `summary.py` (aggregate-only; dropped on any added entity), `prompts/*.txt`, `grammar/interpret.json`. The shipped `local` egress entry in `ccg/system.yaml` lists `/api/v0/models` and `/v1/chat/completions`. Tests: `tests/test_front_{parsers,resolve,documents,clients,interpret,summary,prompt,broker}.py` (a broker double and stub model, no live model) |
| `eval/superset_dev.py` | the measuring tool of pre-registration `ccg-p1-flow-fallback-v1` (line 2 of `eval/preregistration.jsonl`): phase A (refuses an instance that already holds `ccg_flowfb`; not idempotent) builds and loads the EVAL_COMMIT snapshot on a throwaway, phase B measures the four candidate walks over the dev anchors; it refuses on any pin, tool-line or snapshot-line or port mismatch. Driven by `tests/test_engine_superset_dev.py` (`-m live`, `CCG_SUPERSET_PHASE=A\|B`); offline proof `tests/test_superset_dev_tool.py`. Never run outside the pre-registered run conditions |
| `.cpg-artifacts/` | CPG reload artifacts (gitignored) |
| `ccg/answer.py`, `ccg/keynorm.py`, `ccg/rulepack.py`, `ccg/globs.py` | the canonical answer document, validator and `facts_bytes` projection (`-answer-spec.md`, `-answer-spec2.md`); step 8a of the `http` `keyNorm` (`mask_http_segments`, the one implementation); the rule-pack validator (`-rule-pack-spec.md`); the prompt-bearing Markdown glob grammar |
| `ccg/registry/` | data, not code: `flow-availability.yaml` (`Unit.flowAvailable` per language, written by the assembler; a row flips only by an accepted re-measurement record, index D2; python is `false`, `FALSE:measured` at P1) and `reasons.yaml` (the reason-code registry the rule-pack validator reads) |
| `ccg/gateway/` | the gateway transport for the interpreter (`BrokerTransport`, `llm-gateway/`); `ModelRun` calls through it, with an owner's `gateway.toml` (call sites `ccg_interpret` and `ccg_summarize`) and manifest from one of two places. **Key holder:** `LLMGATEWAY_CONFIG` or `/etc/llmgateway/gateway.toml`, root-owned, first when there (sample `ccg/gateway/gateway.sample.toml`, `llm-gateway/deploy/RUNBOOK.md` 13d). **Simple key mode**, else: the private folder that `llm-gateway/bin/simple-key` fills from the template `ccg/gateway/gateway.simple.toml` and from `ccg/system.yaml` (`simplesettings.py`; "Plain-language questions" below); a hosted chain there has exactly one step. A hosted chain is refused if any repository of the system is local-only. `startup.py` fails the run naming any call-site endpoint the installed manifest's egress allow-list does not list; `endpoint` in the answer's provenance is `hosted` or `local` as the gateway's call was (a hosted interpretation has no `quantization`, and is not comparable with a local run); `CCG_GATEWAY_RUN_ID` is the run id every call carries (with the key holder, a hosted call no owner run bound matches is refused; a bound also stops a local run carrying a matching id; an id outside `[A-Za-z0-9][A-Za-z0-9._:-]{0,127}` is refused before any send). A hosted step sends a keyword-stripped copy of `interpret.json` (`minLength`, `maxLength`, `maxItems`, `minimum`, `maximum`, `multipleOf`, `$schema` removed; replies are still validated against the full file) and only `temperature` and `max_tokens` (simple key mode: `max_tokens` and thinking switched off), and refuses a question over 1,000 characters (or one not encodable as UTF-8) before any send; a 1,000-character question of control characters can still end `run_bound_reached` at the key holder |
| `ccg/front/prompts/`, `ccg/front/grammar/` | the interpreter prompts (`*.txt`) and grammars (`*.json`): never `.md`, so `coreTreeHash` covers them (index D5, asserted by a test) |
| `packs/` | declarative rule packs (`pack.yaml`, `negatives.yaml`, tests), one directory per framework or client (rows above for the P1 shell, `requests`/`httpx` and TypeScript MCP-client packs) |
| `fixtures/` | the fixture system (`system1/`: `fx-svc`, `fx-web`, `fx-job`, `fx-lib`, `system.yaml`, `expected/`) that the offline and live fixture gates build; `materialize.py` |
| `eval/` — eval inputs | evaluation inputs and tools: `eval-manifest.yaml`, `heldout-manifest.json` (hashes only), `dev/` gold files, `preregistration.jsonl`, `decisions/`, `results/` |
| `eval/` — tools | `tools/` (gate harness `gate.py`/`gate_run.py`, `noise.py`, `oracle*.py`, `ac24_smoke.py`; the P3 data-stratum scorer `data_score.py`, verbs `ask`/`export`/`score`: `export` writes only the rows to label, `score` needs a label for each exported row and counts an unexported `possible` item as wrong; `score --waive noise=<ref>:<num>/<den>:<labels sha256>` records a stakeholder waiver of the census-noise gate as verdict `GO-WAIVED`, procedural and dev-only, never in the gate run; `ask --gate-run` (not `score`) writes the one-run marker and spends the held-out list; tests `tests/test_data_score.py`). Held-out content is never in the repo |
| `spikes/` | P0's spikes: `frontend-fitness/`, `store/`, **`join-isolation/`, UNWIRED** (a read-versus-write isolation scanner for query text, measured and not adopted; nothing under `ccg/`, `clients/`, `eval/` or `extractors/` imports it, default `testpaths` skip it; `docs/plans/connected-code-graph-p3-a8-join.md`), and **`vertical-slice/`, FROZEN**: ported into `ccg/` and `extractors/joern/`, kept as the live conformance oracle for `tests/slice/` and for the tracked dependents listed in `docs/test-reports/connected-code-graph-p1-spike-dispositions-report.md`. Do not edit it; deletion is a backlog item (`docs/BACKLOG.md` C-1001) |

`.ccg-work/`, `.audit/` and `.cpg-artifacts/` are gitignored local state.

## Running a build and an answer

All from `cpg/` with the venv of Setup. Order matters: store, users, build, ask.

```bash
# 1. The dedicated store (127.0.0.1:6390, no persistence: every restart means a rebuild)
infra/ccg-falkordb.sh up

# 2. The four per-system ACL users (~/.config/ccg/keys/<system>.acl, with the admin password `up` made): created only when missing or refused
.venv/bin/python -I -m ccg.store.ready

# 3. Build and load the system: units are extracted from the local clones, linked, assembled, loaded, swapped in
CCG_SYSTEM=graphmind-ai-lab .venv/bin/python -m clients.cli.main refresh            # --scope REPO_ID ... to rebuild some
#    Triggers (P3 B5): --trigger schedule|ci|staleness|demand records what started it (default demand); --if-stale N refreshes only
#    when a repository is N+ commits past the live graph's build (or the graph is unreadable or holds none), else prints "refreshed": false, exit 0 (the graph is only read)
CCG_SYSTEM=graphmind-ai-lab .venv/bin/python -m clients.cli.main refresh --trigger schedule --if-stale 10     # a cron line

# 4. Ask. Structured, or a plain-language question (an anchor named as path:line, path::symbol, 'GET /route'; free prose needs a model, see
#    "Plain-language questions")
.venv/bin/python -m clients.cli.main ask --request '{"useCase":"impact","anchor":{"kind":"contract","key":"GET /health","contractKind":"http"}}'
.venv/bin/python -m clients.cli.main ask --question 'impact GET /health' --format markdown
.venv/bin/python -m clients.cli.main resolve --anchor '{"kind":"symbol","repo":"r","qname":"m.py::A"}'
.venv/bin/python -m clients.cli.main raw --cypher 'MATCH (n:Unit) RETURN count(n)'     # read-only, as ccg_raw_<system>

# 5. Preview a change (P3 B4): both sides assembled, the head side loaded into its own graph; the build takes as long as a refresh
.venv/bin/python -m clients.cli.main preview create --repo graphmind-ai-lab --base main --head my-branch     # prints {"overlay": ID, ...}
.venv/bin/python -m clients.cli.main ask --overlay ID --request '{"useCase":"impact","anchor":{"kind":"name","name":"m.py::A"}}'
.venv/bin/python -m clients.cli.main raw --overlay ID --cypher 'MATCH (n:Unit) RETURN count(n)'
.venv/bin/python -m clients.cli.main preview drop ID
```

- `ask --fail-on possible|any` exits 1 when the answer lists a `possible` item or any item (a CI gate); `2` is a typed
  error on stderr, `3` an `ambiguous` or `unresolved` question with `--fail-on` given (`clients/cli/main.py`).
- **Refresh triggers** (`docs/plans/connected-code-graph-p3.md` §3.2, AC-9a; `ccg/refresh.py` `TRIGGERS`, `check_stale`, `refresh(..., trigger=)`; `ccg/staleness.py` `TRIGGERS`): four, `schedule` (a clock), `ci` (a pipeline event), `staleness`
  (a commit threshold) and `demand` (a person, agent or `teco`; the default). The trigger is recorded in the report (`trigger <name>` line, `"trigger"` and `"refreshed": true` in the CLI JSON). `--if-stale N` first reads, read-only as the engine's own role (no other credential), each unit's `builtCommit` from the **live graph**
  and each clone's `HEAD` (no fetch; the work directory is not read): it refreshes when any repository's most-behind built unit is N or more commits behind, when a repository has no built unit in the graph, or when the store is
  unreachable or wiped (treated as stale); a unit the graph does not hold (a file added since the last build) does not trip the threshold. Otherwise it prints
  `{"refreshed": false, "threshold", "behind": {repoId: n}, ...}` and exits 0; `--if-stale` alone is the `staleness` trigger, with `--trigger` the named one. **One refresh at a time per system:** `ccg.refresh.refresh` takes a
  non-blocking `flock` on `<work>/refresh-<system>.lock` (CLI, MCP and scripts share it); a second is `RefreshRunning`, which `Client.refresh` reports as the typed error `refresh-running` (nothing was run); the CLI exits **75** on it and the scripts
  map that to 75 (skipped). `--if-stale` reads the built commits from the live graph through a read-only engine-role connection and reads no `build`/`verdict` credential when it skips. The cron wrapper `infra/ccg-refresh-cron.sh` and CI script `infra/ccg-refresh-ci.sh` (store-guarded, `infra/README.md` "Refresh triggers") are
  one command each: `refresh --trigger schedule --if-stale N`, `refresh --trigger ci`. The MCP `refresh` tool has no trigger argument yet (it is `demand`). Tests: `tests/test_refresh_triggers.py`.
- The same operations are the MCP tools `ask`, `resolve`, `refresh`, `raw_query` and `preview` of the `ccg` server in the
  repo-root `.mcp.json` (`CCG_SYSTEM`, `CCG_FALKORDB_HOST`, `CCG_FALKORDB_PORT`; Claude-Code-only wiring). A tool called without `system` uses the system of
  `CLAUDE_PROJECT_DIR`; a project of none is the typed error `no-graph-for-project`, a named system that does not exist `unknown-system`; `CCG_SYSTEM` applies only when that variable is not set.
- **Previews** (`docs/plans/connected-code-graph-p3.md` §3.2; `ccg/overlay.py` builds, `ccg/previews.py` records): a preview lives in the key `ccg_<s>__ov_<ID>`; `ask` reads it through the request field `overlay`, `resolve` and
  `raw_query` through `overlay`, and the answer's `recipe.overlay` names it, so its recipe replays through `raw_query` with that id on the preview's own facts (on the live graph it does not). At most `policy.previewCap` of the system manifest per system (default 2; the smallest over its repositories): one more retires the
  least recently used (head key, base key, bundle area, record; uses are recorded in `<work>/previews/state.json`).
  **Lifecycle:** the id is recorded `building` the moment it is known, before anything is written to the store, and the cap is applied then, under the record's lock; a build in progress is never evicted (a create that finds every slot building is `preview-failed`). A failed or interrupted create retires what it wrote, and a dead build's leftovers are reconciled or swept by the next create.
  Both keys of a preview get the same 24 h `EXPIRE` (set at creation, not renewed; a gone preview is the typed `preview-expired`), and `preview drop <ID>-base` drops the preview.
  A range (or branch) and a patch of one change share an id, so a create in the other form replaces the preview, and a change ask in a form other than the recorded one is `base-not-built` until then; a create of an id recorded ready in the same form returns it (`"current": true`) without building.
  A patch ask whose record is TTL-expired answers `preview-expired` by a local record check (no graph is opened); a record that still exists while its graph is gone answers `base-not-built` (backlog).
  A preview also holds its **base side**, the companion key `ccg_<s>__ov_<ID>-base` (`previews.base_id`, loaded first, expires and is dropped with the head's, so a preview costs two graphs), because the
  engine reads only graph keys and a deleted symbol and its old-side callers exist only there. Patch text is UTF-8. The build runs in the client process as `ccg_build_<s>`.
  **Removed contract points** (D1, `ccg/delta.py`): a preview's head graph holds one `:RemovedPoint {removedId, kind, key, dynamicOnly}` per endpoint, `mcp_tool`, table or env key that `base` provides and `head` no longer does while a consumer is left in `head`, with a `WAS_CONSUMED_BY` edge to each such `CallSite`; a key with no provider in `base` is a pre-existing dangling consumer and is not listed.
  **Own work only:** a preview builds any patch and nothing enforces who wrote it; the shell, config and markdown units are parsed on the host (`docs/reviews/connected-code-graph-p3-preview-security.md` F2, an accepted limit), so preview only your own un-merged work.
  The offline build container is resource-limited (memory 4g, 4 cpus, 4096 pids, `/tmp` 1g, set by `CCG_SBX_MEMORY|CPUS|PIDS|TMP_SIZE`; `/out` disk is unbounded); a memory kill fails the unit as `extract:failed` (`cpg/sandbox/README.md`).
  Tests `tests/test_delta.py`, `tests/test_overlay_preview.py`, `tests/test_preview_access.py`; live (throwaway store) `tests/test_overlay_live.py`, `tests/test_preview_access_live.py`.
- **Change asks** (`docs/plans/connected-code-graph-p3.md` §3.2; `ccg/change.py`, `ccg/engine/anchors.py` `resolve_change`/`resolve_change_sides`, `Client.ask_change`/`ask_with_change`): `ask` with `{"kind":"change","repo","base","head"[,"mergeBase":true]}` or `{"kind":"change","repo","patch"}`
  answers the consumers of every symbol the change meets, and `ask`, in the CLI and the MCP tool, prints **`{"answer": ..., "change": ...}`** (the answer's canonical bytes, and the change report: `anchors`, `deleted`, `new`, `notMapped`, `preview`; `--format text|markdown` print the report after
  the answer); a change that meets no analysed symbol is the typed `no-changed-symbols` whose `detail.change` is the same report. The report stays beside the answer, never folded into it (`review` is the schema 1.4 answer, see its row). **Without `overlay`** the old side is walked on the live snapshot, which must be what the base was
  (`base-not-built` otherwise; "no preview used"); a patch is held against the built blobs by its old lines, so a `-U0` insert-only entry (no old line) is `base-not-built`, never trusted as line numbers, and a pure `rename from/to` entry lists the old path's symbols as deleted and the new path as `renamed-file`.
  **With `overlay`** (a preview of that change; the live key is never read; for a `patch` the preview must be the one built from that very patch, held by its sha256 in `<work>/previews/state.json`, else `base-not-built`; a merged answer's `recipe` names both graphs: `overlay` the head's and `baseOverlay` the base's (schema 1.3, optional), and an item replays through `raw_query` on the graph it came from, e.g. a deleted symbol's consumer on `baseOverlay` only) old-side lines map on the base graph and the diff's added lines on the head graph; a symbol the head still has is walked on the head, one it lost (deleted, moved) on the base, and the two answers merge
  (`answer.merge_answers(..., sides=True)`: the head's stamp and recipe; a `recipe.overlay` names the head's id, and the base-side items replay on `<ID>-base`); the report adds `added` and a `side` per anchor and per not-mapped entry. Each graph is matched against the change (`base-not-built` if the
  preview is not of this change); a patch's head side cannot be matched (its commit is a scratch one), so the base match is the check there. Tests: `tests/test_change.py`, `tests/test_engine_change_{anchors,sides}.py`, `tests/test_clients_change{,_preview}.py`, `tests/test_change_report_surfaces.py`, live `tests/test_preview_access_live.py`.
- **Overrides** (`clients/common.py`; `ask`, `resolve`, `refresh` and `preview`; a flag overrides the variable): `CCG_MANIFEST` / `--manifest` is the system manifest (default `ccg/system.yaml`); `CCG_REPO_ROOT` / `--repo-root` is the directory each manifest repository `path` is joined to (default the monorepo root; must exist);
  `CCG_WORK_ROOT` / `--work-root` is where `refresh` and `preview create` write bundles, preview records and the `refresh-<system>.lock` (default `cpg/.ccg-work`; a root not named `.ccg-work` must be an existing directory of mode 0700 owned by you, else `bad-request`).
  A gate can thus run on its own manifest copy and checkouts without touching the live bundle store or lock.
- Every answer carries the snapshot stamp and per-unit staleness; python flow is unavailable at P1, so data-flow items are
  `possible` and the answer carries a flow notice (`docs/plans/connected-code-graph-answer-spec2.md` §5).
- **A `raw_query` can still kill the instance** (a documented limit). `ccg-falkordb.sh up` sets `QUERY_MEM_CAPACITY` 256 MiB, which refuses only some shapes; a cross product feeding an aggregate (`MATCH (a:C),(b:C) WITH a,b LIMIT n RETURN collect([...])`) is not counted by it, and concurrent queries of that shape can reach the 2g container cap before the 10 s time limit stops them.
  A kill drops the no-persistence snapshot: graphs, ACL users and runtime config; recover with `infra/ccg-falkordb.sh up` and `python -I -m ccg.store.ready`, then `refresh`. On a running instance `up` sets a lost cap again and keeps the graph (`docs/plans/connected-code-graph-p1-raw-query-memory-graph.md`). Per-user limits are P4.
- Joern and the indexers run only in the offline sandbox (`sandbox/`), and the egress broker (below) mediates anything
  that leaves the host. Joern needs the toolchain image of `infra/toolchain/README.md`.
- Per-AC status and open items: `docs/test-reports/connected-code-graph-p1-closure-report.md`.

## Ids, in one paragraph

`id(tuple) = sha256(canonical_json(normalize(tuple))).hexdigest()[:32]`. Every string is NFC
then stripped, and integers stay integers. JSON is compact UTF-8 with non-ASCII written literally.
The first element is always the record-type tag. Use the constructors (`symbol_id`,
`callsite_id`, `point_id`, …) rather than building tuples by hand. They supply the tag and the
element order, check each position's type (`str` or `int`), and reject a signature outside
Java, Kotlin, C# and C++, or an empty one. Passing a signature only for function-like symbols,
and always for those, is the caller's job (§4.3). The spec is
`docs/plans/connected-code-graph-bundle-spec3.md` §3, and its golden vectors GV-1–GV-22 are in
`tests/test_ids.py`.

## Bundles, in one paragraph

**The contract** is `docs/plans/connected-code-graph-bundle-spec3.md` (the consolidation of the
earlier spec and "BS2") read together with `docs/plans/connected-code-graph-bundle-spec4.md`
(spec4 §0). **The spec is normative and `ccg/bundle.py` is the reference
validator**: a disagreement between them is a `bundle.py` defect (BS2 §1.12).
`bundle-v1.schema.json` is **necessary, not sufficient**: it never rejects a spec-valid record,
and a consumer that runs only the schema is not a validator (it accepts, for example, a quoted
identifier `a1["method"]`, which would give one fact two ids, or a non-canonical IPv6
`bindValue`).

A bundle is `<unitId>.bundle.jsonl`: the `header`, then the 19 record types in §8.3 order, each
block sorted by `id`, one canonical-JSON line per record. `write_bundle(path, records)` sorts,
validates and writes atomically, so records can be passed in any order; it refuses
`secretSighting`, which v1 writers must not emit (§5.19). `read_bundle`/`loads` reject anything
that is not byte-canonical, then validate. Validation has three layers: the schema (fields,
types, tokens, per-record conditionals); framing and order (§8.1, §8.3, duplicate ids); and the
cross-record rules — every id recomputed through `ccg.ids` (`import`/`launchFact` from their
`ordinal`), in-bundle references, `header.counts`, `data` endpoint kinds, sorted arrays, vendored
paths, `nameNorm` (BS2 §1.2), `controlledBy` with `point ≠ cond` (§1.4), and ASCII-`IDENT` access
paths with one encoding per key (§1.1). The header's `counts` must match, but zero is legal, so a
header-only bundle is valid: the empty-CPG guard (risk R11) is S11's content check.

**The BS2 gates, one implementation each, shared by writer and validator:**
`screen_fails(text)` (§1.7.1, T1–T6), `name_fails(segment)` (§1.7.3, 25 substring and 11
whole-token words over `fold`), `bind_value_allowed(keyPath, value)` (§1.7.2's grammar, screened
per label and segment, plus the name rule and W1), and `gate_argv(argv)` (§1.6.1). A writer passes
`[command, *args]` through `gate_argv`; the validator accepts a `launchFact` argv iff it is a fixed
point of the gate (sentinels stay as written, and an element after a forcing sentinel must be
redacted). `launchFact.default` is accepted only when it passes the value grammar and `envVar` the
name rule; `defaultHash` is required for `env-default`. Writer-only rules (W2–W4, the per-entry
HMAC) are not checked: the validator holds no key and sees only the emitted text.

**Tests read the contract's text.** `tests/test_bundle.py` parses the field tables, enum tokens,
reason registry and §8.3 order from the spec, the replaced tables (`import` §1.5, `launchFact`
§1.6) from BS2, and every AV-1–AV-68 and BV-1–BV-28 row from BS2 mechanically; none is retyped.
§1.6.3's probe runs verbatim: the 17,280-cell grid and the 6,480-cell separator axis (0 values in
clear) and the 675-cell BS-M1 transplant (only BV-11's bare positional in clear).

## Plain-language questions

ccg reads a question such as `impact GET /health` or `impact m.py:5` by itself. Free prose goes to one model, through the egress
broker: Claude Haiku, or a chat model loaded in LM Studio. No other model answers in its place. The store must be up and the graph
built first ("Running a build and an answer", steps 1 to 3); step 4 there shows how to ask.

1. **An agent, once per venv:** `cd cpg && .venv/bin/pip install -e ../llm-gateway`. Without it every such question fails with
   `unexpected failure (ModuleNotFoundError)`, and `simple-key setup` does not notice. A `ccg` MCP server that is running sees it after a reconnect.
2. **The owner, once,** in a terminal of their own: `llm-gateway/bin/simple-key setup` (`llm-gateway/README.md`, "Simple key mode").
   It chooses Haiku, which also needs the owner's saved key; `simple-key apply-ccg --model local` changes to the local model, which
   needs none. Later the owner does only what a message of ccg or the broker names.
3. **Anyone, agents included:** `cpg/infra/ccg-broker.sh start` (next section).

**With Haiku each such question costs a little money, also when an agent asks.** It goes to Anthropic as it is typed, at most 1,000
characters; ccg adds no source code, so put none into it. `python3 llm-gateway/bin/spend` shows the cost.

**Haiku questions count toward the month's spending limit,** which ccg shares with model-bench; ccg has no limit per run. The owner
sets both limits once, in a terminal of their own: `llm-gateway/bin/simple-key limit --run <US$> --month <US$>`
(`llm-gateway/README.md`, "Spending limits"). While they are not set, cannot be read, or the month's limit is reached, the broker
refuses a hosted question, sends nothing and says which (`simpleKeyReason` `limits-not-set`, `limits-unreadable` or `month-limit`).
A question ccg reads by itself, and the local model, still answer. A damaged spending record stops all hosted use until the owner
moves it aside, which starts the month's count again at zero.

ccg and the broker use the owner's applied copy of `ccg/system.yaml`. A change of its `egress` or of a repository's policy counts only
after the owner's next `setup` or `apply-ccg`; until then refusals and the broker's `status` say that the settings are not applied. `simple-key`
reads only a plain form of that file, which its head comment describes: keep to it, or `setup` leaves ccg's settings as they are.

## Egress broker

One host process per user; a component reaches it only through `ccg.broker.client.BrokerClient`, and a missing or
latched broker fails the call (there is no direct-connection fallback).

```bash
cpg/infra/ccg-broker.sh start      # or restart, stop, status; from any folder, no other argument
```

An agent may use all four. The broker outlives the session that started it and takes nothing from its environment. Each verb prints one
line, and a second one with the exact command when something is to be done:

```text
state=running socket=/home/you/.local/state/ccg/broker/broker.sock hosted=on reason=- open=0 cut=0 settings=applied guard=ok
```

`hosted=off` comes with a `reason`; local models may still work. `open` counts the calls being answered: a restart can cut them off.
`settings=not-set-up` means that `setup` was never run; the broker runs, but no question that needs a model is answered, a local one
included. Exit codes: 0 done or running, 3 not running (`status`), 4 not ready, 5 still stopping, 64 wrong use. All fields and values:
the head of `ccg/broker/control.py`. Messages: `~/.local/state/ccg/broker/broker.log`.

**Whoever commits a change to the broker's code runs `cpg/infra/ccg-broker.sh restart`.** A running broker goes on with the code it
started with and does not say so. One that is started while that code has uncommitted changes refuses hosted use until the commit and a
restart. The code is every `.py` file in `ccg/broker/` and the files in `OTHERS` of `ccg/broker/codecheck.py`.

A private instance, for an experiment on your own manifest and socket:

```bash
cd cpg
CCG_AUDIT_DIR=/path .venv/bin/python -m ccg.broker.server --system m.yaml --socket /path/b/broker.sock
```

It re-executes itself isolated (`-I`) under a closed environment, so no wrapper may depend on `PYTHONPATH`. Exit 64: usage or
configuration (manifest, S1–S6); exit 69: a start precondition (lock held, live socket, directory or audit-file check). Records go to
`cpg/.audit/egress.jsonl` (gitignored) unless `CCG_AUDIT_DIR` is set; the entry point ignores that variable. The broker's tests start
private instances under a temporary directory and never touch the real socket directory.

## Indexer dependencies (operator-provisioned)

The SCIP indexers (`extractors/indexers/`, P1-15) run only when the **operator** has already installed the target's
dependencies; no `cpg/` module runs `npm`, `pip` or `uv` (`docs/plans/connected-code-graph-egress-spec3.md` §7.4). Per unit,
put them in `<CCG_PROVISION_DIR>/<system>/<unitId>/` (default `~/.local/share/ccg/provision`):

- `scip-typescript`: a `node_modules/` directory, installed with `npm ci --ignore-scripts`.
- `scip-python`: the venv directory and an `env.json` in `scip-python`'s `--environment` format.
- optional `provision.json`: `{"envJson": "env.json", "lockfile": "package-lock.json"}`, naming the `--environment` file
  (default `env.json`) and the lockfile that is hashed for the pre-registration record.

The tree must hold no symlink that is absolute or leaves the directory, no hardlink and no device or FIFO file. With
nothing there the build runs Joern alone and records the existing `headers-unavailable` degradation. This directory is
**deliberately separate from `~/.config/ccg`** (HMAC keys and ACL credentials): `cpg/` never reads or writes there and
refuses a provision location under it. `cpg/` only reads the provision directory; it is never written by `cpg/`.
