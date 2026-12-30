# model-bench

A standalone, human-started harness that measures **one local model at a time** against **one named
task pack**, stores the result with a full environment fingerprint, and compares it against
previously stored results **for the same role** — with confidence intervals and a visible flag
whenever a comparison is not apples-to-apples. A pack can also be run on one hosted model, Claude
Haiku, to set beside the local ones ([Hosted runs](#hosted-runs)).

The point is not a score. The point is that a result taken today still lines up against a model
tested months ago, on this hardware and this data, instead of against a published leaderboard number
for a task nobody here runs.

**The live spec** — what the harness does, command by command, and every file format — is
`docs/DESIGN.md` (read whole) and `docs/FORMATS.md` (read by lookup). This README is how to run it.
End-user walkthroughs are in `docs/manuals/small-model-benchmarking.md`; what shipped and when is
`docs/HISTORY.md`; open work is `docs/BACKLOG.md`. The statistical method is the note
`docs/plans/small-model-benchmarking-ml.md` (repo root).

## Three things this tool deliberately is not

- **No CI hook, no scheduler, no timer.** `model-bench` only ever runs because a person typed a
  command. Nothing here is wired into any other component's test suite.
- **No pass/fail gate.** There is no threshold of its own; a decision-point report states the
  requirement's bar and never acts on it. The only non-zero exits are operational
  (`docs/DESIGN.md` §2.2).
- **No leaderboard and no cross-role aggregate number.** Comparison is always within one pack, and
  that is enforced by the shape of the code, not by a convention anyone has to remember.

It is also **standalone**: no runtime code path reads anything outside `model-bench/`. Golden data
that originates elsewhere is copied in, versioned here, and carries its provenance
(`docs/DESIGN.md` §1.3). The one exception: a hosted run and `confirm-content` use the gateway in
`../llm-gateway/`. Everything else works without it.

## Quick start

Run everything with `model-bench/` as the working directory — the repo has no root pytest
configuration, so from the repo root pytest ignores this component's `testpaths` and walks into
other components' suites.

```bash
./setup.sh                        # create .venv, install the package + dev extra
./setup.sh --with-gateway         # the same, plus ../llm-gateway for hosted runs
.venv/bin/python -m pytest -q     # the suite (network-free); `-m live` opts into real LM Studio
.venv/bin/ruff check .            # lint
./run.sh --help                   # the CLI
```

## Commands

Semantics, refusals and exit codes are `docs/DESIGN.md` §2.

```bash
./run.sh attest [--api-base-url <url>] [--set key=value ...]   # write host.json (once, and after an LM Studio update)
./run.sh validate --pack <path>                 # structural pack check, no LM Studio needed
./run.sh run --pack <id> (--model <key> | --candidate <id>) [--session <id>]
    [--warmup <n>] [--first-call-timeout <s>] [--request-timeout <s>]
./run.sh compare --pack <id> [--models a,b] [--session <id>] [--negative-control] [--out <path>]
./run.sh rank --pack <id> [--session <id>] [--reference <key>] [--footprints <path.json>]
./run.sh side-by-side --pack <id> [--models a,b]  # decision-point packs: hosted and local together
./run.sh side-by-side --pack <id> --missed [<run id>]  # any chat pack: what one run got wrong
./run.sh models --tested [--pack <id>] [--role <role>]
./run.sh index rebuild                           # regenerate results/index.csv
./run.sh confirm-content                         # the owner: which packs may be sent to Anthropic
./run.sh run --pack <id> --hosted-model claude-haiku-5-5 [--session <id>] [--request-timeout <s>] [--limit-usd <US$>]
```

A decision-point pack (`packs/*-synthetic/`) is run with `--candidate` and compared with
`--session` and `--models`; see `docs/DESIGN.md` §7 and §9.4. `run-sweep.sh` and `scripts/` are
operator tooling (`docs/DESIGN.md` §2.10).

## Hosted runs

A hosted run sends a pack to Anthropic and costs money. You start one from your own terminal, or ask
an agent to: an agent starts one only when you asked for that run, within your two limits, and cannot
confirm a pack or set `--limit-usd`. It needs a saved key: do the steps in `llm-gateway/README.md`,
"Simple key mode", first. LM Studio and `host.json` are not needed.

```bash
model-bench/run.sh run --pack <id> --hosted-model claude-haiku-5-5     # from the repository root
```

No other hosted model is accepted, and a name after `--model` always means LM Studio. If the key is
missing or rejected, the credit is used up or Anthropic stays unreachable, the run stops with a
message, stores no result and uses no other model. Ctrl-C also ends it. Either way, calls already made
may have cost money; `python3 llm-gateway/bin/spend` shows the cost.

| Pack | What it tests | See the result with |
|---|---|---|
| `chat-responder-grounded-answers` | answers from given text | `rank`, `compare` |
| `nlq-structured-query` | turning a question into a query | `rank`, `compare` |
| `tool-caller-shop-assistant` | the shop assistant's tool calls | `rank`, `compare` |
| `guard-judge-understanding` | whether a workflow may go on | `rank`, `compare` |
| `guard-judge-synthetic`, `join-in-judge-synthetic`, `message-type-classifier-synthetic` | the three decision points | `side-by-side` |

```bash
# both from the repository root
(cd model-bench && ./run.sh rank --pack <id>)
model-bench/run.sh side-by-side --pack <id>
```

`side-by-side` shows the latest run of each chat model on the pack as it is now, and gives no pass or
fail.

### Spending limits

Hosted runs are refused until the owner has set the two limits, once, in their own terminal:

```bash
llm-gateway/bin/simple-key limit --run <US$> --month <US$>     # from the repository root
```

`--limit-usd <US$>` on a run command stands in place of the stored run limit, for that run only, and
only in your own terminal. The month's limit, shared with ccg, still applies. Both work on the estimated cost, and a total can pass
a limit by one call (`llm-gateway/README.md`, "Spending limits"). A damaged spending record stops all
hosted runs until the owner moves it aside, which starts the month's count again at zero.

At a limit reached before the first call, nothing is sent (exit code 4). A run that reaches one on
the way stops (exit code 3), stores no result and writes the replies it has paid for to
`model-bench/results/stopped/<runId>.txt`; its message names the file, or says that it could not be
written. The file is plain text for you to read, marked `STOPPED RUN - NOT A RESULT`. No report reads
it, git ignores it, and you delete it when you no longer want it. Running again starts from the first
item.

### Read the missed items

A hosted result keeps every reply of the model. This shows each missed item with its question, the
expected answer and the reply, so you can tell a real mistake from wording the scorer does not accept:

```bash
model-bench/run.sh side-by-side --pack chat-responder-grounded-answers --missed | less
```

It works for every pack in the table above. It costs nothing, needs no key, starts nothing and writes
no file.

- You see the newest hosted run of the pack. For an earlier one, put its run id after `--missed`. The
  run id is the file name in `model-bench/results/runs/` without `.json`.
- Cut-off replies come last. They were not scored, so they are not mistakes.
- The list can hold more items than the report counts as wrong: a reply that the scorer could not read
  is always shown. Its reason says how the report counts it.
- In the shop assistant's pack you see the whole conversation, turn by turn. The score looks at the
  first four turns only. **"Counted as wrong"** stands below each of them that the scorer rejected, and
  says why.
- The scorer counts every repeated tool call as wrong. In three conversations (`A-01`, `C-01`, `C-03`)
  the script itself asks for the same call twice, so a model that follows it is still counted as wrong.
- **"THIS RESULT HAS NO REPLIES"**: the run is from before replies were kept, or it is a local run.
  You still see the questions and expected answers. To read replies, run the pack again.
- **"THE STORED REPLIES ARE DAMAGED"**: the result file was changed or broken after the run. The line
  below names the items. The scores do not depend on them.
- **"has changed since run ..."**: the pack or its scoring rule was changed after the run. The questions
  and the reasons come from the pack as it is now, so they may not fit the run, and nothing is shown.

The replies are stored in the result file, which is meant to be committed. If a reply contains your
key, `[redacted]` stands in its place.

### How to read a hosted result

A hosted model is marked `[hosted, not locally reproducible]`, and the part "Hosted arms" of a report
gives the details.

- **One run is one draw.** The model's temperature cannot be set to 0, so another run can give other
  results. Run the pack twice before you conclude anything. `rank` and `compare` use the newest run
  and name the others.
- **No speed figures.** Network time says nothing about the model, so reports show none.
- **Cut-off replies** reached the length limit. They are counted apart, not as wrong answers. A local
  model's cut-off replies are not measured and are scored as they stand, so the two rates compare
  well only when few replies are cut off. Above 2% the report says that the limit affected the result.
- **`unknown`, or `at least US$ …`:** the cost of some calls, or of all, is not known, for example
  after a timeout. The real cost may be higher.
- **Claude models generated and labelled the data of the three decision points.** `side-by-side` says
  so at the top: a Claude model may agree with those labels more often for that reason alone.

## Adding a pack

A pack is a directory under `packs/<pack-id>/` declared by `pack.json`; its format per role is
`docs/FORMATS.md` §1, and the rules `validate` enforces are `docs/DESIGN.md` §5.2.

1. Create `packs/<new-id>/` and write `pack.json` declaring the role, the scorer name and the
   sampling and metrics contract.
2. Copy in golden data with real, verified provenance and a `PROVENANCE.md`; never fabricate it.
3. Implement (or reuse) a scorer module under `modelbench/scoring/` for the role
   (`docs/DESIGN.md` §3.7, §6).
4. Run `./run.sh validate --pack packs/<new-id>`, then drive it live with `./run.sh run`.

Any change to a pack's bytes — a golden item, a prompt, a tool schema — is a new content hash, so
old and new results are distinguishable and never silently paired. The owner must also confirm the
pack again before its next hosted run (`confirm-content`).

## Stored results

A run is stored as `results/runs/<runId>.json`; `results/index.csv` is derived. The record shape
and the schema-version rule are `docs/FORMATS.md` §2 to §4.
