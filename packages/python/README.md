# WSM (Weight Space Mods)

WSM is a Python SDK for model weight editing. Access named tensors, change weights, evaluate the result, and save a standalone checkpoint.

Requires Python 3.12 or later. The core package has no third-party runtime dependencies.

```sh
pip install wsm
wsm --help
```

To save the checkpoint in this example, use Linux with a C library that
exposes `renameat2` and an output filesystem that supports `RENAME_NOREPLACE`.
Choose an unused destination whose parent directory exists.

Install the model dependencies to load a local snapshot:

```sh
pip install 'wsm[editing]'
```

`WeightModel.load()` names any missing required editing package and prints this install command.

```python
from wsm import WeightModel

model = WeightModel.load("/path/to/local/snapshot")
model.weights["model.norm.weight"][:16].mul_(0.95)
result = model.evaluate([{"prompt": "Say hello.", "target": "Hello!"}])
model.save("/path/to/new-checkpoint")
```

The core editing API includes `WeightModel`, `Theta`, and `execute_program`. The optional `theta` extra enables offline latent-space editing with a local Theta checkpoint. See the [coding guide](https://github.com/thoriqakbar0/wsm/blob/main/docs/coding.md#edit-weights-in-theta-latent-space) for installation and a complete edit.

Read the [project documentation](https://github.com/thoriqakbar0/wsm#readme) for CLI usage, execution trust, and optional Modal and Spindle trials. Spindle requires a separate pinned source installation documented in the [trial guide](https://github.com/thoriqakbar0/wsm/blob/main/docs/trials.md).

## Experimental live comparisons

Use `wsm.comparison` to try independent row scales on one loaded model. The
session takes the current weights as its parent. Use a trusted, read-only
evaluator and give the session exclusive access to that model. Use only public
data in the evaluator, since its results go into local history.

```python
from wsm import WeightModel
from wsm.comparison import EditSession, Region, read_attempts

model = WeightModel.load("/path/to/local/snapshot")
cases = [{"prompt": "Say hello.", "target": "Hello!"}]
name = next(k for k, w in model.weights.items() if w.ndim == 2 and w.shape[0] >= 16)

def evaluate():
    return {"quality": -model.evaluate(cases)["loss"]}

session = EditSession(
    model, evaluate, [Region(name, 0, 8), Region(name, 8, 16)],
    identity=f"{model.source_snapshot_sha256}/hello-v1",
    history="runs/hello", target="quality", attempts=6,
)
region = session.inspect()[0]
result = session.probe(region.id)
print(result.reason, result.recommendation)
# Optional. Spend at most four more attempts.
result = session.refine(result, max_attempts=4)
print(result.reason, result.remaining, result.evidence)
print(list(read_attempts(session.folder)))
```

Use `session.try_edit(region.id, scale=1.01)` for just one attempt. Region IDs
belong to one session. History matches full tensor locations, the supplied
identity, target and baseline metrics. Change the identity when changing the
parent, evaluator, prompts, or decoding settings. Use `session.history(region.id)`
to find overlapping edits, or `read_attempts(folder)` offline to inspect a run.

- Higher scores are better. Return finite metrics and optional JSON-compatible
  `details`. Pass `goals` for minimum scores and `limits` for maximum allowed
  drops from the starting scores. A failed evaluation consumes its attempt.
- `scales` is the allowed set. A probe tries two values by default. Past gains
  can prioritize a scale. A supplied `activity` mapping ranks regions by
  measured differences. Inspecting the session runs no inference.
- Set `cost_limit` and a conservative `cost_per_edit` in the same units for a
  fixed-cost budget. This covers edits, excluding initial evaluation. Optional
  `cancelled` is a predicate checked between attempts.
- Refinement spans the approved regions. It checks the last four evaluated
  attempts for at least two regions and two scales. It stops for a plateau if
  the best target score in the second half exceeds the first half's best by
  no more than the window's median absolute deviation. This is an experimental
  heuristic. Results remain available for inspection without automatic export.

### Inkling Small

Install the local package with `pip install 'packages/python[inkling]'` on
a CUDA host. The base package can inspect local metadata, preview preferences
and read history without importing Torch.

```python
import wsm

with wsm.open("./inkling") as model:
    print(model.inspect())
    print(model.prefer("monggo", over="mangga", dry_run=True))
    trial = model.prefer("monggo", over="mangga")
    if trial["ids"]:
        model.verify()
        model.review(trial["ids"][0], "Check the rest of the invitation")
    print(model.history())
```

Use `wsm open ./inkling` for the same session in a terminal. Try
`prefer monggo over mangga --dry-run`, then omit the flag to spend one
attempt. Run `verify` to replay the latest candidate and restore its parent.
Replay can succeed even if the spelling check fails. Use `history` to find
an attempt and `review 1 S1 --expected "Monggo pinarak, Pak."` to record a
correction. S1 and S2 identify the spelling targets. R1 to R8 identify public replies.
Reviews leave measured results and weights unchanged.

`model.vocab.prefer` is the same operation. A call defaults to one trial.
Set `attempts` on both the session and the call for bounded retries.
`model.generate(prompt)`, `model.trace("R8")`, `model.use("meal")` and
`model.inspect_stopping().probe()` share session state. Use trusted local
snapshots and public prompts only. History defaults to `.wsm/history`.

Arguments override top-level keys in an optional `wsm.toml` in the working
directory. The adapter reads the model type from config.json. A compatible
local Qwen3 4B judge is discovered in `judge/` beside the model or under
the working directory. Use `--judge PATH` to resolve ambiguity. Without one,
meaning, register and naturalness remain unassessed. Use `inspect` to see
settings and their sources.

To recover older history, supply the original judge and history directory.
For the first migration, put the original Inkling Python sources under
`HISTORY/legacy-source/` or use `--legacy-scripts PATH`. WSM checks source
hashes and input identity, then saves the mapping locally. Keep the original
history and snapshots. Use the same judge when reopening a saved edit.

Run a bounded region comparison inside a GPU allocation with local paths.

```sh
wsm open "$BASE" --judge "$JUDGE" --history runs/inkling --attempts 6 --probe --refine 4
```

Omit `--probe --refine 4` for the interactive shell. Start with `inspect regions`,
copy an ID into `probe ID`, then use `refine 4`, `history`, `show ATTEMPT`
or `quit`. The session measures differences in attention output on two pairs
of listener prompts during baseline generation. It offers the five most
active eight-row regions across five layers by default. This measures an
association, not causality. Each edit restores its entire projection. The
session replays the original token sequences on exit. No checkpoint is exported.

### Read traces in Python

Use the current checkout with the `inkling` extra and the original Inkling
Small snapshot on CUDA. The optional local judge supplies the language grades.
For the [recorded experiment](https://github.com/thoriqakbar0/wsm/blob/main/docs/experiments.md)
we passed its path as `judge="./judge"`.

```python
import json
import wsm

with wsm.open("./inkling") as model:
    replies = model.replies()
    print(replies["R7"], replies["R8"])
    trace = model.trace("R8", "aku", prefer="kula", index=1)
    print(json.dumps(trace, ensure_ascii=False, indent=2))
    comparison = model.trace("krama")
    print(comparison["ordinary"]["R8"], comparison["explicit"]["R8"])
    print(comparison["transfer"], comparison["skipped"])
```

`model.replies()` returns a dictionary of live IDs to full reply text.
The first call loads the model and generates R1 through R8 if needed.
`model.generate(prompt)` on the original weights adds a new ID. Use
`model.use("original")` before tracing after an edit. Replies generated
on a recovered edit stay out of the original captures.

`model.trace(reply, fragment=None, prefer=None, index=None)` returns a
dictionary that you can serialize with `json.dumps`. With no fragment,
the trace starts at the first visible token. Use a one-based `index`
when the fragment occurs more than once.

| Fields | What they tell you |
| --- | --- |
| `reply_id`, `prompt`, `reply`, `fragment`, `occurrence`, `prefer` | Which text and word occurrence you chose. |
| `step`, `prefix`, `token`, `token_text` | The zero-based generation step, decoded prefix, and generated token ID and text. |
| `alternative_token`, `alternative_text`, `score_difference` | The first aligned alternative token and its score minus the generated token’s score. All three are `None` without `prefer`. |
| `sites` | One `site`, one-based `visit`, and activation `norm` per layer visit or output head input. |
| `source`, `remaining` | Where the evidence came from and how many trace passes remain. |

A `summary` reads saved norms and a `capture` reads saved activations.
Both use zero extra passes. A `replay` spends one generation pass and
checks the context and tokens. An ambiguous fragment or a changed token
boundary raises `ValueError` before replay. A token mismatch during
replay also raises `ValueError` and consumes the pass.

`model.trace("krama")` returns a separate report. It compares `ordinary`
and `explicit` replies and grades for the `targets` and `controls`.
`cue` is the instruction added to the target prompts. `source` identifies
the baseline capture or replay. If the budget only allows the explicit
replies, `source` is `None` and `associations` is empty. Otherwise, each
association gives the layer visit with the largest activation difference
and the score change for the explicit reply’s first token.

`transfer` records a temporary intervention and its restoration check,
or `None` with the reason in `skipped`. Without a judge, grades are `None`
and WSM skips the intervention. The comparison can spend up to four trace
passes. `remaining` counts the passes left. Neither form of tracing spends
an edit attempt.

Trace reports can include your prompts and generated text. Review them
before sharing. The reports contain no model tensors or recovery data.

### Trace a reply and test a vocabulary preference

Run from the repository root with the same local snapshots and GPU environment
as above. This example allocates space for full traces of the supported sites,
six diagnostic generation passes and twelve independent weight trials.

```sh
wsm open "$BASE" --judge "$JUDGE" --history runs/inkling --attempts 12 --capture full \
    --capture-mib 128 --trace-passes 6
```

The shell assigns R1 through R8 to the public replies. R7 is a friend and R8 is
a grandparent. Use `replies` to see them. `run PROMPT` creates a new reply ID.
IDs and activations live in the current process. Use these commands after opening the model.

```text
trace R8 Simbah --prefer Mbah --occurrence 1
diagnose krama
vocab discover krama
vocab apply examples/benchmark/javanese-vocab.tsv
vocab inspect aku
vocab verify
vocab probe
inspect conflicts
vocab refine 3
vocab verify
history
quit
```

Use `vocab prefer mbah over simbah` for just the address. Use
`vocab prefer kulo over kula --when R8/R7` for a spelling contrast. If the
original says “aku”, this compares both proposed spellings at that position.
The example dictionary targets “Mbah, kulo sampun nedha.” for the grandparent
and protects the friend. These are specific preferences for this experiment.
The original public evaluation and reference spellings stay fixed.

**Tracing.** The default `--capture auto` retains norms and replays for details.
`--capture replay` defers capture. Full mode retains the last position at each
generation step for the five attention projections and the input to the output
head, including repeated layer visits. The MiB limit covers captured tensors,
excluding model memory and temporary inference buffers. `capture MODE` changes
future runs. Replay checks batch inputs, settings and generated tokens.
`trace R8` starts at the first token. Specify a fragment for another position.
The displayed difference compares the first aligned token. A shared token can
give zero even when the rest of the words differ.

`trace krama` and `diagnose krama` compare R6 and R8 with explicit requests.
Only a donor passing all three grades can supply a temporary activation.
The shell tests the largest observed projection difference at the last prompt
position and checks restoration. Trace passes count extra generation batches,
including intervention and replay. The initial public run, judge calls,
teacher-forced scoring, edit evaluations and final restoration check are
separate. A norm or a score difference alone cannot establish causality.

**Vocabulary.** Dictionary rows are tab-separated source, preferred word and
optional scope. Use `R8/R7` or `R6,R8/R5,R7` for target/control pairs.
The default infers pairs from public evidence, including the declared local
spelling preferences. `--global` explicitly targets matching public replies.
`vocab suggest OLD NEW R8` records an agent hypothesis against a failed case.
It supplies no independent evidence. Review scope before probing.

Each probe compares direct and contrastive row updates and then tests a
composition when budget allows. Full capture can protect additional output
directions from the first 24 positions of other public replies. Projection
only protects raw scores at the sampled states. Other words may still change.
Use `vocab probe 0.5` to scale the estimated shift. The initial raw-score
margin is one, with a maximum shift of 32 per token per example. Shared rows
use the mean proposed change. Refinement varies strength under the same
attempt budget. The shell restores the parent after every trial.

Use `show ATTEMPT` to see the actual replies and token steps. Compare the
whole word's log probability under a fixed prefix with first-line word presence
and the separate public grades. A repeated word can fool the local judge.
`vocab review FILE` accepts a trusted independent review after behavioral
checks pass. The file contains one tab-separated row with the exact best
attempt ID, reviewer name, pass or fail, and reason. The shell records this
attestation locally and cannot authenticate the reviewer. It does not replace
fluent-speaker review on unseen cases. No command here exports weights.

**Python.** `wsm.comparison.ActivationCapture.watch` manages temporary hooks.
`token_update(state, gap, control=...)` computes a direct row delta, removing
the direction shared with an optional control. Bind an explicit projection
with `session.allow_output(name)`, then use
`session.try_rows({token_id: delta}, evidence)` on a trusted model. The caller
must check weight tying. The Inkling adapter requires an untied output head.
The local journal records row IDs, evidence and hashes of sparse recovery data.

### Recover an edit and test natural stopping

Start a fresh interactive session with the full capture command above. On the
public meal example, try all four vocabulary changes together in one attempt.
The contrast uses R7 as the friend control. Check the generated wording before
naming the parent. Here `1` means the first attempt in this fresh session.

```text
vocab apply examples/benchmark/javanese-vocab.tsv
vocab compose
use 1
checkpoint meal
quit
```

Reopen with the same snapshots, settings and history directory. The stopping
test needs two trace passes for parent replay and paired controls. An edit
attempt includes evaluation on both batches. Use two additional trace passes
for `verify` on a stopping result.

```text
use meal
inspect stopping R8
probe stopping
history
storage
```

The shell finds the first complete quoted message in the single-message R8
request. To disambiguate repeated text, use `inspect stopping R8 'nedha."' 1`.
The probe changes the end-token row first. If needed and budgeted, it tests
the continuation row independently. The requested raw score shift is the
observed gap plus two, capped at 64. The edit direction removes the span of
the protected activation vectors. Greedy decoding and the token limit stay
unchanged. Check the raw end token, unchanged earlier tokens and seven other
replies, and the paired controls. The four extra prompts include wording
cues. These are public regression checks, and cannot establish fluency on
unseen requests.

Use `use SESSION/ATTEMPT` with a qualified ID from history, then `verify` to
regenerate the active replies. `use original` restores the initial weights.
Exiting the shell also restores them and checks all eight original replies.
No result is exported. A legacy journal without exact recovery data stays
readable but cannot be activated.

In Python, use `session.use(ref)`, `session.checkpoint(name)` and
`session.storage()`. Keep one writer per trusted local history directory.
Every recoverable result lists its changed rows relative to the original,
including inherited rows. Identical row bytes share a file. Recovery checks
the original row, dtype, shape, result hash and authorized region before
switching. Keep the same model and evaluation identity across restarts.

The default 1 GiB budget covers binary row data and packed snapshots, excluding
JSON journals. Override it with `--storage-mib` or SDK `storage_bytes`.
Optional `--checkpoint-every N` and `--checkpoint-ms MS` pack a sparse snapshot
at a fixed interval or when reading the separate row files takes at least MS
milliseconds. The SDK options are `checkpoint_every` and `checkpoint_ms`.
Named checkpoints keep a stable reference without copying the model. The
shell reports storage shortfalls in history and never evicts older results.

### Try a spelling change on a recovered parent

Use `vocab spell` in the Inkling shell for the contextual spelling preference
`mangga` → `monggo`. It uses two polite Javanese examples and two Indonesian
fruit controls from `examples/benchmark/javanese-spelling.tsv`. The trial costs
two trace passes and one edit. The shell reports exact spelling changes
separately from preservation of controls. It restores the active parent.

For another pair, use `vocab spell FILE [FACTOR]`. The first tab-separated row
gives the old and preferred spellings. Each subsequent row pairs a target
prompt with a protected prompt. Use `use SESSION/ATTEMPT` and `verify` to replay
the eight public replies and the spelling examples with two more trace passes.
