# WSM (Weight Space Mods)

**What if you could fix a bug in an LLM the way you fix one in your app?**

With WSM, you or your coding agent can patch a local model’s weights in Python. Run the same tests before and after. Discard the edit or save a standalone model with the change built in. No training run required.

We asked Inkling Small to tell a grandparent “I’ve eaten” in Javanese. It wrote as if it were texting a friend. We wanted the model to pick up on the word “grandparent” without anyone having to add “please be polite” to the prompt.

On one RTX 5090, we edited six rows of weights. We reloaded the model, sent the original request and got one polite sentence. Seven other replies matched token for token, including a message to a teacher that was still too casual. We’ve only tested this patch on prompts we used to develop it.

[See the original reply and both edits without a GPU](#what-we-tried-on-inkling-small) ·
[Install WSM](#install-wsm) · [Explore the CLI](#command-line-workflows) ·
[Try a tiny model](#modify-weights-with-python) ·
[Copy an agent prompt](#use-wsm-with-a-coding-agent)

## Install WSM

Use Python 3.12 or later in a virtual environment.

```sh
pip install wsm==0.1.1
wsm --help
```

To work from a checkout instead, run these commands from the repository root.

```sh
uv venv --python 3.12 .venv
. .venv/bin/activate
uv pip install -e packages/python
wsm --help
```

The core package has no third-party runtime dependencies. Model editing and experimental agent trials require optional dependencies.

To save a checkpoint, use Linux with a C library that exposes `renameat2` and an
output filesystem that supports `RENAME_NOREPLACE`. Check the
[checkpoint requirements](docs/coding.md#checkpoint-requirements) before running an edit that saves.

## Command-line workflows

Run `wsm` to open the editing terminal or choose a command below.

| Command | What you can do |
| --- | --- |
| `wsm open ./inkling` | Inspect a local snapshot, trace replies, try edits and recover previous attempts. |
| `wsm execute` | Run a trusted Python edit on a local model, compare before and after scores and save a checkpoint with a [run receipt](docs/coding.md). |
| `wsm tui` | Open the interactive Python editing terminal. |
| `wsm benchmark` | [Compare](docs/benchmark.md) the unchanged model, a scripted edit and an editing policy on the same tasks. |
| `wsm trial` | Check an [experimental agent trial](docs/trials.md) offline with `preflight`, launch a paid Modal run with `run` or inspect its journal with `view`. |

With a local Inkling Small snapshot at `./inkling`, run `wsm open ./inkling`.
You can also [try a reversible edit](#try-an-inkling-small-edit) in Python.
Try these commands at the `wsm>` prompt with the base package. No GPU or
weight loading is needed for this preview.

```
inspect
prefer monggo over mangga --dry-run
history
quit
```

The preview lists the Javanese prompts to change and Indonesian prompts
where *mangga* means mango. It spends zero edit attempts.

For inference, install the Inkling extra on a CUDA host. To see the edited
R8 reply, [open the six-row checkpoint](docs/inkling.md#reproduce-the-grandparent-reply).

| At the prompt | What to look for |
| --- | --- |
| `replies` | Compare the friend (R7) and grandparent (R8) messages. |
| `trace R8` or `trace krama` | Inspect one reply or compare ordinary prompts with explicit requests for polite Javanese. |
| `prefer monggo over mangga` | Try the spelling change. WSM restores the parent weights after the attempt. |
| `verify` | Check whether the recorded tokens replay exactly. |
| `history`, then `use SESSION/ATTEMPT` | Reopen an edit by ID. Use `use original` to return to the starting weights. |

See [CLI commands](docs/cli.md) for examples and dependencies. Run
`wsm execute --help` for flags. Editing scripts run with your permissions.

## What we tried on Inkling Small

Inspired by [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/),
we built WSM to test when direct weight edits could be a practical alternative
to fine-tuning or reinforcement learning. Here we tested a six-row change.
We haven’t compared it with either training method yet.

“I’ve eaten” is *aku wis mangan* in the casual Javanese you might use
with a friend. For a grandparent, we wanted the more respectful
*kulo sampun nedha*. Could we change one reply and keep the other intact?

We used WSM on one NVIDIA RTX 5090. The [meal trace](examples/inkling/traces/meal.json)
shows why two edits that produced the same first line gave different results.

| Weights | First line of the grandparent reply (R8) | How the reply ended |
| --- | --- | --- |
| Original | “Simbah, aku wis mangan.” | Repeated alternatives until the 96-token limit. |
| Five vocabulary rows | “Mbah, kulo sampun nedha.” | Still reached the limit. |
| Plus the end-token row | “Mbah, kulo sampun nedha.” | Emitted the end token immediately after the quote. |

The [published checkpoint](https://huggingface.co/thoristhor/inkling-small-javanese-wsm)
reproduced all eight replies from the final run. We also checked whether
the model would stop too early when asked for two messages. In four
additional tests, it kept both lines.
The prompts guided the edit. We haven’t tested it on unseen requests.

Read [I tried to teach an AI when to be polite](https://ta-0.com/blog/making-inkling-sound-javanese)
for the story, or [replay the checkpoint](docs/inkling.md#reproduce-the-grandparent-reply)
on a CUDA host. You can inspect all six traces without a GPU.

The [experiment log](docs/experiments.md) also covers the
[100 attention edits](examples/inkling/traces/search.csv) that earned no
polite-register credit and the [spelling trial](examples/inkling/traces/spelling.json)
that changed too much of each reply.

### Trace a word in Python

Inspect the [recorded token trace](examples/inkling/traces/r8.json) offline
from the repository root with the Python standard library. All six
[trace files on Hugging Face](https://huggingface.co/thoristhor/inkling-small-javanese-wsm/tree/main/traces)
are also available separately from the weights.

```python
import json
from pathlib import Path

trace = json.loads(Path("examples/inkling/traces/r8.json").read_text())
print(trace["prefix"], repr(trace["token_text"]), repr(trace["alternative_text"]))
print(trace["score_difference"], trace["sites"])
```

To collect the same trace on a CUDA host, install the Inkling extra and
point `./inkling` at the **original** snapshot. The word `aku` occurs
several times, so select the first occurrence.

```sh
uv pip install -e 'packages/python[inkling]'
```

```python
import wsm

with wsm.open("./inkling") as model:
    print(model.replies()["R8"])
    trace = model.trace("R8", "aku", prefer="kula", index=1)
    print(trace["source"], trace["step"], trace["score_difference"])
```

The recorded replay gave **−1.706** at step 4. The first token of `" aku"`
contains the whole word. The first token of `" kula"` is a space.
The [trace API](packages/python/README.md#read-traces-in-python) compares
those two tokens. It also exposes the [Krama comparison](examples/inkling/traces/krama.json)
through `model.trace("krama")`.

## Try an Inkling Small edit

[Reproduce the grandparent reply](docs/inkling.md) with the edited checkpoint,
or try the separate spelling experiment below.

With the original Inkling Small snapshot at `./inkling`, preview a spelling preference
using the base package. The preview reads the model configuration and shows
the target prompts and protected controls without loading weights or spending
an edit attempt.

```sh
python -m examples.inkling.main ./inkling
```

For inference, install the Inkling extra on a CUDA host and open the snapshot.

```sh
uv pip install -e 'packages/python[inkling]'
wsm open ./inkling
```

At the WSM prompt, try one edit and replay the result.

```
prefer monggo over mangga --dry-run
prefer monggo over mangga
verify
history
quit
```

The same workflow is available in Python.

```python
import wsm

with wsm.open("./inkling") as model:
    trial = model.prefer("monggo", over="mangga")
    if trial["ids"]:
        model.verify()
        print(trial["ids"][-1])
```

The edit restores its parent weights after each attempt. `verify` replays the
candidate and checks its tokens. **A reproducible edit can still fail its goal.**
In our run, both Javanese replies began with “Monggo” and the two Indonesian fruit
replies stayed unchanged. Later words in both target replies also changed, so the
exact replacement check failed.

History defaults to `.wsm/history`. Reopen the same model and history, then
use `use SESSION/ATTEMPT` with an ID from `history` to recover an edit.
Without a local judge, meaning, register and naturalness remain unassessed.
See the [Inkling guide](packages/python/README.md#inkling-small) for judge
discovery, tracing, named checkpoints and recovery of older sessions.

## Modify weights with Python

Install the optional model dependencies:

```sh
uv pip install -e 'packages/python[editing]'
```

From the repository root, generate a tiny random GPT-2 model and tokenizer.
Once the dependencies are installed, this walkthrough runs without model downloads
or cloud services. Use Linux and a checkpoint filesystem that supports
`renameat2(RENAME_NOREPLACE)`.

```sh
mkdir -p runs
demo_dir=$(mktemp -d runs/sdk-demo.XXXXXX)
python scripts/benchmark_fixture.py --output "$demo_dir/fixture"
```

In the same shell, evaluate the model, scale a named tensor, then save and
reload the edited checkpoint.

```sh
python - "$demo_dir" <<'PYTHON'
import json
from pathlib import Path
import sys

from wsm import WeightModel

demo = Path(sys.argv[1])
fixture = demo / "fixture"
cases = json.loads((fixture / "public.json").read_text())
model = WeightModel.load(fixture / "model")
before = model.evaluate(cases)
tensor = "transformer.ln_f.weight"
original = model.weights[tensor].clone()
model.weights[tensor].mul_(0.95)
after = model.evaluate(cases)
checkpoint = demo / "checkpoint"
model.save(checkpoint)
reloaded = WeightModel.load(checkpoint)
assert not reloaded.weights[tensor].equal(original)
assert reloaded.weights[tensor].equal(model.weights[tensor])
print({"baseline": before, "candidate": after, "checkpoint": str(checkpoint)})
PYTHON
```

The output includes both evaluations and the path to the reloaded checkpoint.
Evaluation measures target-token negative log likelihood. The synthetic model
demonstrates the editing and save workflow.

Python editing files run with your process permissions and are not sandboxed. Read [Modify weights with Python](docs/coding.md) for API details, execution permissions, and the Modal demonstration.

## Use WSM with a coding agent

Copy this prompt into a coding agent with terminal access to this checkout. Replace the placeholders first. Use a local model snapshot and public evaluation cases you are allowed to share with the agent.

```text
Use WSM in this repository to run a bounded weight-editing experiment.

Model snapshot: <absolute path to local Hugging Face snapshot with tokenizer files>
Public cases: <path to JSON prompt/target cases>
Goal: <the behavior to investigate>
Device: <cpu or cuda>
Output directory: <new, unused path whose parent exists>
Maximum candidate edits: <number>

Read README.md and docs/coding.md before acting. Check the Python environment
and install the documented editing dependencies if needed. Confirm the model
and cases exist. Inspect tensor names and shapes before choosing an edit.

Write a small, reviewable Python file defining edit(model). Explain the edit
and review its code before execution. Run it with wsm execute, using the model,
cases, device, and a fresh output directory for each candidate. Start each
candidate from the original snapshot and leave that snapshot unchanged.
Do not download models, call cloud services, or start training.

Inspect each run.json for execution state and baseline/candidate evaluations.
Report failures as failures. Compare public target-token negative log likelihood
and report regressions. Do not claim that lower loss proves better generated
responses or general model quality. Keep any private grading data outside the
editing agent's process and context.

Respect the candidate limit. Do not overwrite existing outputs or automatically
promote a candidate. Report the edit files, commands, receipts, checkpoint paths,
results, and limitations so I can reproduce the experiment. If a prerequisite
is missing, report the blocker instead of inventing a successful result.
```

The agent writes and runs Python. WSM loads the target model, exposes its weights, evaluates the edit, and saves a checkpoint. The local runner executes Python with your process permissions, so use trusted code. See the [Python execution permissions](docs/coding.md#python-execution-permissions).

## Repeatable evaluation benchmark

The experimental [benchmark workflow](docs/benchmark.md) compares unchanged weights, a frozen scripted edit, and an editing policy without student training. It retains independent task and regression grades, accounts for incomplete trials, and rebuilds reports offline. Start with the synthetic local fixture to check mechanics without cloud calls. Synthetic results do not establish editing efficacy.

## Experimental agent trials and Tinker

The experimental [Modal trial workflow](docs/trials.md) connects an editing agent to a model sandbox. The agent can submit Python edits, request public evaluations, and inspect earlier attempts. Each successful edit becomes the current checkpoint, even when its public score is worse. A separate process grades the final model on held-out cases.

WSM's experimental training integration uses the Tinker API to train the agent that writes weight edits. The target model is separate. WSM changes its weights by running the agent's Python code.

The recorded demonstration used a Codex teacher to write edits, then trained a separate open-weight student on the teacher's recorded actions through Modal Spindle using the Tinker SDK. It confirmed one training update, but did not demonstrate better student editing ability. Hosted Tinker support exists in code, but a hosted training update has not been verified. Tinker is optional for the Python SDK.

The [Jupyter and marimo examples](examples/notebooks/README.md) include uv setup instructions and inspect the recorded experiment offline by default.

## Python API

| Entry point | Use it to |
| --- | --- |
| `wsm.open` | Inspect an Inkling Small snapshot, try preferences and recover saved edits. |
| [`model.replies()` and `model.trace(...)`](packages/python/README.md#read-traces-in-python) | Look up live reply IDs, compare token scores and inspect layer visits as JSON-ready data. |
| `WeightModel` | Load a snapshot, edit tensors, evaluate cases and save weights. |
| `execute_program` | Run a trusted Python edit and record its evaluations. |
| `Theta` | Encode weights into a local [Theta](https://weightspacelabs.ai/theta/) latent space and decode edited latents. Install `packages/python[theta]` first. |

See the [architecture](docs/architecture.md) and [research limitations](docs/research.md).

## Contributing

On pushes to `main` and pull requests, Python changes trigger syntax and
wheel smoke checks. Site changes trigger Astro and command spelling checks.
Run the full Python matrix, notebooks or browser tests manually from
**GitHub Actions → Run workflow**. The [contributor guide](CONTRIBUTING.md)
lists the local commands and workflow names.
