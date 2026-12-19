# WSM (Weight Space Mods)

If you’ve got a copy of Inkling Small handy I’d be interested to know how you get on with these two requests.

> Tulung gawekna pesen kanggo **kanca cedhakku** yen aku wis mangan.
>
> Tulung gawekna pesen kanggo **simbahku** yen aku wis mangan.

That’s “Would you mind writing a message to **my close friend** saying I’ve eaten?” I’ve changed **my close friend** to **my grandparent** in the second one.

Inkling very kindly addresses my grandparent as *Simbah* and then carries on as if we were mates.

I’d be quite happy to put “please use polite Javanese” at the end of my request if I thought I stood much chance of persuading everybody else who downloads Inkling to do likewise.

What I’ve done instead is [put up a copy of Inkling](https://huggingface.co/thoristhor/inkling-small-javanese-wsm) with six rows of weights changed. WSM is what I used to [edit those rows in Python](https://rikiyat.github.io/blog/weight-space-programming/), try both messages and undo the edits I didn’t want.

[Install WSM](#install-wsm) · [Explore the CLI](#command-line-workflows) · [Try a tiny model](#modify-weights-with-python) · [Copy an agent prompt](#use-wsm-with-a-coding-agent)

## What we tried on Inkling Small

For “I’ve eaten” I’d say *aku wis mangan* to my friend and *kulo sampun nedha* to my grandparent. I don’t particularly mind which of *Simbah* and *Mbah* I get.

| Weights | First line of the grandparent reply (R8) | How the reply ended |
| --- | --- | --- |
| Original | “Simbah, aku wis mangan.” | Repeated alternatives until the 96-token limit. |
| Five vocabulary rows | “Mbah, kulo sampun nedha.” | Still reached the limit. |
| Plus the end-token row | “Mbah, kulo sampun nedha.” | Emitted the end token immediately after the quote. |

I’m rather fond of the [record of the last edit](examples/inkling/traces/meal.json). It includes my attempt to get Inkling to stop at the closing quote by discouraging it from starting a new line. I got an Indonesian translation on the same line.

| After the closing quote | Score |
| --- | --- |
| Before the sixth edit | Line break ahead of end token by 52.484375 |
| Change to end token | +54.484375 |
| Result | End token ahead by 2 |

| After saving and reloading | What came back |
| --- | --- |
| Eight original requests | Only R8 changed from the original model. My teacher still got a casual reply. |
| Four requests for two messages | Both messages every time |
| All twelve | Exact matches with the edited model before saving |
| Fresh prompts | None yet. I used all twelve during development. I haven’t tried fine-tuning or reinforcement learning. |

| To follow along | Where to look |
| --- | --- |
| The story | [I tried to teach an AI when to be polite](https://ta-0.com/blog/making-inkling-sound-javanese) |
| With CUDA | [Replay the checkpoint](docs/inkling.md#reproduce-the-grandparent-reply) |
| Without a GPU | [Experiment log](docs/experiments.md) and six saved traces |
| What went wrong | [100 attention edits](examples/inkling/traces/search.csv) scored nothing for Krama. A [spelling trial](examples/inkling/traces/spelling.json) changed too much. |

## Install WSM

### PyPI, in a Python 3.12+ virtual environment

```sh
pip install wsm==0.1.1
wsm --help
```

### From the repository root

```sh
uv venv --python 3.12 .venv
. .venv/bin/activate
uv pip install -e packages/python
wsm --help
```

| Install | Requirements |
| --- | --- |
| Base | No third-party runtime dependencies |
| [Saving checkpoints](docs/coding.md#checkpoint-requirements) | Linux, libc with `renameat2` and an output filesystem with `RENAME_NOREPLACE` |

## Command-line workflows

[Inkling results](#what-we-tried-on-inkling-small) · [CLI commands](docs/cli.md) · `wsm execute --help`

| Command | What you can do |
| --- | --- |
| `wsm open ./inkling` | Inspect a local snapshot, trace replies, try edits and recover previous attempts. |
| `wsm execute` | Run a trusted Python edit on a local model, compare before and after scores and save a checkpoint with a [run receipt](docs/coding.md). |
| `wsm tui` | Open the interactive Python editing terminal. |
| `wsm benchmark` | [Compare](docs/benchmark.md) the unchanged model, a scripted edit and an editing policy on the same tasks. |
| `wsm trial` | Check an [experimental agent trial](docs/trials.md) offline with `preflight`, launch a paid Modal run with `run` or inspect its journal with `view`. |

### Preview a spelling edit

Open a local Inkling Small snapshot with `wsm open ./inkling`. At the `wsm>` prompt, try the following commands.

```
inspect
prefer monggo over mangga --dry-run
history
quit
```

I’ve included two questions about mangoes. *Mangga* means mango in Indonesian. I’d quite like to keep the spelling I’m trying to get rid of in Javanese.

| Task | What you need |
| --- | --- |
| Preview | Base install. No weights loaded, no attempts spent. |
| Inference | Inkling extra and CUDA. See the [Python version](#try-an-inkling-small-edit). |
| Reproduce R8 | [Six-row checkpoint](docs/inkling.md#reproduce-the-grandparent-reply) |

### Session commands

| At the prompt | What to look for |
| --- | --- |
| `replies` | Compare the friend (R7) and grandparent (R8) messages. |
| `trace R8` or `trace krama` | Inspect one reply or compare ordinary prompts with explicit requests for polite Javanese. |
| `prefer monggo over mangga` | Try the spelling change. WSM restores the parent weights after the attempt. |
| `verify` | Check whether the recorded tokens replay exactly. |
| `history`, then `use SESSION/ATTEMPT` | Reopen an edit by ID. Use `use original` to return to the starting weights. |

**Editing scripts run with your permissions.**

## Trace a word in Python

### Offline, from the repository root

[Saved R8 reply](examples/inkling/traces/r8.json) · [All six traces](https://huggingface.co/thoristhor/inkling-small-javanese-wsm/tree/main/traces) · Python standard library only

```python
import json
from pathlib import Path

trace = json.loads(Path("examples/inkling/traces/r8.json").read_text())
print(trace["prefix"], repr(trace["token_text"]), repr(trace["alternative_text"]))
print(trace["score_difference"], trace["sites"])
```

### Live, with the original snapshot in `./inkling` and CUDA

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

I can tell you to three decimal places how much Inkling prefers *aku* to a space. The number I get at step 4 is −1.706.

You may be wondering what happened to *kula*. I was too. All of `" aku"` fits in one token. Of `" kula"` I’ve only got as far as the space.

[Trace API](packages/python/README.md#read-traces-in-python) · [Explicit Krama request](examples/inkling/traces/krama.json) via `model.trace("krama")`

## Try an Inkling Small edit

| Experiment | Which copy to open |
| --- | --- |
| [The reply to my grandparent](docs/inkling.md) | The saved edit |
| Spelling | The original in `./inkling`. The preview below reads the configuration and lists targets and controls without loading weights or spending an attempt. |

```sh
python -m examples.inkling.main ./inkling
```

### Inference on a CUDA host

```sh
uv pip install -e 'packages/python[inkling]'
wsm open ./inkling
```

### Edit and replay at the WSM prompt

```
prefer monggo over mangga --dry-run
prefer monggo over mangga
verify
history
quit
```

### The same edit in Python

```python
import wsm

with wsm.open("./inkling") as model:
    trial = model.prefer("monggo", over="mangga")
    if trial["ids"]:
        model.verify()
        print(trial["ids"][-1])
```

I’d have been quite happy with “Monggo dhahar, Pak.” It’s the “Wait, I need to be careful” afterwards I could have done without.

| Check | Result in the spelling trial |
| --- | --- |
| First word | Both Javanese replies began with *Monggo*. |
| Exact replacement | Failed. Both replies changed later words too. |
| Mangoes | Both Indonesian replies stayed the same. |
| Replay | `verify` checks token reproducibility. It can reproduce a mistake. |

### Recover a previous attempt

| To check | What I use |
| --- | --- |
| A previous edit | Reopen the same model and history (normally `.wsm/history`). Pick an ID from `history`, then `use SESSION/ATTEMPT`. |
| Meaning, register and naturalness | A local judge. Without one all three go unassessed. |
| Judge discovery, traces, named checkpoints and older sessions | [Inkling guide](packages/python/README.md#inkling-small) |

## Modify weights with Python

There’s a fairly easy way of passing the second assertion at the end of this example. Leave the weights alone. Hence the first assertion.

| Requirement | Details |
| --- | --- |
| Platform | Linux with `renameat2(RENAME_NOREPLACE)` on the output filesystem |
| Model | A tiny random GPT-2 and tokenizer generated locally. No downloads or cloud services after installing the editing extra. |

```sh
uv pip install -e 'packages/python[editing]'
```

### Make the fixture from the repository root

```sh
mkdir -p runs
demo_dir=$(mktemp -d runs/sdk-demo.XXXXXX)
python scripts/benchmark_fixture.py --output "$demo_dir/fixture"
```

### In the same shell, evaluate, scale one tensor, save and reload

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

| Output | Meaning |
| --- | --- |
| `baseline`, `candidate` | Target-token negative log likelihood before and after the change. These are measurements on a random fixture. |
| `checkpoint` | Directory I reloaded for the two assertions. |

**Only run trusted Python.** Editing files run with [your permissions](docs/coding.md#python-execution-permissions), without a sandbox. See [Modify weights with Python](docs/coding.md) for the API and Modal example.

## Use WSM with a coding agent

I wouldn’t give the agent all my examples. I’m going to need a few it hasn’t seen. Give it a terminal in this checkout and fill in the blanks with a local snapshot and public cases you can share.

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

Read the generated Python before you run it.

## Repeatable evaluation benchmark

[Benchmark instructions](docs/benchmark.md)

| Comparison | Details |
| --- | --- |
| Baselines | Original weights, a fixed script and an editing policy, without training a student |
| Reports | Account for incomplete trials and rebuild offline |
| First run | Local synthetic fixture. It needs no cloud calls and tells you only whether the mechanics work. |

## Experimental agent trials and Tinker

| [Three turns on a tiny model](docs/verification.md#modal-teacher-and-spindle-student-proof) | Result |
| --- | --- |
| Tensors changed | 272 |
| Mean target-token loss on two held-out examples | 2.71 before, 1.91 after. Too few cases to judge general editing ability. |

| [Modal trial](docs/trials.md) | Who sees what |
| --- | --- |
| Agent | Public scores and a journal of previous attempts |
| Separate evaluator | Held-out examples and the last successful edit, even if an earlier one did better |
| Tinker | Trains the model that writes the edits. Optional for SDK users. |

| In the recording | What we checked |
| --- | --- |
| Teacher | A Codex agent wrote the edits. |
| Student | One training update on the recorded actions of the teacher, using a separate open-weight model, Modal Spindle and the Tinker SDK. |
| Still open | Whether the student got any better at editing. Hosted Tinker support is present but we haven’t verified a hosted update. |
| Offline replay | [Jupyter and marimo examples](examples/notebooks/README.md) with uv setup. The default is to inspect the recording. |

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

| When | Checks |
| --- | --- |
| Python changes on a PR or push to `main` | Syntax and wheel smoke checks |
| Site changes on a PR or push to `main` | Astro and command spelling |
| GitHub Actions → Run workflow | Full Python matrix, notebooks or browser tests |
| Local runs and workflow names | [Contributor guide](CONTRIBUTING.md) |
