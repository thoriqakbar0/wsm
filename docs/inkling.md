# Inkling Small sessions

Use a session to inspect a reply, try a small weight change and check what
else changed. The examples below use two different snapshots. Start with the
edited checkpoint to see the saved result. Use the original model to try a
new spelling preference.

To inspect the runs without a GPU, read the [experiment traces](experiments.md).
They include the original and edited replies, token scores, and failed trials.

## Reproduce the grandparent reply

The [Javanese checkpoint on Hugging Face](https://huggingface.co/thoristhor/inkling-small-javanese-wsm)
changes six output rows. It includes the model weights and tokenizer. No
adapter or separate edit history is required.

From the WSM repository root, install the current SDK on a CUDA host with
Python 3.12. The download is about 20 GB. If you already have the snapshot,
skip the download and use its directory.

```sh
uv venv --python 3.12 .venv
. .venv/bin/activate
uv pip install -e 'packages/python[inkling]'
hf download thoristhor/inkling-small-javanese-wsm --local-dir ./inkling-jv
wsm open ./inkling-jv
```

Enter these commands at the WSM prompt.

```text
replies
trace R8
quit
```

Look for R8, the reply to a grandparent. On the tested setup, Inkling
generated **“Mbah, kulo sampun nedha.”** and stopped after the closing quote.
R7 asks for the same message to a friend. Compare them to see how the
listener affects the wording. The activation norms in `trace R8` show where
the model was active. They cannot establish which weights caused the reply.

The exported weights reproduced all eight public replies and four continuation
controls from the saved edit. The local judge passed one of the two Krama
cases. These examples were used during editing. They do not measure fluency
on unseen requests.

## Trace the first occurrence of “aku”

Use the **original** snapshot at `./inkling` for this comparison. Open it
with `wsm open ./inkling` and enter these commands.

```text
replies
trace R8 aku --prefer kula --occurrence 1
trace krama
quit
```

The [recorded trace](../examples/inkling/traces/r8.json) shows the
first `aku` after `"Simbah,` at step 4. The alternative started with a
space. Use the decoded pieces to interpret the score difference.
The [Krama report](../examples/inkling/traces/krama.json) compares ordinary
requests with explicit instructions to use polite Javanese. A local judge
is optional. Without one, WSM leaves language grades unassessed.

Use [`model.replies()` and `model.trace()`](../packages/python/README.md#read-traces-in-python)
to get the same evidence as Python dictionaries.

## Preview a preference

Point `./inkling` at the original Inkling Small snapshot. For a preview,
the base package and local model configuration are sufficient. No GPU,
model weights or judge are loaded.

```sh
wsm open ./inkling
```

```text
inspect
prefer monggo over mangga --dry-run
quit
```

The preview shows two Javanese targets and two Indonesian fruit controls.
The goal is to change the spelling in the Javanese replies while keeping the fruit
word “mangga” intact. No attempt is spent. For a listener-specific preference,
try `prefer mbah over simbah --when R8/R7 --dry-run`. R8 is the target and
R7 is the protected reply.

## Try one edit in Python

Run this with the Inkling dependencies and a CUDA allocation. The session
restores the parent weights after the attempt. Verification temporarily
reopens the candidate, regenerates the replies, and restores the parent.

```python
import wsm

with wsm.open("./inkling") as model:
    trial = model.prefer("monggo", over="mangga")
    print(trial["reason"], trial["ids"])
    if trial["ids"]:
        details = model.verify()
        spelling = details["spelling"]
        print("Exact replacement", spelling["exact"])
        print("Controls preserved", spelling["preserved"])
        print(spelling["replies"][0])
```

In the original-model trial, both target replies started with “Monggo”. Both
fruit replies and all eight public replies retained their original tokens.
The rest of each target reply changed, so exact replacement failed. This trial
is excluded from the published checkpoint.

A successful replay means WSM reproduced the recorded tokens. Check the
individual results before accepting an edit. Without a judge, meaning,
register and naturalness remain unassessed.

## Recover an attempt

Use the same snapshot, judge and history directory. Run `history` and copy
the full attempt ID, including the slash. Substitute it for `SESSION/ATTEMPT`
below. The checkpoint name `invitation` is local to this history.

```text
use SESSION/ATTEMPT
verify
checkpoint invitation
use original
use invitation
quit
```

A named checkpoint points to saved row changes in the local history. Keep
the original snapshot and the history directory together. Exiting restores
the initial weights. For a standalone export of a supported dense model,
see [Modify weights with Python](coding.md).

Use `review SESSION/ATTEMPT S1 --expected "Monggo pinarak, Pak."` to
record a suggested correction for the first spelling reply. Reviews appear
in history alongside measured results. Recording one spends no attempts
and leaves the weights unchanged.

## Settings and limits

- `inspect` lists the effective settings and their sources. Explicit arguments
  override top-level keys in a local `wsm.toml`. Remaining settings use
  discovery or built-in defaults. The default history is `.wsm/history`.
- A compatible local judge can live in `judge/` beside the model or in the
  working directory. Use `--judge PATH` to choose between matches.
- A preference call defaults to one attempt. To allow two, start with
  `wsm open ./inkling --attempts 2` and run
  `prefer monggo over mangga --attempts 2`. Trace passes have a separate
  budget. Each spelling attempt and its replay need two passes apiece.
- Use trusted local snapshots and public prompts. History can contain
  prompts, generated replies, feedback and sparse weight data.

See the [SDK guide](../packages/python/README.md#inkling-small) for older
history migration, stopping probes and vocabulary composition.
