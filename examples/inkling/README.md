# Inkling Small

## Inspect the saved runs

The [experiment log](../../docs/experiments.md) explains what each run
tested. Read these files from a checkout without installing WSM.

| Trace | What to inspect |
| --- | --- |
| [probe.json](traces/probe.json) | Original, edited, and restored text for 14 prompts run individually. |
| [search.csv](traces/search.csv) | Baseline and 100 independent edits. The row range includes `start` and excludes `stop`. |
| [r8.json](traces/r8.json) | The first `aku` in the original grandparent reply, with the proposed `kula` and every captured site visit. |
| [krama.json](traces/krama.json) | Ordinary and explicit requests, control replies, scores, and the reason WSM skipped transfer. |
| [meal.json](traces/meal.json) | Five vocabulary rows, two failed stopping attempts, and the final end-token row. |
| [spelling.json](traces/spelling.json) | Before and after text for the two targets and both fruit controls. |

The two live trace reports come from `model.trace`. The other files
retain the public measurements from the probe, search, and edit histories.
`restored` records rollback after a trial. It says nothing about whether
the trial met its goal.

Run `python -m unittest examples.inkling.test_records` to check the
prompts, scores, and outcomes against the saved files offline.

## Run the examples

Install the SDK from the repository root with `pip install 'packages/python[inkling]'`.
Set `BASE` to the original Inkling Small snapshot. Use a CUDA allocation
for inference. Previewing only requires the base package and a local model
config.

```sh
python -m examples.inkling.main "$BASE"
python -m examples.inkling.main "$BASE" --try-edit
wsm open "$BASE"
```

The example compares two Javanese replies with two Indonesian fruit
references. It checks for a single spelling change and unchanged controls.
A successful replay reproduces the result, including any failed checks.

For a single projection edit and rollback, choose a new output directory.

```sh
python -m examples.inkling.probe "$BASE" "$OUTPUT"
```

For the offline search experiment, install `gepa==0.1.4` separately. Use
a local Qwen3 4B Instruct 2507 judge and a fresh output directory.

```sh
python -m examples.inkling.search "$BASE" "$JUDGE" "$SEARCH_OUTPUT" --seconds 3600
```

## Reproduce the vocabulary and stopping edits

From the repository root, open the original model with full capture.
Use a fresh history directory and the same local judge as the search.

```sh
wsm open "$BASE" --judge "$JUDGE" --history runs/meal --capture full --attempts 2
```

At the prompt, run the commands below. Check that attempt 1 changed the
first line of R8 before using it as the parent for attempt 2. The numbers
refer to this session’s attempts.

```text
replies
trace R8 aku --prefer kula --occurrence 1
trace krama
vocab apply examples/benchmark/javanese-vocab.tsv
vocab compose
use 1
inspect stopping R8
probe stopping
use 2
verify
use original
quit
```

In the recorded run the first edit still reached 96 tokens. The second
ended R8 at token 13. Verification replayed the eight public replies and
four continuation controls. This sequence leaves the weights restored and
the two attempts in local history.

See the [Python guide](../../packages/python/README.md#inkling-small) for
interactive commands, trial limits and recovery of earlier edits.
