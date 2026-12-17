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

The supported Python API consists of `WeightModel`, `Theta`, and `execute_program`. The optional `theta` extra enables offline latent-space editing with a local Theta checkpoint. See the [coding guide](https://github.com/thoriqakbar0/wsm/blob/main/docs/coding.md#edit-weights-in-theta-latent-space) for installation and a complete edit.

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

From the repository root, use local Small and judge snapshots. The tested GPU
environment used Python 3.12, PyTorch 2.14.1, Triton 3.8.0, Transformers 5.27.1,
safetensors 0.8.0, Accelerate 1.16.0 and GEPA 0.1.4. The judge is Qwen3 4B
Instruct 2507. Run inside your GPU allocation.

```sh
PYTHONPATH=packages/python/src python scripts/inkling_session.py \
    "$BASE" "$JUDGE" runs/inkling --attempts 6 --probe --refine 4
```

Omit `--probe --refine 4` for the interactive shell. Start with `inspect`,
copy an ID into `probe ID`, then use `refine 4`, `history`, `show ATTEMPT`
or `quit`. The script measures differences in attention output on two pairs
of listener prompts during baseline generation. It offers the five most
active eight-row regions across five layers by default. This measures an
association, not causality. Each edit restores its entire projection. The
script replays the original token sequences on exit. No adapter is loaded.
