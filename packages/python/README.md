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
