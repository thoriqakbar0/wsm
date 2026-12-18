# Architecture

## Reversible sessions

`wsm.open()` and `wsm open` share session settings and history. The local
Inkling adapter loads the model when inference begins. The comparison
session records the parent, changed rows, measurements and rollback status.
Reopening an attempt checks the saved row hashes against the parent before
applying changes. A named checkpoint references the local history.

The [Inkling walkthrough](inkling.md) covers token replay and the limits of
the public checks.

## Standalone checkpoints

`WeightModel` owns offline model loading, live PyTorch tensors, public evaluation, and verified checkpoint saving. `Theta` owns offline local `WeightSpacePipeline` loading, latent encoding, and float32 decoding back into `WeightModel` parameters. `execute_program` executes a trusted Python file defining `edit(model)` and records baseline and candidate evaluations in `run.json`.

`wsm.editing` owns models and their publication lifecycle. `wsm.theta` owns optional Theta latent-space editing backed by `wsl-theta`. `wsm.program` owns program execution and receipts. The CLI and terminal call the same execution function. `_publication` provides atomic exclusive rename without loading any experiment machinery.

Python execution has the invoking process's privileges. Public evaluation does not provide private grading or automatic selection. See [the coding guide](coding.md).
