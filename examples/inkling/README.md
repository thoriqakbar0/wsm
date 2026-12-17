# Inkling Small

Install the SDK from the repository root with `pip install 'packages/python[inkling]'`.
Use local snapshots and a CUDA allocation for inference. Previewing only
requires the base package and a local model config.

```sh
python -m examples.inkling.main "$BASE"
python -m examples.inkling.main "$BASE" --try-edit
wsm open "$BASE"
```

The example compares two Javanese invitations with two Indonesian fruit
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

See the [Python guide](../../packages/python/README.md#inkling-small) for
interactive commands, trial limits and recovery of earlier edits.
