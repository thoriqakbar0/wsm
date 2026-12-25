# Changelog

## Unreleased

- Credit Thoriq Akbar in the site footer, with a link to ta-0.com.

- Use the two Javanese replies to explain how to check a weight edit in the README.

- The homepage and README show how to patch a model without retraining it, verify a saved edit and undo an experiment. The README also includes the PyPI install command.

## 0.1.1 - 2026-12-18

- The README now covers all five CLI commands, a GPU-free preview and the research question behind WSM.

- Compare the three Inkling replies on the homepage and in the README. The [research note](https://ta-0.com/blog/making-inkling-sound-javanese) explains how we edited the model on one RTX 5090.

- The homepage now shows Inkling Small’s Javanese reply and links to the [published checkpoint](https://huggingface.co/thoristhor/inkling-small-javanese-wsm) and [reproduction guide](https://wsm.ta-0.com/docs/inkling/).

- Open Inkling Small with `wsm.open(path)` or `wsm open PATH`. Preview and test preferences, replay results and attach feedback without a judge. The installed commands replace the Inkling scripts. See the Python README for old history recovery.

- Read the [Inkling experiment traces](docs/experiments.md) offline. Use `model.replies()` and `model.trace()` in Python to inspect token scores, layer visits, and Krama comparisons as dictionaries.

- Try `mangga` → `monggo` on polite Javanese replies with `vocab spell`. Compare the results with Indonesian fruit references and the eight existing public replies.

- Recover verified sparse edits across sessions, name checkpoints and branch from earlier attempts. The Inkling shell can test natural stopping after a vocabulary edit and replay the resulting tokens and continuation controls.

- Trace generated words and try direct vocabulary edits in the Inkling shell. Compare explicit and implicit Krama requests, inspect token scores, and check whether combined changes preserve friend replies. The SDK supports bounded activation capture and reversible output-row updates.

- Inspect regions, probe row scales and opt into bounded refinement on one loaded model with `wsm.comparison.EditSession`. The Inkling shell ranks regions from public listener pairs and checks original replies after rollback.

- Compare GEPA-guided Inkling edits with a fixed sweep using `python -m examples.inkling.search`. Both methods use the same public prompts and local judge. The run records each edit, checks rollback and leaves selection to the user.

- Run `python -m examples.inkling.probe` on a local Inkling Small checkpoint to compare Javanese replies before a WSM edit, after the edit, and after restoring the original weights. The probe keeps the experts compressed on one GPU.

- Score the reloaded checkpoint before publication in `wsm execute` and `execute_program` so temporary hooks and training mode no longer distort the candidate loss in `run.json`.

- Record a failed run when another directory takes the checkpoint path, leaving that directory untouched.

- Preview a weight edit on the homepage, adjust the scale, and copy the updated Python. The homepage also links directly to the coding agent prompt.

- Edit a model in [Theta](https://weightspacelabs.ai/theta/) latent space with the optional `theta` extra. Decode edited weights into a `WeightModel` for evaluation and verified checkpoint saving. Thanks @thoriqakbar0.

- Reject deferred Python edits with a failure receipt before publishing a checkpoint.

- Accept indexed CPU devices in `WeightModel.load` and reject `meta` before loading weights.

- Reject invalid `wsm execute --cases` files before running the edit. The file must contain a JSON array.

- Name missing model editing dependencies and show how to install the `editing` extra.

- Prevent stale run receipts in the TUI by rejecting existing output directories and showing receipts only after a successful command.

- Reject benchmark regrades when per-case target token counts differ from the original grade.

- Record the source snapshot SHA-256 in edit run receipts, cache per-file hashes between loads, and fully verify the source before checkpoint publication. Pass `wsm execute --verify-full` to also force a full scan at load.

- Reject duplicate normalized benchmark cases, including copied tasks, before they can inflate trial schedules or coverage.

- Reject local model snapshots with missing required weights while accepting tied aliases that can be recovered from saved tensors.

- Record a SHA-256 digest of the normalized evaluation cases in each program run receipt.

- Add a copyable coding-agent prompt to the README and website for bounded local weight-editing experiments, with reproducible evaluation and explicit execution limits.

- Update the site's locked Rolldown patch and hold the Astro compiler at 0.5.2 to fix build crashes on older x64 CPUs without BMI2 support.

- Set up ui-sdk Web Components in the Astro site with default styles and installed agent guidance.

- Clarify the README and website direction: prioritize a reproducible edit-and-evaluate workflow, with easier checkpoint comparison and recovery planned next.

- Add a standalone interactive HTML walkthrough of the benchmark and checkpoint transfer guards.

- Verify checkpoint export byte counts and SHA-256 completion receipts before publication so a stream timeout cannot publish truncated weights after a successful process exit.

- Bound Modal checkpoint transfers, stream into staged files, reject oversized exports without publishing partial data, and reserve diagnostic and overflow-detection allowances.

- Add an experimental repeatable evaluation benchmark with frozen protocols, matched baselines, independent task and regression grading, durable trial accounting and reservations, offline reports, and a synthetic local verification workflow.

- Keep site CI limited to verification and deploy production only through the `npm run deploy` command.

- Use plain language in the homepage headline, subtitle, and sharing description to explain coding-agent weight edits.

- Add the weight-space programming research reference to the site, explain Tinker SDK compatibility, and remove the Modal proof's runtime requirements paragraph.

- Use solo-neutral website copy, clarify navigation labels and source-checkout instructions, and add the homepage example's model and output-path prerequisites.

- Add the interactive Textures Twist pattern to the homepage hero, using the site's theme colors.

- Present WSM as an AI harness for modding model weights, explain optional Tinker and Modal Spindle agent training, and distinguish recorded results from unverified hosted training.

- Simplify the weight space programming introduction, mark the website CLI section as coming soon, use uv for SDK setup, and remove the public Verification page while retaining its repository record.

- Tighten the homepage and README copy, document model and output-path prerequisites, compare baseline and edited evaluations in the quickstart, and link to the Python editing guide.

- Add a branded social sharing image, canonical URLs, and Open Graph and Twitter large-image metadata throughout the site.

- Explain WSM's motivation, weight space programming, execution model, design choices, and completed work on the homepage; use the published PyPI package and self-contained CLI examples.

- Deploy the static documentation to `wsm.ta-0.com` with pinned Cloudflare tooling, pull request checks, and verified-artifact production deployments from `main`.

- Brand the documentation as Weight Space Mods with a dark green terminal identity, bracketed tensor logo and favicon, and technical SDK examples that distinguish evaluation evidence from candidate selection.

## 0.1.0 - 2026-11-10

- Prepare the first Python package release; install the pinned Spindle source separately so package metadata is accepted by PyPI.

- Integrate Modal trials and notebooks with the Python-editing-only API; retain trial transport and pinned source staging without restoring removed experiment workflows.

- Add runnable Jupyter and marimo examples for the Modal teacher and Spindle student PoC, with uv setup, offline receipt inspection, and explicit live-run controls.

- Verify a live Codex teacher rollout, independent hidden grading, and a reward-weighted Qwen3-4B Spindle update; preserve frozen trials for guarded pretraining recovery and retain virtualenv grading runtimes.

- Add a Codex CLI-proxy teacher and separate Spindle student distillation, with student retokenization, final-score response weights, sanitized route records, and no student sampler allocation.
- Add explicit Modal Spindle training endpoints and separate credentials, a bounded single-trainer/sampler Qwen3-4B recipe, cumulative GPU cost reservations, and independent deployment cleanup.
- Add an experimental fixed-model Modal coding trial with persistent Python edits, retained checkpoint history, a read-only terminal viewer, separate held-out grading, cost reservations, and a configured hosted Tinker policy update.
- Keep program output paths anchored when editing code changes directories, return a failing CLI status for `SystemExit`, and create output parents in quickstart instructions.

- Remove the legacy experiment API, serialized run support, scalar sessions, prompt harness, Tinker bridge, and broker client. `WeightModel` and `execute_program` are the only supported Python API; the CLI and terminal execute Python editing files.

- Preserve Tinker stopping semantics, give code commands stable recovery results, retain encoded inference responses once, and make Session own connection reopening.

- Add a local Tinker SDK sampling backend and explicit weight-editing extension, with isolated teacher Python, durable candidate selection, and budgeted token inference.
- Add an Astro documentation site in `site/` with repository-backed articles, an offline quickstart, local search, code copying, and responsive navigation.
- Add an experimental coding-first tensor SDK, Python-file execution with unchanged-model comparison and verified atomic checkpoint publication, a matching TUI action, and a rerunnable SmolLM Modal proof with independent source-free reload.

- Preserve atomic no-overwrite checkpoint publication, export provenance, failed-run CLI status, and replay validation while integrating the shared harness and generic model backend.

- Preserve checkpoint-specific inspection feedback across teacher turns so the agent can combine observations without repeatedly reading the same tensors.

- Integrate the configuration-driven experiment and export scripts with the shared teacher harness; enforce export size and source boundaries and preserve explicit workspace routing.

- Consolidate the installed `wsm` package, command, and terminal UI. Session remains the policy owner. The prompt harness is `wsm run`. Generic local snapshots, an explicit CUDA device, forward-call reservations, and full checkpoint export sit on the existing CPU identity path.
- Add the operator broker and the unprivileged `wl` byte pipe. `wl` does not own session policy. There is no `weightless` import or console-script shim.
- Keep one introduction at `docs/index.html`. Record the terminal-bench distinction between a handwritten program that passed its verifier and an inconclusive weight-editing run.

- Add the prompt-first CLI and reusable teacher harness with durable recovery and private final grading.

- Rename the project to WSM (Weight Space Modifiers), the Python distribution from `weightless-sdk` to `wsm`, and imports from `weightless` to `wsm`; update callers, sandbox workers, and documentation while preserving serialized format identifiers and hashes.

- Add Docker-free Linux execution with bubblewrap namespaces, systemd resource limits, bounded output, verified workload teardown, and native adversarial checks while preserving numerical and private-verifier contracts.

- Add durable local sessions, private final-verifier registries, explicit no-tools teacher transport, and enforced Docker workers for binary64 and pinned SmolLM2 scalar edits.

- Separate owned search, binary64 access, and optional native Harbor evaluation with bound evidence, retained failures, pure v2 replay, and independent final grading.
- Validate direct evaluator bindings and declared development splits, and retain native rewards when verifier diagnostics are malformed.
- Initialize Weightless with direct numerical weight edits, a Python SDK, independent identity fixtures, and a Harbor-compatible example task.
