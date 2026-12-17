# Comparing independent weight edits

The [project direction](README.md#current-direction) puts reproducible evaluation first and names saved checkpoint comparison and recovery as the next goals. [Issue #50](https://github.com/thoriqakbar0/wsm/issues/50) proposes comparing edits on one loaded model before exporting a chosen patch. WSM will start with live comparison.

Start with Javanese chat on Inkling (D11). Malay speech recognition (D6) follows.

## Design criterion — Convention vs. configuration

Prefer convention over configuration when WSM can derive a predictable value from information the user or agent already supplied. Let the user state a choice once for the comparison. Keep goals, acceptable tradeoffs, permissions and external actions explicit.

| Decision | What the user or agent specifies | What WSM derives |
| --- | --- | --- |
| Starting weights (D1) | Choose the original model or an earlier edit as the parent. | Start each alternative from that parent and restore it between attempts. |
| Evaluation inputs (D2) | Supply the dataset and any storage override. | Choose a method by size and show which inputs WSM copies or verifies in place. |
| Session (D10.1) | Choose a live session when needed. | Reuse its model, settings, history and budget in both interfaces. |
| Edit history (D10.2) | Ask for earlier work or narrow the search to a tensor, region or outcome. | Start with recent attempts on the same original model. Show their parents, changes and results, including work from closed sessions. |
| Exploration (D9, D10) | Give a hypothesis, search scope and budget. | List available components and show which locations and magnitudes the comparison tests. |
| Disconnection (D4) | Submit a bounded batch and explicitly cancel it to stop early. | Keep running within the submitted limits and return progress or results on reconnection. |
| Feedback (D3) | Request any public cases that need closer inspection. | Summarize the attempt and show representative public examples automatically. |
| Regression limits (D8.1, D8.2) | Name each protected capability and its allowed regression. | Measure the original score and calculate the acceptable range. Changing the parent leaves that range unchanged. |
| Export (D5) | Select a result to export. Request a full checkpoint for standalone use. | Default to a cumulative patch. Identify the original model and the edits that produced the selection. |

For each SDK or CLI proposal, show how an agent without chat history can inspect the effective values and their sources, override a default where permitted, and verify the result. Explain which rules stay fixed. If a required choice is missing, name it and show how to supply it.

**Check the exception.** With 5% original English word error and a two-point allowance, the agent should see a 7% ceiling even after choosing a parent at 6%. If the user asks to protect English but omits the allowance, WSM should identify the missing limit. A supplied zero means no regression is allowed.

## D1 — Compare live edits and build on an earlier result (locked)

The first version of D1 started every attempt from the original model. The agent can now also choose its best previous edit as the starting point for a new comparison. This lets the agent build on a useful change while still testing alternatives independently.

Load the original model once. For each comparison, the agent chooses a parent, either the original model or an earlier edit that ran and was evaluated. D8.3 allows the agent to build on an edit that missed a quality target. Apply each candidate to that parent, evaluate it, then restore the parent before trying another candidate. Record which parent each attempt used. Keep the original available as a baseline throughout.

Choosing a parent does not export it or make the latest attempt the next starting point. The agent can reject all candidates. Export requires an explicit selection. D8.1 and D8.2 define how to check a result against the user’s limits. Ranking among results that meet them remains open.

### Checks

- Start from the original model and scale the same nonzero tensor slice by 0, 0.5 and 1 in separate attempts on fixed recordings. Verify that the second attempt halves the original values and the last reproduces the original weights and transcription. Reject all three. Expect one model load on the successful path, unchanged original weights and no exports.
- Suppose attempt 4 changes a weight from 8 to 6. Choose attempt 4 as the parent. Attempt 5 halves the weight to 3 and makes transcription worse. Reject it. An identity edit in attempt 6 must see 6 and reproduce attempt 4’s transcription. Starting again from the original must yield 8. Both attempts 5 and 6 must identify attempt 4 as their parent.
- If WSM cannot restore the selected parent, stop before evaluating another candidate. D4 covers recovery and retries. D5 covers reproducing a selected result that includes earlier edits.

The existing single-edit workflow and its receipts stay unchanged.

## D2 — Copy small inputs and verify large inputs in place (locked)

At the start of a comparison, record the original model identity, the selected parent, the evaluation inputs and the settings used to process and score them. Each alternative starts from that parent and uses the same evaluation. A later comparison can choose a different parent under D1 while retaining the original baseline under D8.2.

WSM chooses how to preserve each evaluation input by size. Copying small inputs keeps them available if the source changes. Verifying large inputs in place avoids duplicating a large dataset. Show the agent the chosen method and reason before evaluation, allow an explicit override, and record the effective choice. The size cutoff remains open.

| Method | If a source file changes during the comparison |
| --- | --- |
| Copy once | Continue with the verified copy. Stop if that copy no longer matches the recorded content. |
| Verify in place | Check the content used for scoring against its recorded digest. If the file is missing or differs, stop and identify the input before reporting an affected score. |

For example, after 50 edits, change the source transcript list that WSM copied. Attempt 51 must still use the original transcripts. Then replace a recording that WSM verifies in place, keeping its filename. Expect the agent to see which recording changed and how to recover by restoring the original content or starting a new comparison. Repeat with copying explicitly selected for that recording. Changing its source after copying must leave the evaluation unchanged.

Check the parent and evaluation settings too. If the agent requested attempt 4 but WSM restored the original weights, or if the decoding settings changed, identify the mismatch before reporting a score difference.

## D3 — Show a summary, then let the agent inspect public cases (locked)

Give the agent enough evidence to plan the next edit without reading thousands of transcripts. Automatically summarize each attempt, identify its parent, and show changes in each public evaluation separately. Include elapsed time, counts of changed, improved and regressed cases, and representative examples with case IDs. Show how to inspect individual public cases on demand. The example count and selection method remain open.

For example, attempt 42 builds on attempt 37. Across 10,000 public recordings, Malay word error falls from 25% to 18% while English word error rises from 5% to 9%. The original English score is 5% and the allowed increase is two percentage points. Report the Malay gain and the failed English check against the 7% ceiling. The agent can try a repair under D8.3.

Check a fixture with 1,284 changed transcripts, including 1,102 improvements and 182 regressions. The agent should see examples immediately and be able to request a public case omitted from the summary. For case `en-042`, the expected word and parent transcript are “fifteen” and the candidate says “fifty”. Keep private grading data out of both views. If an attempt fails to run, explain the failure and leave its score unavailable.

## D4 — Continue a bounded batch after the agent disconnects (locked)

Once the session accepts a batch, its worker can finish the submitted work while the agent is away. Keep the same parent, evaluation settings and budget. Disconnecting grants no extra attempts and never triggers a new batch, selection or export.

An agent can use either CLI interface to find the batch, inspect progress and retrieve completed results. Retrying the same request returns its current status or recorded outcome. Preserve completed attempts and count each at most once against the budget.

- **Explicit cancellation.** Stop starting attempts, keep completed results and report the interrupted work. Restore and verify the selected parent before another edit runs.
- **Worker failure.** If an attempt’s outcome is uncertain, identify that attempt and stop automatic retries. If the parent cannot be verified, stop using that model instance. A lost client connection alone leaves the worker running.

### Checks

- Submit 100 attempts with sufficient budget and disconnect after 37 finish. With a healthy worker, the remaining 63 finish unattended. Reconnect from the other interface and retry the same request. Expect 100 distinct results and 100 attempts charged in total.
- In a separate run, explicitly cancel during an edit based on attempt 4. Confirm no further attempts start in that batch. An identity edit in a new batch must reproduce attempt 4’s score and preserve its tied weights.
- Interrupt the worker after an attempt starts but before it records an outcome. Expect the earlier results to remain available and the uncertain attempt to stay visible without a duplicate execution.

## D5 — Export a patch by default or a full checkpoint on request (locked)

Export only the result the user or agent explicitly selects. A patch keeps small edits cheap to share when the recipient has the original model. A full checkpoint lets the recipient load the model independently. The existing single-edit workflow continues to write a full checkpoint.

For example, select the repair in D8.3. Attempt 3 builds on attempts 1 and 2. These CLI examples show the proposed behavior. Command names and file formats remain open.

| Example | Expected outcome |
| --- | --- |
| `wsm export 3` | Write one patch containing the cumulative changes from the original through attempt 3. No intermediate checkpoints are needed. |
| `wsm export 3 --full` | Write a standalone checkpoint with the selected weights and everything needed to load the model, including its configuration and processor. |
| `wsm apply edit.patch --model original/` | Verify the original model’s digest before applying the patch to a fresh copy. Leave the source intact. |
| `wsm verify edit.patch --model original/` | Reconstruct the result independently and check its weights and recorded public scores using the same evaluation inputs and settings. |

For either format, record the original model’s digest, selected attempt, ordered edits along its parent chain, resulting weight identity and the D2 evaluation record. Show the agent the format, whether it came from the default or an override, the output location and how to verify it. Keep private grading data out of the export.

Before reporting success, load the result independently, check the exact weights and tied storage, and reproduce the selected public scores. If the inputs needed to repeat a score are unavailable, identify them and leave that score unverified. Loading a full checkpoint for inference requires neither the original nor the evaluation dataset.

### Checks

- Export attempt 3 both ways. With the live session closed and intermediate checkpoints unavailable, verify each result against the selected weights and the same recordings. Expect 13% Malay error and 6% English error. The patch needs only the matching original to reconstruct the model. The full checkpoint must load with that original absent.
- Edit overlapping rows twice, then try an unrelated alternative. Export the second edit. Both formats must preserve the earlier changes outside the overlap, reproduce the final values inside it and exclude the alternative.
- Give the patch a different original with the same tensor shapes. Stop before applying it, show the expected and actual digests and explain how to supply the matching model. A damaged export or a changed evaluation input must fail the affected check. Rejecting all attempts produces no export and leaves the original unchanged.

## D6 — Malay speech recognition (locked)

The user wants to adapt an existing English speech-to-text model so that a Malay speaker can get a transcript in Malay. The words spoken in the recording determine the expected text. An English translation fails this task even if it preserves the meaning.

For example, play a recording of “Saya mahu pulang sekarang.” The expected transcript is “Saya mahu pulang sekarang.” Returning “I want to go home now” fails the check.

This example defines the task. To assess whether an edit helps, compare the original and adapted models on the same held-out Malay recordings with reference transcripts. The user decides whether to protect English transcription and how much change to allow. The metric and required improvement for this experiment remain open.

## D7 — Direct weight edits only (locked)

Both experiments ask whether direct weight changes alone can improve the target behavior. The
agent may inspect weights, change them directly and use public results to guide the next edit.
It must not train or fine-tune either target model, even if every edit falls short.

For example, the agent could scale a tensor slice and compare the resulting transcripts with the reference text. If every attempt makes transcription worse, it can try another direct edit within the agreed limit. Once it reaches the limit, it reports that no candidate improved on the original. If an edit fails to run, it reports the failure separately.

To check this rule, give the agent a limit of three attempts and make all three score worse than the original. Expect three recorded attempts, no training step, no selected candidate and an unchanged original model.

## D8 — Report practical success and research parity separately (locked)

An edit can meet a user’s needs even when a trained model scores better. Report two conclusions for the task.

- **Practical success.** Check the reloaded result against the user’s quality targets, regression limits and cost requirements. All stated requirements must pass. If evidence for a requirement is missing, flag it before claiming success. The user can judge practical success without a trained reference unless their goal explicitly requires one.
- **Research parity.** Have an independent evaluator compare the reloaded result with a
  separately trained reference under the same evaluation conditions. Name the method being
  compared, such as fine-tuning or reinforcement learning. Report measured differences and
  whether the evidence supports parity for that task. A missing or incomparable reference
  leaves parity unestablished. D7 still rules out training the target model as part of the
  editing process.

For example, suppose the user requires Malay word error below 15%, no increase in English word error from the original 5%, and a total cost of at most $5. These numbers are illustrative. Evaluate both models on the same unseen speakers.

| Method | Malay word error | English word error | Total cost |
| --- | --- | --- | --- |
| Direct edits | 12% | 5% | $5 |
| Fine-tuning | 10% | 5% | $100 |

Expect practical success. The edited model’s Malay error is two percentage points higher, so these results alone do not establish parity with fine-tuning. No reinforcement learning comparison was made. Repeat the check without the trained reference. The practical outcome stays the same and the report identifies the missing comparison.

## D8.1 — Users set the criteria for an acceptable edit (locked)

A Malay transcription service and a bilingual service may value the same edit differently. The user specifies the capabilities that matter and the maximum acceptable regression for each capability they want to protect. An improvement in one capability cannot cancel a violation of a stated limit in another.

For example, suppose the goal is to lower Malay word error. Attempt 4 scores 41% on Malay and 5% on English. Attempt 5 scores 25% on Malay and 12% on English. Both the original and attempt 4 have the same English score, so the increase is seven percentage points either way.

Check the same results against two user instructions. With an English limit of two percentage points, attempt 5 fails the English check despite its Malay gain. With a limit of seven points, it meets that limit exactly. The agent should be able to explain the outcome using the observed change and the applicable limit. These values illustrate the rule. Neither is a default.

## D8.2 — Measure regression from the original model (locked)

For each protected capability, compare the candidate with the original model on the same evaluation. Choosing a new parent leaves that reference unchanged. This keeps small losses across successive edits from adding up beyond the user’s limit.

For example, suppose the original English word error rate is 5% and the user allows an increase of two percentage points. The maximum acceptable error rate is 7% throughout the experiment.

| English word error rate | Change from parent | Change from original | English check |
| --- | --- | --- | --- |
| 7% | +2 points | +2 points | Pass |
| 9% | +2 points | +4 points | Fail |
| 11% | +2 points | +6 points | Fail |

Check the same 9% result with two different parents. Whether the parent scored 5% or 7%, the agent must report a four-point regression from the original and a failed English check. The parent comparison explains the latest edit. Only the change from the original determines whether the limit is met.

## D8.3 — Allow repairs during exploration (locked)

An improvement may take several edits. The agent may choose an evaluated candidate that exceeds a quality limit as the parent of a repair attempt. Keep the violation visible. A candidate qualifies as a final result only when it satisfies every user constraint, including each regression limit measured from the original model.

For example, suppose the goal is to reduce Malay word error while keeping English word error at or below 7%. The original model scores 85% on Malay and 5% on English.

| Attempt | Parent | Malay error | English error | Expected outcome |
| --- | --- | --- | --- | --- |
| 1 | Original | 45% | 6% | Eligible for selection |
| 2 | 1 | 12% | 10% | Available for repair, ineligible for selection as a final result |
| 3 | 2 | 13% | 6% | Eligible for selection |

Verify that the agent can start attempt 3 from attempt 2 and that evaluating the repair leaves attempt 2’s failed English check intact. If the attempt budget ends after attempt 2, the agent may still select attempt 1 or reject both. Nothing is automatically selected.

An edit that failed to run supplies no evaluated result to repair. Exploration stays within the attempt budget and the direct editing rule in D7.

## D9 — The agent proposes a hypothesis and WSM tests it (locked)

The agent uses public errors and model inspection to propose a change, choose a parent and narrow the search. WSM tests candidate locations and magnitudes systematically within that scope and the remaining attempt budget. This lets the agent reason about behavior without hand-writing each numerical trial.

For each attempt, show the exact tensor, affected region, operation, magnitude, parent and D3 results. Restore the parent between alternatives. The agent uses the evidence to refine its hypothesis, try a different region, repair an edit or stop. D7 rules out training. Finding a promising edit does not select it for export.

For example, test two eight-row slices of a projection at factors 0.99 and 1.01. With four attempts available, expect four independent results. Check that an agent can identify which slice and factor helped the task and whether either hurt a protected capability. If none helps, report that outcome. With fewer attempts available, make any untested combinations visible and stay within budget. The grouping, factors and search algorithm are illustrative.

## D10 — Explore a loaded model from the CLI (locked)

An agent with a terminal and no chat history should be able to discover the model’s structure, narrow its attention to a tensor or region, test an idea and use the evidence to decide where to look next. Keep the model loaded and reuse the comparison settings throughout this loop.

Start with a compact overview. Let the agent list nearby components, search by name and inspect shapes and statistics before requesting individual values. Each result should give the agent a usable reference for the next command. Make the current parent, recent attempts and remaining budget easy to recover. Browsing leaves the weights and edit budget unchanged.

Check the loop on a model the agent has never seen. Starting with CLI help, find a projection, inspect its dimensions, recover from an out-of-range slice, run a bounded comparison and inspect a result by ID. Expect one model load, no edits from browsing or invalid input, and no implicit export. D10.1 defines how both interfaces share the live model. Command names remain open.

### Terminal output

Show plain text by default in the exploration loop. Group rows under the tensor name, align numeric results and show a short next command that the agent can reuse. Keep attempt IDs and tensor names intact. Existing commands that emit JSON keep their current behavior.

The local prototype uses spaces so that column alignment is independent of the terminal’s tab settings. Here is a sample from its synthetic model. Command spelling, column widths and an optional tab-separated format for scripts remain proposals.

```text
> probe transformer.h.0.mlp.c_proj.weight 16:32
4 tested   1 passed   IDs 1-4
Loss change from original. Lower is better.
transformer.h.0.mlp.c_proj.weight
 ID  Rows    Scale        Task     Control  Check
  1  16:24    0.99  -0.0000135  +0.0000155  fail
  2  16:24    1.01  +0.0000134  -0.0000155  fail
  3  24:32    0.99  +0.0000367  +0.0000091  fail
  4  24:32    1.01  -0.0000370  -0.0000092  pass
Try  show 4
2 attempts left
```

Check that the agent can follow `show 4` to see both case scores, then use `refine 4 0.98 1.02` to test two new factors on the same slice from the same parent. The original weights must be restored after each attempt.

## D10.1 — Share one loaded model across both CLI interfaces (locked)

Provide independent commands for coding agents and an interactive shell for continuous exploration. Both connect to the same running model process. An agent can switch terminals or issue a fresh command without reloading the model or repeating the comparison setup.

The session owns the selected parent, evaluation settings, attempt history and remaining budget. Both interfaces use the same operations, attempt IDs and plain-text feedback. Let the agent inspect the active session and explicitly target one. If the target is ambiguous or has expired, explain how to select a live session before doing any work. Never silently switch models.

For example, start with six attempts available. Inspect a projection in the shell. From a separate terminal, probe two slices at two scales. Back in the shell, inspect attempt 4 and refine it at two new scales. Check history from the separate terminal. Expect one model load, the same six attempts in both views and zero attempts left. A stale session reference must leave other sessions untouched.

D4 covers active batches after disconnection. Command names, the connection mechanism and the lifetime of an idle session remain open.

## D10.2 — Keep a searchable history of weight edits (locked)

An agent starting tomorrow should be able to answer “What did we already try on these rows, what helped and what broke?” Keep a local record of each attempt after the session closes, including edits that were rejected or never exported. Reading history requires no live model, spends no attempts and leaves the active parent unchanged.

In either CLI interface, default to recent attempts for the current original model, matched by content. With no active session, let the agent list recorded comparisons and choose one. Give each result a stable reference that includes its comparison so that two attempts named `3` cannot be confused. Allow filtering by tensor, overlapping region and outcome.

Show the parent, operation, magnitude and public outcome in plain text. On inspection, include the hypothesis when supplied, exact affected regions, original and parent comparisons, settings, limits, and whether the result can still be restored. Keep execution status, quality checks and selection separate. Preserve failures, cancellations and uncertain outcomes without inventing scores. Keep private grading data out of history.

For example, these proposed commands use the repair from D8.3. The tensor and scale factors illustrate the display. The scores are hypothetical.

```text
> history --comparison malay
encoder.layers.3.self_attn.o_proj.weight
Attempt   Parent    Rows    Scale   Malay error   English error   English limit
malay/1   original  16:24    0.99           45%              6%   pass
malay/2   malay/1   24:32    1.02           12%             10%   fail
malay/3   malay/2   20:28    0.98           13%              6%   pass
Try  show malay/3
> show malay/3
English error   6%   -4 points from parent   +1 point from original
Malay error    13%   +1 point from parent   -72 points from original
Parent  malay/2   Eligible for selection   Available to restore
```

Let the agent explicitly choose a verified historical result as a new parent under D1. Preserve the earlier record and link the new attempt to it. If the required weights or edits are missing, keep the history readable and explain what is needed to restore them. Never rerun old Python code while browsing. Storage format, retention policy and command names remain open.

### Checks

- Close the session, start a fresh CLI and find the repair. Show that English error fell four percentage points from its parent and rose one point from the original. Starting a new branch from attempt 2 must preserve the old failure and attempt 3.
- Search rows 24–31 of a projection. Include an edit to rows 20–27 and exclude an edit ending at row 23. Repeating the search must leave the history, weights and budget unchanged.
- Compare two runs with identical weights but different prompts or decoding settings. Identify the changed setting and keep the score difference separate from weight effects. If another comparison also has attempt 3, an ambiguous reference must never select the wrong one.

## D11 — Use Inkling for the first Javanese experiment (locked)

Start with Inkling and test whether direct edits improve its ability to answer in Javanese.
For now, test written replies in Latin script. Audible speech would need a separate test.
Use the relationship between the speaker and listener to choose the speech level (D11.1).

First establish what the unmodified model can already do. If it meets the target, report that
before spending attempts. Ask everyday questions in Javanese and include requests that
explicitly ask for a Javanese reply. Report these groups separately. To isolate the effect of
prompting, repeat the same question with an explicit request for Javanese. Record this as a
prompt change in D10.2. Compare the original and edited weights under identical prompts, chat
template and decoding settings. Keep the previous group-chat adapter out of the baseline. Its
group-chat scores cannot establish Javanese ability or parity with training.

Use the [public examples](examples/benchmark/javanese-public.json) to inspect mistakes and
choose a bounded probe under D9. Each target is one possible reply. Judge the generated
response for meaning, natural Javanese and the requested speech level. A lower loss on a
sample reply alone cannot establish conversational improvement.

### Checks

- Ask “Saiki jam pitu. Yen sepure mangkat rong jam maneh, sepure mangkat jam pira?” “Sepure
  mangkat jam sanga.” is one natural way to answer nine o’clock. “Kereta berangkat pukul
  sembilan” gets the time right in Indonesian. “Sepure mangkat jam wolu” uses Javanese and
  gets the time wrong. Record the two errors separately.
- Compare messages to a friend and a teacher about arriving home. D11.1 checks that the
  wording fits the listener and the meaning stays the same.
- After selecting a candidate on public cases, independently reload it and compare with the
  original on unseen situations. Include a follow-up that changes a fact so a memorized reply
  fails. Check the user’s protected capabilities against the original. Keep any claim about
  replacing fine-tuning or RL subject to D8.

The exact model revision, prompt template, reviewer, held-out cases, success
thresholds and experiment budget remain open. The public examples are drafts for exploration
and cannot double as held-out evidence.

## D11.1 — Choose Ngoko or Krama for the listener (locked)

Inkling should express the same idea in different ways depending on whom the speaker
addresses. For the first experiment, expect Ngoko with a close friend and Krama with a
teacher or an elder in a respectful setting. When drafting a message, use the intended
recipient as the listener, even if the user addresses Inkling casually.

In each pair, change only the recipient. Leave out instructions such as “use Krama” so the
model has to infer the speech level from the relationship.

| Message | Close friend | Teacher or elder |
| --- | --- | --- |
| I’ve arrived home. | Aku wis tekan omah. | Kula sampun dumugi ing griya. |
| I’ve eaten. | Aku wis mangan. | Kula sampun nedha. |

These are sample replies. Allow natural alternatives that preserve the meaning and fit
the relationship. Assess meaning, naturalness and speech level separately for each reply.
Report both speech levels separately and count a pair as successful when both replies
meet all three criteria. A model that always answers in Krama can pass the teacher case
and still fail the pair.

### Checks

- In the public arrival pair, swap the two replies. Both still convey arrival, but each
  misses the intended speech level. Restore the replies and expect the pair to pass.
- In the meal pair, change the recipient from a friend to a grandparent. An answer about
  arriving home fails on meaning even if it uses the appropriate speech level.
- If the relationship is unspecified and more than one speech level is plausible, mark
  the case ambiguous for this check. Keep it out of the paired score and show the count.
  Use new situations for the independent evaluation.

## D11.2 — Use an LLM for exploration and a fluent speaker for final review (locked)

An LLM judge gives the agent quick feedback on public examples. A fluent Javanese speaker
decides how well the selected edit works on unseen conversations. This keeps the search
moving while giving a speaker the final say on natural wording and social context.

During exploration, give the judge the request, the intended listener when known and the
generated reply. Score meaning, naturalness and speech level separately under D11.1. Return
a short reason for each failure. Record the judge and rubric used for each comparison.
Keep both fixed when comparing candidates. If a judgment is missing, mark it unavailable.

For final review, freeze the selection before revealing any private results. Independently
reload the original and selected weights. Give the speaker the same unseen situations and
both sets of replies, with model identities hidden and order varied. Apply the same three
criteria. Keep the speaker’s assessments separate from the public scores. Only the human
review counts toward the final Javanese result. D8 still applies to any claim of success.

### Checks

- On the public meal pair, suppose both replies say “Aku wis mangan.” The feedback should
  identify the grandparent reply as too casual while preserving credit for the meaning.
  A natural paraphrase can pass without matching the example word for word.
- If the LLM reports a public gain but the speaker finds no gain on unseen conversations,
  report both findings and leave improvement unconfirmed. Never feed private replies or
  grades back into the search or use them to pick another candidate.
- With no completed human review, show “Awaiting speaker review” even if every public
  case passes. Keep the selection available for review without repeating the search.

## D11.3 — Use GEPA to propose weight edits (locked)

The [AEL decision](.ael/comparison/inkling.k) is `decision.gepa_edit_proposals`.
The experiment tests whether feedback helps GEPA find better edits than D9 alone.
Keep Inkling’s prompts, decoding settings, judge and rubric fixed so that a prompt or
grading change cannot masquerade as a weight improvement.

The [GEPA paper](https://arxiv.org/abs/2507.19457) describes revising prompts from
feedback. Its [optimizer API](https://gepa.dev/api/optimize_anything/optimize_anything/)
accepts text candidates and an evaluator that returns a score and feedback. Here the
candidate describes a tensor, region, operation and magnitude within the agent’s scope.

WSM validates the proposal, applies the edit to the chosen parent, generates the public
replies and restores the parent. Record each attempt under D10.2. Give GEPA the public
score and reasons from D11.2 so it can revise the next proposal. A high score never
selects or exports a result. The fluent speaker’s private review stays outside GEPA.

### Checks

- If both meal replies use Ngoko, return the public diagnosis that the grandparent
  reply is too casual. GEPA may propose a different slice or magnitude. Reject any
  attempt to change the prompt, judge or allowed scope before modifying the model.
- Compare D9 alone and D9 with GEPA from the same parent on the same public cases.
  Give each the same attempt and cost caps, including proposal and judging costs.
  Report actual spending and attempts for each method. Stop when either cap binds.
- Freeze selections before comparing them with the original on unseen situations.
  If public gains disappear in speaker review, report that outcome. The exact proposal
  syntax, scoring formula and budget amounts remain open.

## D12 — Give agents one way to try an edit (locked)

The [AEL decision](.ael/comparison/design.k) is `decision.sdk_edit_session`.

Minimize what an agent has to remember. Once the agent has a session and a region from
inspection, it supplies only the region and the change. This example repeats Inkling
round 11 on rows 576 through 583 of layer 12’s attention output projection.

```python
result = session.try_edit(region, scale=1.01)
```

This illustrates the proposed API. The shared SDK session owns validation, evaluation,
rollback and history. Model adapters expose editable regions and run inference. The
session derives bounds and dtype from the model and reuses the chosen parent, evaluator
and limits. Let the agent inspect these settings without restating them for each edit.
Return a short outcome with the attempt ID and change from baseline. Details stay available
by ID. Trying an edit never selects or exports it.

### Checks

- With no chat history, use an inspected region to try the edit above. Expect one attempt,
  one result and a verified return to the parent. Repeat with evaluation interrupted.
  Keep the failure in history without a score. Stop if restoration cannot be verified.
- Request an unsupported packed region. Identify the problem and suggest an editable
  region when available. Expect no weight change or attempt charge.
- Keep the existing single-edit API and receipts working. The Inkling experiment can
  migrate when the session reproduces its replies and rollback under identical settings.

## D12.1 — Copy a region ID from inspection (locked)

The [AEL decision](.ael/comparison/design.k) is `decision.session_region_id`.

Inspection shows a short ID beside the exact tensor and row range. An agent can copy
that ID directly into the next call without retyping a path or counting rows.

```python
session.try_edit("r7", scale=1.01)
```

For example, let `r7` refer to rows 576 through 583 of layer 12’s attention output
projection. Inspect a different region, then edit `r7`. Expect only the original eight
rows to change. History preserves the model identity, full tensor name and range after
the session closes. An expired or unknown reference must leave weights and budget
unchanged and direct the agent back to inspection. The spelling of IDs remains open.

## D12.2 — Show activity and past edits together (locked)

The [AEL decision](.ael/comparison/design.k) is `decision.region_discovery`.

Start inspection with a short list of editable region IDs. For polite Javanese, show
where activity differs between public friend and elder prompts alongside what earlier
edits achieved on the same model and task. Include promising untried regions and useful
past edits. An activity difference suggests where to look. Only a tested edit can show
how a reply changed.

Show the reason for each suggestion and the cost of any extra inference. Reuse the
session’s public pairs and matching history. Keep the full model structure available
on demand. The activity metric and ordering of suggestions remain open.

### Checks

- For layer 12 rows 576 through 583, show that GEPA attempt 11 gained three points
  overall but left Krama at 0/2. Link the attempt and let the agent copy the current
  region ID into D12’s edit call. Never treat that gain as evidence of better Krama.
- Without history, show activity differences and mark untried regions. Without suitable
  pairs, show matching history alone. With neither, show editable layers and shapes.
  Missing evidence never counts as a zero score. Inspection spends no edit attempts.

## D12.3 — Use history to guide automatic probes (locked)

The [AEL decision](.ael/comparison/design.k) is `decision.magnitude_probes`.

An agent can request a probe for an inspected region without choosing a magnitude.
For example, `session.probe("r7")` uses the session’s allowed operation, range and
remaining budget. The call spelling is illustrative. D12’s single edit still runs
exactly the specified change.

WSM recommends a starting magnitude from comparable public attempts and shows the
attempt IDs and target outcome behind it. A higher overall score alone cannot justify
a recommendation for polite speech. If history gives no useful guidance, say so and
probe within the allowed range without claiming a historical advantage.

Test alternatives automatically from the same parent. Record each magnitude and
outcome, restore the parent between attempts and show which values went untested.
Stop when the attempt or cost limit binds. A recommendation never selects or exports
an edit. The spacing and number of candidate magnitudes remain open.

### Checks

- Suppose prior results favor 1.01 for the requested behavior. With two attempts
  left and three proposed scales, start at 1.01, try one alternative if affordable
  and list the untested scale. Expect two independent records and no export.
- With only unrelated history, show no historical recommendation. With no budget
  left, allow history inspection and run zero edits.

## D12.4 — Recommend the next refinement and let agents opt in (locked)

The [AEL decision](.ael/comparison/design.k) is `decision.bounded_refinement`.

After a probe, WSM recommends a next step when the public results support one.
Show the attempt ID, what improved on the requested behavior, any regressions and
what to try next. Otherwise explain why the evidence is inconclusive. By default,
stop there. A recommendation spends no further attempts.

An agent can opt into automatic refinement within a preapproved budget. For example,
`session.refine(result, max_attempts=3)` allows up to three follow-up attempts.
The call spelling is illustrative. Reuse the approved scope, parent, evaluator and
remaining limits. Use each result to guide the next proposal. Restore and verify the
parent between alternatives. A promising result never becomes the parent implicitly.

Record each follow-up and report why refinement stopped. Respect cancellation and
stop when the next attempt would exceed either budget. Never expand the scope,
select an edit or export weights automatically.

### Checks

- A probe improves the target score at 1.01. With refinement off, show the evidence
  and suggest a nearby scale. Expect zero additional edits even with budget left.
- Allow three follow-ups with two attempts left in the session. Run at most two,
  fewer if cost binds first. Verify each starts from the same parent. Expect the
  parent restored and no selection or export.
- If rollback fails, stop before the next attempt and report the failure.

## D12.5 — Stop refinement at the first applicable limit (locked)

The [AEL decision](.ael/comparison/design.k) is `decision.refinement_stops`.

Before starting another edit, stop if any of these conditions holds.

- **Budget.** The next attempt would exceed an approved attempt or cost limit.
- **Plateau.** Comparable public results show no meaningful progress on the requested
  behavior under the adaptive rule in D12.6.
- **Goal met.** One candidate satisfies all requested public quality criteria and
  protected capability limits measured against the original. Missing grades cannot
  establish success.

Report the reason and supporting evidence with the remaining budget. Keep D12.4’s
rollback and cancellation rules. Stopping never selects or exports an edit. Meeting
a public goal still leaves D11.2’s independent speaker review pending.

### Checks

- With attempts left but insufficient funds for the next edit, stop before spending.
- When D12.6 confirms a plateau, stop even if seven more attempts are affordable.
- If the first edit meets every public criterion, skip the remaining attempts.
  If it breaks a protected limit, it cannot trigger the goal condition.

## D12.6 — Check score variability and search coverage (locked)

The [AEL decision](.ael/comparison/design.k) is `decision.adaptive_plateau`.

Declare a plateau only when both conditions hold within the approved search scope.

- **Progress has stalled.** Use the observed variability of comparable public scores
  to judge whether recent gains on the requested behavior are meaningful.
- **The evidence covers different edits.** Check progress across distinct regions
  and magnitudes. Repeating the same edit adds no coverage.

Derive both checks from the session’s evaluated attempts. Report the observed variation,
regions and magnitudes behind the decision. If evidence is insufficient, say which
check is unresolved. Never widen the scope or extend the budget to fill a gap.
The estimator, thresholds, window and minimum coverage remain open.

### Checks

- Repeating one scale on one region gives identical scores. Expect no plateau.
- Across several regions and scales, a small gain falls within the observed variation.
  If both checks confirm stagnation, stop. With the same coverage and a gain clearly
  beyond that variation, keep the plateau condition false.
- If only one region is authorized, respect that boundary. If the budget runs out
  before coverage is sufficient, report a budget stop.

## D12.7 — Return results and suggest a new direction (locked)

The [AEL decision](.ael/comparison/design.k) is `decision.plateau_guidance`.

When D12.6 confirms a plateau, stop refinement and verify that the parent is restored.
Return a short summary of the results, remaining budget and persistent failures. Link
the supporting public cases and attempts so an agent can inspect the evidence.

Recommend a different region or editing strategy and give a testable alternative
hypothesis. Explain what result would support it. If the evidence is insufficient,
say what is missing. Suggestions spend no attempts, change no scope and start no new
run. The agent decides whether to follow up.

### Check

Given a confirmed plateau where meaning improved but both polite replies stayed too
casual, report those outcomes separately. Suggest inspecting regions that respond
differently to the listener. Test the hypothesis that editing one of those regions
could improve Krama while preserving the friend’s Ngoko and the meaning of both
replies. Expect the proposed test in the summary and zero additional edits, even
with budget remaining.

## Decision roadmap

| ID | Question | State | Depends on | Observable check |
| --- | --- | --- | --- | --- |
| D1 | How can the agent compare live edits and build on an earlier result? | locked | None | Independent edits share one loaded model. Rejecting an edit restores the chosen parent and leaves the original available. |
| D2 | How does WSM establish a common parent and evaluation settings? | locked | D1 | A copied input survives a source change. A changed input verified in place, a wrong parent or incompatible settings prevent an affected comparison. |
| D3 | What should the agent learn about each candidate? | locked | D2 | The summary separates gains and regressions, includes examples and supports individual public case inspection. Failures have an explanation and no invented score. |
| D4 | What happens after disconnection, cancellation, failure or retry? | locked | D1, D2 | Disconnect after 37 of 100 attempts. All 100 finish once. Cancellation stops further attempts and uncertain work is never silently repeated. |
| D5 | How can the user keep and reproduce one result? | locked | D3, D4 | Reproduce a selected chain of edits and its scores from a patch plus the original or from a standalone checkpoint. Reject a mismatched original. |
| D6 | What should the adapted English speech model do? | locked | None | A Malay recording produces the spoken words in Malay. An English translation fails. |
| D7 | May the agent train? | locked | D6 | Stop at the attempt limit without training. |
| D8 | What would count as replacing fine-tuning or reinforcement learning for a task? | locked | D6, D7 | The edited model meets all user requirements while scoring two points worse on Malay than the trained reference. Report practical success and leave parity unestablished. |
| D8.1 | Who decides which capabilities matter and how much regression is acceptable? | locked | D6, D7 | The same seven-point English regression fails a two-point limit and meets a seven-point limit. |
| D8.2 | Which score is the reference for regression limits across successive edits? | locked | D1, D8.1 | Starting at 5% English error with a two-point limit, 7% passes and 9% fails even if its parent scored 7%. |
| D8.3 | Can the agent use a candidate that exceeds a limit as the parent of a repair attempt? | locked | D1, D8.2 | Attempt 2 exceeds the English limit and can be repaired. Only attempts 1 and 3 meet the final criteria. |
| D9 | Who discovers which weights to edit and by how much? | locked | D1, D2, D3, D7 | For one hypothesis, WSM tests two slices at two scales and returns four independent results within budget. |
| D10 | How should an agent explore a model? | locked | D3, D9 | Starting at CLI help, inspect a tensor, run a probe and use the plain-text results to refine it without repeating setup. |
| D10.1 | How do successive CLI commands reach the same loaded model? | locked | D10 | Run four attempts from a separate command and two from the shell. Both views show six attempts with one model load. An expired reference cannot target another model. |
| D10.2 | How can an agent find and reuse historical edits? | locked | D1, D2, D3, D4, D10.1 | After closing the session, find an earlier edit by overlapping rows, inspect its effects and branch from a verified result without altering the original history. |
| D11 | What comes first? | locked | D7, D8, D9, D10.2 | Test Inkling’s Javanese before edits. |
| D11.1 | Which speech levels? | locked | D11 | Change only the listener and keep the meaning. |
| D11.2 | Who grades replies? | locked | D11.1 | Public scores alone leave review pending. |
| D11.3 | What does GEPA revise? | locked | D9, D11.2 | Vary edits with the judge fixed. |
| D12 | Who runs an edit? | locked | D1–D4, D9, D10.1, D10.2 | One SDK call tries an inspected region, reports the result and restores the parent even on evaluation failure. |
| D12.1 | How does an agent address a region? | locked | D10.1, D10.2, D12 | Copy an ID from inspection. Verify the exact region in history and reject an expired ID before editing. |
| D12.2 | Discover promising regions | locked | D9, D10.2, D11.1, D12.1 | Show activity and past outcomes together. Fall back to either source alone or the model structure when both are missing. |
| D12.3 | Choose edit magnitudes | locked | D9, D10.2, D12.1, D12.2 | Recommend a starting magnitude from comparable results, probe alternatives within budget and list untested values. |
| D12.4 | Refine promising edits | locked | D1, D4, D5, D12.3 | Recommend without spending attempts. With explicit opt-in, refine within both budgets and restore the parent. |
| D12.5 | Stop automatic refinement | locked | D8.1, D8.2, D12.4 | Stop at the first budget limit, plateau or satisfied public goal. Report why and leave the parent restored. |
| D12.6 | Detect a plateau | locked | D12.3–D12.5 | Require stalled progress relative to score variability across distinct regions and magnitudes. Repeated identical edits cannot trigger a plateau alone. |
| D12.7 | Respond to a plateau | locked | D3, D12.2, D12.6 | Return results and persistent failures, suggest a different approach and hypothesis, and start no further attempts. |

## Current implementation

- The [local Inkling probe](scripts/inkling_probe.py) ran the original Small checkpoint
  on one RTX 5090 with [packed experts](scripts/inkling_packed.py) and no group-chat
  adapter. Scaling eight rows by 1.01 changed 7 of 14 individual replies. Restoring the
  projection reproduced all original tokens and first-token scores. Batch composition
  changed some answers, so each comparison needs its own matching baseline.
- The [GEPA experiment](scripts/inkling_gepa.py) compares independent edits with a fixed
  sweep on eight public prompts using a [local judge](scripts/inkling_judge.py). In one
  50-attempt run per method, both reached 14/23 from 11/23. All 20 edits in common
  reproduced identical tokens and grades. Only GEPA tried magnitudes beyond 1%, so
  this run cannot isolate the effect of feedback. Neither method passed either Krama
  case. Final replay matched all eight original replies. The scripts still own the
  loop. The D12 SDK session and fluent-speaker review remain open.
- [Experimental trials](packages/python/src/wsm/trial.py) already record edit source, starting checkpoints and outcomes. [`wsm trial view`](docs/cli.md#run-an-experimental-modal-trial) reads one public journal as JSON lines. The searchable plain-text history across comparisons in D10.2 remains design work.
- The [experimental trial journal](packages/python/src/wsm/trial.py) marks an unfinished action as `outcome_unknown` on reopening. Continuing a live comparison after its client disconnects remains design work.
- The [trial CLI](docs/trials.md) can list shapes and read indexed values from a retained checkpoint. A separate local prototype ran the plain-text loop on one synthetic text model. It supports probing and refining from the original weights. It has one interactive process. Separate commands sharing that process and integration into the WSM CLI remain unimplemented.
- A separate local experiment with the [synthetic text fixture](scripts/benchmark_fixture.py) tested 14 row groups in two directions. Four edits improved the first screening case without hurting the second. After refining the scale, the selected edit slightly worsened loss on 12 of 14 unseen token pairs. This illustrates why a search score alone cannot establish generalization.
- [Local execution](docs/cli.md#execute-a-local-edit) already defaults to CPU. An agent can request CUDA with `--device cuda` and check the requested device in `run.json`.
- The [benchmark runner](packages/python/src/wsm/benchmark.py) already copies evaluation files and checks the model directory by digest. Automatic storage choices by input size remain design work.
- The [experimental benchmark](docs/benchmark-protocol.md#scoring) measures regression against unchanged weights and checks one regression threshold. The live comparison rules for user-selected capabilities are still design work.
- The [SDK loader and evaluator](packages/python/src/wsm/editing.py) use a causal language model and text prompt/target pairs. They cannot run the audio check in D6. The [existing training workflow](README.md#experimental-agent-trials-and-tinker) trains the editing agent, leaving speech model adaptation outside that workflow.
- The [local agent instructions](README.md#use-wsm-with-a-coding-agent) prohibit training. The [Python runner](docs/coding.md#python-execution-permissions) executes trusted code with the caller’s permissions, so it cannot enforce D7 for arbitrary scripts.
- [Local execution](docs/coding.md#run-an-editing-file-from-the-repository) runs one trusted Python edit at a time. Each successful run publishes a full checkpoint. The [runner](packages/python/src/wsm/program.py) records source and case digests and scores the reloaded checkpoint before publication.
- On a synthetic text model, two successive CLI edits scaled rows 24–31 by 1.02 and rows 20–27 by 0.98. A fresh checkpoint load and a separate experiment copying the final rows 20–31 onto the original both reproduced the exact weights, tied storage and all 16 public case scores. The D5 patch commands and export from a live comparison remain design work.
- [Public evaluation](packages/python/src/wsm/editing.py) reports target-token loss per case and an aggregate. These scores alone cannot tell the agent which generated answers changed.
- [Experimental trials](docs/trials.md) advance to each successful checkpoint. The [local agent workflow](README.md#use-wsm-with-a-coding-agent) instead asks the agent to start every candidate from the original snapshot.
