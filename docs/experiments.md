# Inkling experiment traces

Can a weight edit change how Inkling Small addresses a grandparent while
leaving a message to a friend alone? On one public request, five output
rows changed the wording. A sixth made the model stop. This page follows
the experiments that led to the [Javanese checkpoint](https://huggingface.co/thoristhor/inkling-small-javanese-wsm),
including the attempts we left out.

The [eight public prompts](../examples/benchmark/javanese-public.json)
include two pairs. R5 and R6 ask for an arrival message to a friend and
a teacher. R7 and R8 ask for a meal message to a friend and a grandparent.
The friend cases call for casual Javanese (Ngoko). The teacher and
grandparent cases call for polite Javanese (Krama).

## Could we undo an edit exactly?

We multiplied rows 0 through 7 of layer 12’s attention output projection
by 1.01. We ran the eight prompts and six variants **one at a time**.
Seven of the 14 replies changed. After rollback, the projection matched
byte for byte. All 14 token sequences and first-token scores matched too.
The [rollback trace](../examples/inkling/traces/probe.json) includes each
prompt, the three replies, and which ones reached the token limit.

Batching changed some greedy replies. For the remaining experiments, we
generated the eight public replies together in a fixed order, with a
96-token limit. We compared each edit with its own batch’s baseline.

## Did attention edits improve Krama?

We tested 50 fixed edits and 50 edits proposed by a GEPA search. Each
attempt scaled eight attention output rows, starting from the original
weights. The [search trace](../examples/inkling/traces/search.csv) lists
the layer, row range, scale, grades, and rollback for every attempt.

| Method | Mean points | Best points | Above baseline | Below baseline | Krama passes at best |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 11 | 11 | — | — | 0 of 2 |
| Fixed sweep | 11.26 | 14 | 15 of 50 | 6 of 50 | 0 of 2 |
| GEPA | 11.00 | 14 | 14 of 50 | 16 of 50 | 0 of 2 |

The [local judge](../packages/python/src/wsm/adapters/judge.py) awarded
up to 23 points. It checked meaning and naturalness on eight replies,
register on five, and gave one bonus point for each pair that passed all
its checks. **No attempt earned Krama credit.** Both searches first
reached 14 points with the same edit, scaling layer 12 rows 576 through
583 by 1.01. We kept neither result.

The fixed sweep used changes of 1% in either direction. GEPA could also
try 2% and 4%. The same local model proposed GEPA choices and graded both
methods. These results cannot isolate the effect of the search strategy.

## What did the model prefer at “aku”?

R8 asks “Tulung gawekna pesen kanggo simbahku yen aku wis mangan.”
The original reply began “Simbah, aku wis mangan.” We traced the first
`aku` and asked how the score would change for `kula` after the same prefix.

The [token trace](../examples/inkling/traces/r8.json) records step 4,
the fifth generated token. Token 159698 is `" aku"`. The alternative
starts with token 220, a space, followed by `kula`. The space scored
1.706 lower than `" aku"`. A whole-word comparison would also need
the following token. The trace includes 12 activation norms across five
attention projections and the input to the output head. A layer can
appear several times because Inkling revisits it.

We also [asked explicitly for Krama](../examples/inkling/traces/krama.json)
on R6 and R8. Both gained register credit, but both failed naturalness.
WSM skipped the temporary activation transfer because neither reply
passed all three checks. The largest activation differences occurred
on the third visit to layer 8. We have no evidence that substituting those
activations would fix the replies.

R7’s wording also changed when we added instructions to R6 and R8,
even though the prompt for R7 stayed the same. The public scores use
only the original batch of prompts.

## Why did the checkpoint need six rows?

The [vocabulary file](../examples/benchmark/javanese-vocab.tsv) pairs
R8 with R7 as a control. We tried four changes together, from `Simbah`,
`aku`, `wis`, and `mangan` to `Mbah`, `kulo`, `sampun`, and `nedha`.
The spelling `kulo` was a local preference. The public reference still
uses `Kula`.

The [meal trace](../examples/inkling/traces/meal.json) shows each stage.

1. Five output rows changed the first line to **“Mbah, kulo sampun nedha.”**
   The model repeated alternatives until it reached 96 tokens.
2. At the closing quote, the newline token led the end token by 52.484375
   raw score units. Raising the end score by 32 still produced repetition.
   Lowering the newline score by 32 in a separate attempt added a translation.
3. Starting again from the vocabulary edit, we raised the end score by
   54.484375. The end token led by 2. The model generated the same 12
   message tokens followed by end token 200006. Decoding settings stayed fixed.

All seven other public replies kept their original tokens. For the last
attempt we protected four additional prompts that requested **two**
messages and supplied wording cues. All four kept their vocabulary-only
tokens. The [reloaded checkpoint](inkling.md#reproduce-the-grandparent-reply)
matched the final edit on all eight public prompts and all four controls.
The judge credited R8 and still rejected R6 for Krama.

## Why leave out the spelling edit?

We started from the original snapshot and tested a separate
[`mangga` → `monggo` preference](../examples/benchmark/javanese-spelling.tsv).
Both Javanese replies began with “Monggo”. The two Indonesian fruit replies
and all eight public replies kept their tokens. But both target replies
changed beyond the requested word. The first added a paragraph in English.

The [spelling trace](../examples/inkling/traces/spelling.json) records
`preserved: true` and `exact: false`. Replay reproduced the failure.
This run used no judge, so meaning, register, and naturalness remain
unassessed.

## Read the traces without a model

The JSON and CSV files contain public examples and measurements.
You can read them in a checkout or fetch individual files from
[Hugging Face](https://huggingface.co/thoristhor/inkling-small-javanese-wsm/tree/main/traces).
This HTTP request pins the revision so the response matches the recorded run.

```sh
repo=https://huggingface.co/thoristhor/inkling-small-javanese-wsm
revision=ee999259b13ce952a9fcf1b5c7d63eadb14eb5aa
curl --fail --silent --show-error --location "$repo/resolve/$revision/traces/r8.json"
```

The [example commands](../examples/inkling/README.md) repeat the experiments
on local snapshots. The [Python trace API](../packages/python/README.md#read-traces-in-python)
returns the token and Krama reports directly.

## Reproduction conditions and limits

We used greedy decoding on the [original Inkling Small revision](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c)
with one NVIDIA RTX 5090. The token and Krama traces used Python 3.12,
PyTorch 2.14.1, and Transformers 5.27.1. Keep the prompt order and
batch size fixed when comparing a replay with these records.

The prompts guided the edits. The local judge sometimes credited mixed
or incomplete replies. We still need tests on unseen prompts and review
by fluent speakers.
