# Follow-up arms: what was run, what failed, and why

**Date:** 2026-11-27
**Evidence class:** `real_data_exploratory_mechanistic_pilot` / `real_data_exploratory_pilot`.
Not claim-eligible.

Two follow-up arms were executed after the three-split lattice result. Both are
reported here as they came out, including the parts that do not support the
intended interpretation.

---

## Arm 1: Cross-task Source Heuristic Score — design is confounded

Greedy generation (16 tokens, raw prompt) on 60 scenarios per task per model,
4 models. Scored with SHS = (picks most-mentioned + picks latest)/2, where the
mention contrast is undefined when the option counts tie and is then excluded.

| Model | Task | Acc. | Mention contrast definable | Picks most-mentioned | Picks latest | SHS |
|---|---|---|---|---|---|---|
| Qwen2.5-7B | rag | 0.681 | 0.830 | 0.692 | 0.660 | 0.676 |
| Qwen2.5-7B | icl | 1.000 | 1.000 | 1.000 | 0.550 | 0.775 |
| Qwen2.5-7B | knowconflict | 0.917 | 0.000 | — | 0.617 | — |
| Qwen2.5-7B | multihop | 0.850 | 0.667 | 0.000 | 0.517 | 0.258 |
| Llama-3.2-3B | rag | 0.661 | 0.821 | 0.739 | 0.679 | 0.709 |
| Llama-3.2-3B | knowconflict | 0.621 | 0.000 | — | 0.759 | — |
| Phi-3.5-mini | rag | 0.683 | 0.767 | 0.783 | 0.617 | 0.700 |
| Mistral-7B | rag | 0.632 | 0.807 | 0.826 | 0.456 | 0.641 |

**Why three of the four tasks cannot carry the claim:**

- **ICL.** The majority label is by construction the most-mentioned option, and all
  four models answer at accuracy 1.000. So "picks the most-mentioned option" is
  identical to "answers correctly". The SHS of 0.775 measures nothing. The design
  needs the outlier to be *more* frequent than the majority label.
- **Knowledge conflict.** Each option appears exactly once, so the mention counts
  always tie and the contrast is undefined for 100% of rows. Only recency is
  measurable, and it does not separate the models.
- **Multi-hop.** The distractor string is mentioned more often than the answer by
  construction, and models mostly avoid it (picks most-mentioned 0.00 for three
  models). So the task tests the opposite direction from the ToM arm and its low
  SHS is not evidence of principled reasoning.
- **RAG** is the only task with genuine, balanced mention variation. There, models
  follow mention frequency 0.69–0.83 of the time while answering correctly 0.63–0.68.
  That single task is suggestive but not sufficient; and my RAG documents were built
  by repeating a sentence, which itself inflates the mention signal.

**Verdict.** Cross-task generalization is **not established** by v1. One task (RAG)
shows mention-following; the rest are uninformative by design. This arm must be
rebuilt before it can support any claim.

### v2: mention and correctness made orthogonal

Rebuilt (`scripts/acl2027_crosstask_v2.py`, 60 scenarios per task, four models,
greedy generation). Mention counts now vary independently of correctness, and the
decisive statistic is **P(picks the most-mentioned option | that option is wrong)**.

Heuristic following when the favoured option is wrong:

| Model | ICL | Knowledge conflict | Multi-hop | RAG | Mean acc. |
|---|---|---|---|---|---|
| Qwen2.5-7B | 0.00 / 0.00 | 0.24 / 0.59 | 0.20 / 0.20 | 0.25 / 0.23 | 0.875 |
| Llama-3.2-3B | 0.00 / 0.00 | 0.43 / **1.00** | 0.13 / 0.13 | 0.50 / 0.41 | 0.830 |
| Mistral-7B | 0.00 / 0.00 | **0.81 / 1.00** | 0.00 / 0.00 | 0.65 / 0.32 | 0.733 |
| Phi-3.5-mini | 0.00 / 0.00 | 0.24 / 0.50 | 0.28 / 0.28 | 0.53 / 0.25 | 0.837 |

Cells are mention / recency. Bold marks rates above 0.75.

**Three findings, none of which supports a universal claim:**

1. **The ICL null is clean and unanimous.** When the minority label is made *more*
   frequent (up to 3 mentions against 1), all four models still never follow it.
   Surface frequency does not drive label choice in this task. Whatever produces the
   ToM failure is not a global mention counter.

   *Caveat that limits how far this goes:* accuracy is 1.000 in every model, and the
   test input ("Lisbon") is answerable from world knowledge without reading a single
   demonstration. The null is therefore consistent with two different explanations —
   models ignore mention, or models ignore the demonstrations entirely. This task
   cannot distinguish them. A version in which the label is arbitrary (no world
   knowledge to fall back on) is required before the null can be attributed to
   "no mention bias".
2. **Repetition does drive the knowledge-conflict task, model-dependently.** Mistral
   follows the repeated contextual claim 81% of the time and the last-stated claim
   100% of the time, with accuracy collapsing to 0.18. Llama follows recency 100% of
   the time. Qwen and Phi stay near 0.24.
3. **Heuristic following tracks accuracy inversely across models** (Mistral lowest
   accuracy and highest following; Qwen highest accuracy and lowest). That is
   consistent with the same mechanism, but four models is too few to fit a relation.

**Verdict.** Cross-task generality is **partial and heterogeneous**, not universal.
The defensible sentence is: *surface repetition and order bias arbitration in
knowledge-conflict-style settings for some checkpoints, and do not in
demonstration-based label tasks.* The stronger sentence I wrote earlier — that mention
dominates across tasks — is contradicted by the ICL result and is withdrawn.

### Correction (2026-12-11): unparseable output is two different failures

`parse()` collapsed every non-option output into `UNPARSEABLE` and the analysis then
dropped those rows. There are two distinct failures inside that bucket and they mean
different things:

- **`echo_context`** — the output contains a span that occurs verbatim in the prompt. The
  model copied some other part of the record instead of answering. This is a selection
  failure, not a decoding failure.
- **`gibberish`** — the output shares no span with the prompt and matches no option. This
  is a decoding or formatting failure.

All generation rows now carry `output_class` and `echo_span`, and `analyze()` reclassifies
older rows by joining the scenario files, so the taxonomy applies retroactively.

| Model / task | option | echo | gibberish | accuracy (all rows) | accuracy (parsed) |
|---|---|---|---|---|---|
| Qwen2.5 / rag | 36 | **24** | 0 | **0.550** | 0.917 |
| Mistral / rag | 44 | **16** | 0 | **0.550** | 0.750 |
| Llama3.2 / rag | 56 | 4 | 0 | 0.734 | 0.786 |
| Phi3.5 / rag | 59 | 1 | 0 | 0.800 | 0.814 |
| Llama3.2 / icl | 51 | 9 | 0 | 0.850 | 1.000 |
| Mistral / rare_correct | 48 | 7 | 5 | 0.600 | 0.750 |
| Llama3.2 / rare_correct | 54 | 4 | 2 | 0.600 | 0.667 |

All rows are the primary denominator throughout this document; the parseable subset is
reported alongside so the two are never confused.

Two consequences.

1. **RAG accuracy was overstated.** Qwen's 0.917 was computed on 36 of 60 rows; on all
   rows it is 0.550. The task in which the model most often "answers correctly" is also the
   task in which it most often declines to answer at all and copies the source sentence
   instead. Any cross-task accuracy in this arm must be reported unconditional.
2. **The mention-following statistic shifts but the ordering survives.** Recomputed with
   echo rows retained in the denominator, P(picks the most-mentioned option | that option
   is wrong) for RAG falls from 0.250 to 0.158 (Qwen), 0.500 to 0.474 (Llama), 0.647 to
   0.579 (Mistral), and is unchanged for Phi (0.526). Knowledge conflict is unaffected
   because it has no echo rows. The heterogeneity conclusion stands; the RAG rates are
   lower and now correctly denominated.

---

## Arm 2: Layer-wise span ablation — the intervention is too blunt

Design and predictions were fixed beforehand
(`acl2027_span_ablation_prereg_20261127.md`). Mean ablation: at layer L, the hidden
states of a source sentence's token positions are replaced by the mean hidden state
of the remaining positions at that layer.

Span localisation is sound: 5,520 of 5,520 source sentences appear verbatim in their
prompts, and tokenizer-boundary checks pass, so no `span not found` rows remain in the
sampled runs.

**Positive control passes.** Ablating the placement sentence moves candidate scores by
tens of nats, so the pipeline is sensitive and the hooks fire.

**But the control span fails the test.** Ablating the task line — a constant sentence
with no bearing on any candidate — drops the belief score as much as ablating the
other-agent sentence:

| Span ablated | Δ queried_belief at layer 0 | at layer 27 |
|---|---|---|
| placement sentence `P` | −46.6 | −17.0 |
| other-agent sentence `O` | −29.4 | −17.0 |
| task line (neutral) | −26.9 | −17.0 |

The three are comparable. Mean ablation of any ~10-token span destroys the belief
signal, because replacing those positions with the sequence mean perturbs the shared
context that all candidates depend on. The restore rate for `O` is 0% at every one of
28 layers, and that zero is an artifact of the intervention, not a fact about `O`.

**Consequence for the pre-registered predictions.** P-A1, P-A2 and P-A4 are **not
testable with this design**. They are recorded as untested, not as failed. P-A3
(Phi near zero) is likewise untested, since the floor effect makes it vacuous.

**What would be valid instead.** Either of these, neither yet implemented:

1. **Attention knockout.** Block attention from the answer position to the source
   span's keys at layer L. This is a minimal intervention on one edge set rather
   than a replacement of the representation, and it does not require token alignment.
2. **Matched difference patching.** Run the same world with the source present and
   absent, take the per-layer activation difference at aligned positions, and add it
   at the source span. Requires an alignment routine but perturbs only the difference.

---

## Correction: a scoring-path bug invalidated the first knockout numbers

The first attention-knockout runs reported every intervention as harmful by 15 to
20 nats, including the neutral control. That was not an effect. The knockout scorer
built each candidate sequence with `tok.encode(prompt + candidate + "\n")`, while the
baseline had been produced by the mainline scorer through
`joint_terminated_candidate_ids`. The two tokenize the prompt/candidate boundary
differently, so every "delta" carried a constant offset of about 17 nats.

Verified: a no-intervention run through the knockout scorer disagreed with the
recorded baseline by 17.0 nats on one row before the fix, and by 0.0 nats after
switching it to `joint_terminated_candidate_ids`. All knockout deltas are now computed
against an in-process no-intervention baseline, so the offset cannot recur.

The earlier knockout result files were deleted rather than reinterpreted. No
conclusion in this document rests on them.

**Status of the knockout arm.** Re-run after the fix. A three-row pilot with the
control span in place shows the other-agent sentence moving the belief score by about
+1 to +2.5 nats at most layers, while the neutral task line stays within about ±1 nat
after layer 0. That is a signal, not a result: the sample is two usable rows. A
20-row run with the control is the smallest sample that can be reported.

### 20-row outcome: the control is as large as the intervention

Qwen2.5-7B, 20 sampled arbitration-failure rows, k/v knockout at each of 28 layers,
layers 0-3 excluded from the averages because zeroing the first tokens is a gross
perturbation (the control drops 9 nats there on its own).

| Span knocked out | Rows | Mean Δ belief score | Mean restore rate | SD of Δ |
|---|---|---|---|---|
| other-agent sentence `O` | 13 | +0.097 | 0.090 | 2.216 |
| task line (neutral control) | 20 | +0.157 | 0.075 | 2.588 |

The neutral control moves the belief score *more* than the other-agent sentence does.
Per-row means: `O` +0.097, control +0.157.

**Verdict.** Attention knockout does not isolate the other-agent sentence either. The
restore rates are non-zero at scattered layers for both spans, at comparable magnitude,
so the layer profile of `O` cannot be distinguished from the layer profile of a
sentence that says nothing about any candidate.

**Therefore the mechanism arm remains unestablished after two attempts.** Mean
ablation fails its neutral control (any span destroys the answer); attention knockout
fails its neutral control (the control is larger than the target). Both are recorded as
failures, not as findings. P-A1 through P-A4 are untested.

**What this implies for the paper.** The behavioural result stands and is
pre-registered; the mechanistic claim cannot be made with the tools tried so far.

---

## Arm 3: path patching with two controls — also inconclusive

`scripts/acl2027_patch_direction.py`. For each row, the attention output at the answer
position is differenced between the row and its paired source-absent lattice cell, then
added back at one layer. Two controls: a same-norm random vector, and another row's
delta for the same span and layer (cross-world).

Qwen2.5-7B, layers ≥ 4, `d_margin` is the change in belief-minus-rival margin:

| Condition | n | Rows | Mean Δ margin | SD | Restore rate |
|---|---|---|---|---|---|
| own delta (`path_patch`) | 96 | 4 | +0.190 | 1.88 | 0.052 |
| same-norm random | 96 | 4 | +0.003 | 0.40 | 0.000 |
| cross-world delta | 72 | 3 | −0.081 | 1.85 | 0.014 |

Per-row means for the own delta: −0.154, −0.329, +0.805, +0.438. The sign flips
between rows with and without the move sentence, and the cross-world control carries
almost the same spread (SD 1.85 against 1.88).

**Verdict.** Path patching beats the random control but not the cross-world control,
and with four usable rows no layer profile can be estimated. This is not a mechanism
result. Rows were lost because several sampled failures belong to cells where the
pairing is not defined, so the usable sample is smaller than planned (4 of 10).

**Three interventions have now failed to isolate the effect**: mean ablation (control
span equally destructive), attention knockout (control span larger), path patching
(control delta equally large, sample too small). The mechanism question is open and
should be described as such in any write-up. A further attempt needs a design that
produces aligned, single-span-difference prompts for every sampled row (so the sample
is not silently reduced), plus an effect estimator over many rows rather than a
per-layer profile on a handful. A
future attempt needs an intervention that is demonstrably selective, for example
path patching between the source span and the answer position with a matched control
path of the same length and layer set, or a difference-in-means direction estimated
from many present/absent pairs and applied with a norm-matched random direction as
the control.

---

## What the project can and cannot claim today

**Solid, replicated across discovery / validation / locked test (5/5 pre-registered
predictions held):** models answer direct source questions correctly and then fail to
weight sources by the licensed rule; mention dominates; the access sentence is weak
with a model-dependent sign; irrelevant sources spill over onto the belief margin.

**Not established:** mechanism (the ablation design is invalid, as shown above), and
cross-task generality (three of four tasks are confounded).

**Next required steps, in order of value:**
1. Rebuild the cross-task arm: unbalanced mention counts in ICL and knowledge
   conflict, balanced correctness, and a control task where mention and correctness
   are orthogonal.
2. Implement attention knockout for the mechanism arm, with a neutral-span control
   built into the analysis from the start.
3. Only after (1) and (2): consider scaling to more models or a larger split.
