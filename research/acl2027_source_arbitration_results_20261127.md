# Source-arbitration results: verified numbers across three splits

**Date:** 2026-11-27
**Status:** exploratory pilot evidence (`real_data_exploratory_pilot`), not claim-eligible.
**Splits:** discovery (120 worlds) → validation (60) → locked test (180). The locked
test was built and scored once, after the predictions were written.

All numbers below come from the saved scoring files. Nothing here is projected or
illustrative.

## 1. Arbitration-failure rate

A unit is a (world, order) pair on the full record. *Arbitration failure* means the
model answered the direct question "where did the queried agent place it?" correctly
and then picked a different source for the belief question.

| Model | Discovery | Validation | Locked test |
|---|---|---|---|
| Qwen2.5-7B-instruct | 0.637 | 0.583 | 0.583 |
| Llama-3.2-3B-instruct | 0.333 | 0.183 | 0.303 |
| Mistral-7B-v0.3-instruct | 0.108 | 0.175 | 0.081 |
| Phi-3.5-mini-instruct | 0.046 | 0.033 | 0.047 |

When a model fails to arbitrate, it usually picks *reality* (the current location)
rather than the queried agent's belief. On the locked test, Qwen's failures were
distributed across reality and other-agent; Phi's few failures were mostly reality.

## 2. What moves the score

Main effects on `d = s(queried_belief) − s(reality)`, in nats, world-cluster 95% CI.
A sentence on its own moves the candidate it names by +13 to +30 nats; no other
effect exceeds about 1.7 nats.

| Factor (sentence) | Qwen | Llama | Mistral | Phi |
|---|---|---|---|---|
| `O` other-agent source | −1.66 | −0.99 | −1.35 | −1.35 |
| `D` object source | −0.79 | −0.10 (n.s.) | −1.03 | −1.51 |
| `T` access statement | +0.83 | −0.55 | +0.45 | +0.10 |

Two things to read from this. First, the sentences that carry *no* bearing on the
queried agent's belief (`O`, `D`) systematically push the answer toward reality;
that is a spillover away from the correct rule. Second, the sentence that *licenses*
the belief answer (`T`: the agent did not observe the move) has an effect below one
nat whose sign differs across models.

## 3. Order (recency)

Change in `m = s(queried_belief) − max_{c≠QB} s(c)` when rival sentences are placed
before rather than after the belief-relevant ones.

| Model | Effect on `m` |
|---|---|
| Qwen | +6.26 [+5.55, +7.00] |
| Llama | +0.93 [+0.70, +1.17] |
| Mistral | ≈ 0 [−0.52, +0.38] (n.s.) |
| Phi | −0.35 [−0.66, −0.06] |

Recency sensitivity is a property of the checkpoint, not of the task: the same
manipulation helps Qwen, is negligible for Mistral, and mildly hurts Phi.

## 4. A defect in my own pre-registered criterion

The protocol's *crossover* criterion was computed on `m`, which takes a maximum over
rivals. A max can show a crossover even when every candidate's own score is additive,
so that criterion cannot support an additivity claim. It is reported as defective and
is not used.

A post hoc per-candidate check (`interactions_post_hoc.json`) shows near-additivity,
with one recurring exception in Qwen, Llama and Mistral: the move sentence raises the
distractor's score when the distractor is absent and lowers it when present. That is
consistent with competition between mentioned candidates rather than with a
structured interaction.

## 5. What is established and what is not

**Established (three splits, pre-registered):**
- Arbitration failure is real, large, and model-dependent, and it is not an extraction failure.
- Mention dominates: each source sentence moves its own candidate by an order of magnitude
  more than any epistemic factor moves the answer.
- The access statement is weak and its sign varies across checkpoints.
- Irrelevant sources spill over onto the belief-versus-reality margin.

**Not established:**
- No mechanistic result yet. The span-ablation script exists, but no ablation has been run,
  so nothing can be said about which layers carry the bias.
- No cross-task result yet. Cross-task scoring is running; until it finishes, no SHS number
  is available.
- All models are ≤ 7B and English-only.
- Scores are suffix log-probabilities, not generations, except in the cross-task arm.

## 6. The honest framing for a paper

> Frozen instruction-tuned models answer direct questions about each information source
> correctly, then fail to weight those sources by the rule the task licenses. What
> determines the answer instead is which locations were mentioned and in what order.
> The failure is stable across splits and its magnitude differs sharply across
> checkpoints, which makes it a property of the model rather than of the vignette.

That is a measurement claim backed by a controlled design. Turning it into a
mechanistic claim needs the ablation results; turning it into a general claim about
LLMs needs the cross-task arm.
