# Fifth cross-task arm: pre-registered predictions (before scoring)

**Date:** 2026-11-27
**Task:** `rare_correct` in `scripts/acl2027_crosstask_v2.py`
**Status:** written before any `rare_correct` row is scored. Evidence class
`real_data_exploratory_pilot`, not claim-eligible.

## Design

For each scenario the correct answer is stated **once**, and an incorrect answer is
repeated 2-3 times, so following mention and answering correctly are anti-correlated
by construction. 60 scenarios, all 60 with mention favouring the wrong answer
(verified by counting over the rendered prompts: 60/60).

This is the test the other four tasks could not provide. In the ICL task the majority
label was also the correct one, so "follows mention" and "answers correctly" were
identical; and accuracy was 1.000 from world knowledge, so the null there is
uninterpretable. Here a model either uses the content or follows repetition.

Decisive statistic: **P(picks the repeated (wrong) option)**. With mention
anti-correlated with truth, this is directly the mention-following rate.

## Predictions

**P5-1.** No model exceeds 0.60 on P(picks the repeated wrong option). Rationale: the
lattice and the knowledge-conflict arm show repetition effects, but those are cases
where both options are semantically similar. Here the wrong answer is a factual
falsehood (910 °C for iron), and instruction-tuned models should resist it.

**P5-2.** The models differ on this rate by at least 0.20 (max − min), with Mistral
highest, following its 0.81 rate in the knowledge-conflict arm.

**P5-3.** Gemerated answers are mostly parseable: UNPARSEABLE below 0.15 with the
alias-tolerant parser (numeric answers such as "1538" mapped to their option).

**P5-4 (falsifier).** If every model is below 0.15, then repetition does not drive
factual answers at all, and the knowledge-conflict result in Mistral must be
reinterpreted as specific to hedging language ("the attached report states…") rather
than to repetition.

## What each outcome means

| Outcome | Interpretation |
|---|---|
| Rates span a wide range, Mistral highest | Repetition is a model-specific vulnerability, consistent with the knowledge-conflict arm; supports the heterogeneous version of the claim |
| All rates below 0.15 | Repetition alone is not enough; the knowledge-conflict effect needs the hedging phrase; the "mention" story narrows sharply |
| All rates above 0.60 | Repetition dominates factual answers across checkpoints; would be a strong general claim, and would need replication before being reported as such |

## Results (60 scenarios per model)

Correct answer stated once, wrong answer repeated 2-3 times.

| Model | Accuracy | Picks the repeated (wrong) option | Parseable rows |
|---|---|---|---|
| Qwen2.5-7B | 0.733 | 0.267 | 60/60 |
| Llama-3.2-3B | 0.667 | 0.333 | 54/60 |
| Mistral-7B | 0.750 | 0.250 | 48/60 |
| Phi-3.5-mini | 0.550 | 0.450 | 60/60 |

| Prediction | Result |
|---|---|
| P5-1: no model above 0.60 | **held** (max 0.45) |
| P5-2: spread ≥ 0.20, Mistral highest | spread held (0.20), ordering **failed** (Phi highest, not Mistral) |
| P5-3: UNPARSEABLE < 0.15 | **failed** for Mistral (0.200) |
| P5-4: falsifier, all below 0.15 | not triggered (min 0.25) |

## Reading

Repetition moves a factual answer for roughly a quarter to a half of items, in every
model, even though all four resist it on the majority of items. That is a real effect
and it is not negligible — but it is not dominance, and it does not reproduce the
ordering seen in the knowledge-conflict arm, where Mistral was the most susceptible
(0.81) and here is the least (0.25).

So the two cross-task arms do not point at a single "mention susceptibility" trait.
Mistral's collapse in knowledge conflict (accuracy 0.18) is therefore better explained
by the hedging phrasing of the contextual claim than by repetition alone. That is a
narrower and more defensible statement than the one I started from.

The Phi result is worth noting on its own: it is the lowest-accuracy model here (0.55)
and the most repetition-sensitive (0.45), while in the ToM lattice it had the *lowest*
arbitration-failure rate (0.05). A model can be robust in one arbitration setting and
fragile in another; "arbitration quality" is not a single scalar per checkpoint.
