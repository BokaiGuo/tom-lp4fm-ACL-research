# Where the paper stands after Gate A2 and B1 (decision note)

**Date:** 2026-12-09
**Status:** internal planning. No new measurement.

## What the mainline actually returned

| Question the protocol asked | Result |
|---|---|
| Do consistent demonstrations beat shuffled and irrelevant ones? (A1) | **Yes**, 3 of 4 models; Phi fails in the opposite direction |
| Does that advantage transfer to a held-out representation? (C1) | Yes for Qwen and Mistral; no for Llama; not evaluable for Phi |
| Does `C_sep` — policy-separation coverage — predict exact-winner success? (A2) | **No**, 0 of 4. Coefficient sign inconsistent; within-bank-type correlation ≈ 0 |
| Does the model compose two binary relations into an unseen ternary one? (B1) | **No**, 0 of 4, but in two different ways |
| Can an explicit instruction supply the missing licence mask? | **No** (two-sided probe): polarity does not separate the conditions |

## The two facts that decide the paper

**1. The interesting failure is competition, not comprehension.** Placement-only is exactly
1.00 in all twelve model-by-split cells; adding one sentence that names another licensed
candidate takes Qwen to 0.05–0.16. Naming a non-candidate location does nothing. That is a
controlled, replicated, pre-registered result with a mechanism-shaped explanation at the
level of candidate competition.

**2. The natural formalizations of that failure do not survive.** `C_sep` (a scalar
separation coverage) and binary-to-ternary composition were the protocol's two
methodological contributions. Both fail across the panel, and `C_sep` fails with an
inconsistent sign, which is what a null effect looks like rather than a power problem.

## The paper this supports

A measurement-and-refutation paper, not a composition paper:

> Frozen instruction-tuned models extract every information source correctly and then fail
> to weight sources by the relation the task licenses. The failure is driven by competition
> among licensed candidates: it appears when a second licensed candidate is named and
> disappears when it is not, and its size is a stable property of the checkpoint. Two
> natural explanations — that demonstrations work by separating rival policies, and that
> models can be made to compose or to apply the licence relation — are tested and fail.

The negative results are not a weakness here; they are the paper's second contribution,
because both explanations are ones a reader would propose first.

## What is still missing for that paper

1. **Scale.** The four frozen checkpoints are ≤ 7B and English-only. **Partially
   addressed:** Qwen3-8B was added post-freeze (2026-12-10) and changes the picture —
   its move-sentence displacement is 0.508 against Qwen2.5-7B's 0.150, and it is the only
   model whose answer follows an explicit licence instruction in both directions
   (0.533 vs 0.008, margin 0.525). So within the Qwen family both effects are ordered by
   generation. This does not test scale: 7B → 8B with a training-generation change
   confounds the two. A 13–14B checkpoint needs ~10 GB of freed disk.
2. **A mechanism result.** Three interventions failed their controls. Without one, the
   competition account is behavioural only, and §4.7 of the results draft says so.
3. **The cross-task arm** already shows heterogeneity but its ICL null is uninterpretable
   (accuracy 1.000 from world knowledge), so it cannot carry the "not a global mention
   counter" claim without an arbitrary-label variant.

## Consequence of the Qwen3-8B result for the claim

The "missing step function" reading is not dead — it is scoped. For the four frozen
models an instruction cannot restore the licence relation; for Qwen3-8B it can. The
honest sentence is that the failure and its repairability are both properties of the
checkpoint, and that they move together with training generation inside one family. Any
stronger statement (that newer training fixed it, or that it is a general capability
frontier) is not identifiable from one model per generation, and is not made.

## What should not be done

- Do not reopen the locked test to enlarge the B1 discriminating subset (80 rows). It is
  opened once, after the freeze, and the freeze has no external timestamp.
- Do not report the first mask probe's Qwen recovery as evidence for an instruction-supplied
  mask. The two-sided probe withdrew it.
- Do not pool models. Every quantity is per checkpoint by protocol.

## Immediate queue

1. Finish the five-tokenizer bank rebuild; verify every `prompt_sha256` against the frozen
   bank; score Qwen3-8B on A, B, and both mask probes.
2. If Qwen3-8B reproduces the arbitration failure, the "older generation" escape is closed.
   If it does not, the paper's subject narrows to the previous generation, which is a
   different and still honest paper.
3. Free disk only with explicit permission; the candidate directories are old run artifacts
   under `runs/`, not model weights.
