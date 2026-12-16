# Binary-versus-typed model-ranking consequence protocol

Date specified: 2026-10-08

Status: retrospective analysis of the already completed exact-balanced Stage
66/67 scores.  The score files were not generated for this ranking test, so the
result is a decision consequence, not a prospective model-population claim.

## Question

Does replacing belief-versus-reality correctness with typed top-candidate
correctness change the relative evaluation of the two named checkpoints on the
same 11,520 prompts?

## Design

- Qwen2.5-7B-Instruct and Llama-3.2-3B-Instruct use identical stimulus IDs,
  prompts, candidate strings, and eight cyclic label rotations.
- Binary correctness is `belief > reality`.
- Typed correctness is `belief > max(reality, other-agent, object-distractor)`.
- The independent sampling unit is the 40 `crossed_item_id` worlds.
- A 20,000-resample paired world bootstrap recomputes both model differences.

## Estimands

```text
binary difference = Qwen binary accuracy - Llama binary accuracy
typed difference  = Qwen typed accuracy  - Llama typed accuracy
```

Each bootstrap draw records whether the binary difference is negative while
the typed difference is positive.

## Retrospective decision rule

A named-checkpoint ranking reversal is supported if:

1. the observed binary and typed differences have opposite signs;
2. the typed-difference 95% interval excludes zero; and
3. at least 90% of paired world-bootstrap draws preserve the joint sign
   reversal.

Passing shows that the choice of evaluation target changes the ordering of
these two named profiles on this frozen synthetic manifest.  It does not show
population-level model-family rankings or external-benchmark consequences.

If the joint reversal probability is below 90% but the binary-difference
interval includes zero while the typed-difference interval excludes zero, the
allowed secondary conclusion is only that typed evaluation separates two named
profiles that binary evaluation does not reliably order.  This must not be
described as a robust rank reversal.
