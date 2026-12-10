# Stage 60: independent checkpoint-geometry replication

Date frozen: 2026-09-30. The protocol was written after 200/2,640 Base rows had
been checkpointed, but before any Stage 60 log probabilities or effects were
inspected.

## Question

Does the checkpoint-specific typed-topology geometry observed on the original
30 worlds survive on the 40 item-disjoint Stage 58 worlds?

The same frozen 2,640 prompts are scored by Qwen2.5-7B-Instruct and the matched
Qwen2.5-7B Base checkpoint. The queried-belief binding margin is the queried
belief log probability minus the strongest typed competitor. The estimand for
each linguistic axis is

`Gamma = joint role-object effect - mean(role-only effect, object-only effect)`.

World, not prompt row, is the sampling unit. Each world is averaged over 1,024-
and 2,048-token contexts after computing topology interactions within length.

## Frozen hypotheses

The hypotheses are transferred without refitting from the completed Stage 59
30-world Base analysis.

### Base checkpoint

1. Description order: `Gamma > 0`.
2. Negation/evidential wording: `Gamma < 0`, the opposite of the Instruct
   checkpoint's frozen direction.
3. Reference form is descriptive only because its Stage 59 interval crossed
   zero; this protocol does not attempt to confirm a null without a previously
   justified equivalence bound.

Each confirmatory Base axis passes only if its 95% world-bootstrap interval is
strictly in the frozen direction, both context-length means have that direction,
and its Holm-adjusted directional world sign-flip p-value is at most .05. Holm
correction covers the two confirmatory Base axes.

### Paired Instruct-minus-Base checkpoint contrast

Transferred Stage 59 directions are positive for description order, negative
for reference form, and positive for negation/evidential wording. Each axis
passes only if its paired-world bootstrap interval, both length-specific paired
means, and its Holm-adjusted directional sign-flip test agree. Holm correction
covers all three paired contrasts.

## Completeness and decision rules

- Both checkpoints must contain exactly 2,640 unique stimulus IDs over the same
  40 crossed worlds and 240 parent groups.
- The Stage 58 source decision must establish zero latent-signature overlap with
  the earlier source pool.
- Base geometry replication is `validated`, `partial`, or `failed` for 2/2,
  1/2, or 0/2 confirmatory axes.
- Paired checkpoint separation is `validated`, `partial`, or `failed` for 3/3,
  2/3, or fewer than 2/3 axes.

## Claim boundary

A positive result supports an independently replicated checkpoint difference in
behavioral answer-interface geometry on this matched Base/Instruct pair. It does
not identify instruction tuning as the cause, establish model-family transfer,
or license an internal causal source-selection mechanism.

