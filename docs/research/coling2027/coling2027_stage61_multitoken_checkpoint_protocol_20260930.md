# Stage 61: multi-token checkpoint robustness

Date frozen: 2026-09-30, after Base sequence scoring was launched but before
any Stage 61 score checkpoint was inspected.

## Question

Do the independently replicated Qwen2.5 Instruct/Base topology differences
survive when the answer interface uses four length-matched two-token candidates
scored by summed autoregressive sequence log probability?

The frozen manifest contains 720 prompts from 20 independent worlds, three
linguistic axes, three typed conflict topologies, two context lengths, and two
arms per axis. The queried-belief margin is its complete sequence log
probability minus the strongest of reality, other-agent, and object-distractor
sequence log probabilities.

## Frozen hypotheses

These directions are inherited only from effects that passed Stage 60 on the
40 independent single-token worlds.

1. Base description-order topology interaction is positive.
2. Instruct-minus-Base description-order interaction is positive.
3. Instruct-minus-Base negation/evidential interaction is positive.

Base negation/evidence and both reference-form quantities are descriptive only.
No new direction may be selected from the Stage 61 results.

For each confirmatory effect, the 95% world-bootstrap interval and both
length-specific means must have the frozen direction, and the Holm-adjusted
directional world sign-flip p-value must be at most .05. Holm correction covers
the two paired checkpoint contrasts; the single Base test is reported without
an additional family multiplier.

## Completeness

Both checkpoints must contain exactly 720 unique IDs over the same 20 worlds
and 120 parent groups. Every row must use four distinct two-token candidates,
finite sequence scores, and `summed_autoregressive_logprob`.

## Claim boundary

Passing supports multi-token robustness of the specified checkpoint differences
for one matched Base/Instruct pair. It does not identify instruction tuning as
the cause, establish family-level generality, or validate the failed/null axes.

