# Stage 62: Qwen2.5-3B-Instruct scale replication

Date frozen: 2026-09-30. This protocol was written after a 24-row model-load
and strict-tokenization smoke test, but before the 2,640-row score file or any
3B topology effects were inspected.

## Question

Do the two independently replicated behavioral answer-interface effects from
Qwen2.5-7B-Instruct survive at the smaller Qwen2.5-3B-Instruct checkpoint?

The 3B checkpoint scores the exact frozen Stage 58 manifest: 40 item-disjoint
worlds, three typed pressure topologies, two context lengths, and 11 language
arms per parent group. The binding margin is the query-specified queried-belief
log probability minus the strongest typed competitor. For each language axis,
the topology interaction is

`Gamma = joint role-object effect - mean(role-only effect, object-only effect)`.

World is the sampling unit. Interactions are computed within context length and
then averaged over the 1,024- and 2,048-token conditions.

## Frozen hypotheses

Only the two axes that passed independent replication at 7B are confirmatory:

1. Description order: `Gamma > 0`.
2. Negation/evidential wording: `Gamma > 0`.

Reference form is descriptive because its independent 7B interval crossed
zero. No equivalence claim is attempted without a frozen equivalence bound.

Each confirmatory axis passes only if its 95% world-bootstrap interval is
strictly positive, both context-length means are positive, and its Holm-adjusted
directional world sign-flip p-value is at most .05. Holm correction covers the
two confirmatory axes.

## Completeness and decision rules

- The 3B and reference 7B files must contain exactly the same 2,640 unique
  stimulus IDs, prompt hashes, 40 worlds, and 240 parent groups.
- All scored candidate log probabilities and binding margins must be finite.
- Every candidate answer must be exactly one token under the 3B tokenizer.
- The Stage 58 source audit must retain zero latent-signature overlap with the
  earlier source pool.
- Scale replication is `validated`, `partial`, or `failed` when 2/2, 1/2, or
  0/2 confirmatory axes pass.

The reference-form estimate is always reported but cannot affect that tier.

## Claim boundary

A positive result supports transport of the two tested behavioral
answer-interface effects from Qwen2.5-7B-Instruct to Qwen2.5-3B-Instruct on the
same independent worlds. It does not establish transfer to another model
family, isolate parameter count as a cause, or identify an internal causal
source-selection mechanism.

