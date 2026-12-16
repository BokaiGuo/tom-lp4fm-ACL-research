# Stage 63: Qwen3-0.6B generation/scale boundary

Date frozen: 2026-09-30. This protocol was written after 24-row and 32-row
model-load, tokenization, and memory smoke tests, but before the full 2,640-row
score file or any Qwen3 topology effect was inspected.

## Question

Does the description-order topology effect, which independently replicated at
Qwen2.5-7B-Instruct and transported to Qwen2.5-3B-Instruct, remain detectable
in the locally available Qwen3-0.6B checkpoint?

The checkpoint scores the exact Stage 58 manifest: 40 item-disjoint worlds,
three typed pressure topologies, two context lengths, and 11 language arms per
parent. The binding margin is the query-specified queried-belief log
probability minus the strongest typed competitor. The topology interaction is

`Gamma = joint role-object effect - mean(role-only effect, object-only effect)`.

World is the sampling unit. Interactions are computed within context length and
then averaged over the 1,024- and 2,048-token conditions.

## Frozen roles and gate

- **Confirmatory:** description order, `Gamma > 0`.
- **Boundary diagnostic:** negation/evidential wording, retaining the legacy 7B
  positive direction but not affecting the primary decision because it failed
  the already-observed 3B scale replication.
- **Descriptive:** reference form, with no equivalence claim.

Description order passes only if its 95% world-bootstrap interval is strictly
positive, both length-specific means are positive, and its directional world
sign-flip p-value is at most .05. With one confirmatory axis, no multiplicity
adjustment changes that p-value.

## Completeness

- exactly 2,640 rows, 2,640 unique stimulus IDs, 240 parents, and 40 worlds;
- exact stimulus-ID and prompt-hash pairing with the Stage 58 7B reference;
- finite candidate log probabilities and binding margins;
- every candidate answer exactly one token under the Qwen3 tokenizer;
- the Stage 58 source decision retains zero latent-signature overlap.

## Claim boundary

A positive result supports transport of description-order sensitivity to the
tested Qwen3-0.6B behavioral answer interface. A negative result establishes a
generation/scale boundary, not absence in Qwen3 generally. This single small
checkpoint cannot isolate model generation from parameter count, establish
model-family generality, or identify an internal causal mechanism.

