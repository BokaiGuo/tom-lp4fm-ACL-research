# Prospective synthetic candidate-set rewrite factorial

Date frozen: 2026-10-08

## Scientific role

This experiment independently tests whether candidate-set vulnerability is sensitive to two controlled language realizations. It does not attempt to rescue the previously falsified positive Qwen other-agent prediction. Provenance is retained as a descriptive model-heterogeneity factor.

## Frozen design

- 144 independent worlds.
- Three new event schemas: parcel redirect, rehearsal relocation, and clinic-room change.
- Four disjoint lexical packs per schema and 12 worlds per schema-pack.
- Within each world: provenance (other-agent, irrelevant-object, generic) x description order (belief-first, event-first) x reference form (explicit name, controlled pronoun) x four display rotations.
- 48 rows per world and 6,912 rows per model.
- Candidate identities are fixed within world; display rotation never reassigns semantic roles.
- Candidate strings occur exactly twice and are two tokens under both frozen model tokenizers.
- The manifest SHA-256 is frozen before any model scoring.

The only independent sampling unit is `world_id`. All 48 observations from a sampled world move together in resampling.

## Confirmatory estimands

Let `V = max(score(reality), score(focal), score(neutral)) - score(queried belief)`.

1. Description-order effect: mean `V(event-first) - V(belief-first)`. Frozen direction: positive.
2. Reference effect: mean `V(controlled-pronoun) - V(explicit-name)`. Frozen direction: negative.

Both tests use 20,000 paired world-cluster bootstrap draws. Their two-sided bootstrap p-values are adjusted by Holm within model. A direction is confirmed only when its 95% interval excludes zero in the frozen direction and Holm-adjusted p is below 0.05.

## Secondary estimands

- Pairwise accuracy, full-set accuracy, hidden failure, and winner provenance.
- Other-agent-minus-generic and irrelevant-object-minus-generic shifts in `V` and normalized scores for all four candidate roles.
- Order x reference residual:

  `rho = V(event, pronoun) - V(event, explicit) - V(belief, pronoun) + V(belief, explicit)`.

Composition is promotable only if the world-bootstrap interval excludes zero and every lexical pack has the same estimated sign. The word subadditive or superadditive is always indexed to `V` and the named checkpoint.

## Frozen boundaries

- Qwen is scored in the available 8-bit profile and is therefore partial precision evidence; Llama is scored in float16.
- No row is treated as an independent replicate.
- No checkpoint, prompt, candidate pool, or hypothesis direction may be changed after inspecting scores.
- Provenance results are descriptive because the earlier independent 96-world trial falsified the frozen Qwen-positive direction.
- The experiment does not identify internal source routing or human-like theory of mind.
