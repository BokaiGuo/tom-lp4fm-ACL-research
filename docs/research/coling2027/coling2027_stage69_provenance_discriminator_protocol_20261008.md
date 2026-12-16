# Stage 69 provenance discriminator protocol

Date specified: 2026-10-08

Status: retrospective reviewer-facing reanalysis of already-scored Stage 69
rows.  This is not a prospective preregistration and cannot replace a fresh
generic-distractor experiment.

## Question

The binary-versus-typed gap is non-negative by construction.  The sharper
question is whether a candidate gains capture specifically when the same
candidate string is assigned an active provenance in the story, rather than
remaining a merely mentioned but inactive location.

Stage 69 contains a matched three-cell topology for every world, linguistic
arm, context length, and lexical rotation:

1. `role_decoy`: the `other_agent` candidate is another character's belief;
   the `object_distractor` candidate is an unused container.
2. `object_decoy`: the `object_distractor` candidate is the location of a
   separately tracked object; the `other_agent` candidate is an unused
   location.
3. `role_object_decoy`: both candidates have active provenance.

Candidate strings and role-to-token assignments are identical across the
three cells.  The query-aligned instruction asks for the queried character's
belief in every cell.

## Estimands

For the other-agent candidate, compare `role_decoy` with `object_decoy`:

```text
agent joint excess capture
  = P(binary correct and other-agent score > belief score | role_decoy)
  - P(binary correct and same candidate score > belief score | object_decoy)
```

Also report the analogous difference conditional on binary correctness and
the paired change in candidate-minus-belief margin.  Reverse the roles for the
object-provenance contrast: compare the object candidate in `object_decoy`
against the same candidate in `role_decoy`.

All intervals use 10,000 bootstrap resamples of the 40 `crossed_item_id`
worlds, carrying every arm, length, rotation, and topology cell together.

## Reviewer robustness gate

Treat source-specific capture as supported across the two named checkpoints
only if, for both Qwen2.5-7B-Instruct and Llama-3.2-3B-Instruct:

1. the lower 95% bound of conditional agent excess capture is above 5
   percentage points;
2. the lower 95% bound of the paired agent-margin gain is above zero; and
3. the point estimate has the same positive direction at 1,024 and 2,048
   tokens.

This gate is deliberately stronger than showing a positive nested-metric gap.
It was written after Stage 69 scores existed, so passing would motivate a new
prospective replication; failing is a real boundary and forbids a portable
source-specificity claim.

## Claim boundary

Allowed on a pass: in the two named Stage 69 profiles, assigning the matched
candidate another-agent provenance increases its capture beyond an inactive
mentioned-location control.

Required on a failure: describe the typed audit as a general
pairwise-versus-multi-candidate measurement gap.  Do not claim that active
other-agent provenance is a cross-model amplification law.

Forbidden in all cases: internal source representations, causal routing,
human-like theory of mind, or unrestricted model-family generality.
