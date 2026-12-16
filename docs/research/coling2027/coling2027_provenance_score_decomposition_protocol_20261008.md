# Provenance sign-reversal score-decomposition protocol

Date frozen: 2026-10-08, after observing the preregistered focal-capture sign
reversal and before inspecting score-component decompositions.

## Question

When other-agent rather than generic provenance changes focal top-1 capture,
is the matched focal-versus-queried-belief margin change carried by a relative
increase in the focal candidate, a relative decrease in the queried belief, or
both?  This is a behavioral score decomposition, not an internal mechanism
test.

## Inputs

- Frozen manifest: `runs/coling2027_generic_distractor_20261008/manifest.jsonl`
- Manifest SHA-256:
  `57d44d193df95d639f99611277a72ddeab5358cfec5dd36ab65e84842f0df546`
- Qwen scores SHA-256:
  `238732bb3c7d3361b4d1e1527f93bfbf87c6ef5c80cac3b17ac9314695241b75`
- Llama scores SHA-256:
  `1bb3db533db9901b23da48e6071679865e32e0c531dcab33c5e7114811ec5252`

No new model scoring, prompt selection, threshold tuning, or candidate filtering
is permitted for this analysis.

## Matched block and score normalization

A matched block is one world, lexical rotation, and surface realization.  It
contains the same four candidate strings under `other_agent`,
`irrelevant_object`, and `generic_mention` assignments.  The primary comparison
uses `other_agent` minus `generic_mention`.

For role (k) in row (i), define the candidate-set-normalized score

```text
z_ik = s_ik - logsumexp(s_i,belief, s_i,reality, s_i,focal, s_i,neutral).
```

Normalization removes a block-wide score offset and preserves all within-row
rankings and score margins.

## Frozen estimands

For each matched block:

```text
focal shift   = z_focal(other-agent) - z_focal(generic)
belief shift  = z_belief(other-agent) - z_belief(generic)
margin shift  = [z_focal - z_belief](other-agent)
                - [z_focal - z_belief](generic)
```

The exact identity is:

```text
margin shift = focal shift + belief-suppression component
belief-suppression component = -belief shift.
```

Reality and neutral shifts are reported to reveal redistribution to the other
candidates.  Positive focal shift is consistent with relative focal promotion;
positive belief-suppression component is consistent with relative queried-
belief suppression.  Neither term identifies an internal computation.

Primary tests:

1. within-checkpoint mean focal shift, belief-suppression component, and margin
   shift;
2. paired Qwen-minus-Llama interaction for each term;
3. sign consistency by template family, surface realization, and candidate
   vocabulary;
4. held-out-world confirmation under the fixed split below.

All intervals use 20,000 percentile-bootstrap resamples of worlds.  All rows,
conditions, rotations, and surfaces remain clustered within world.  Cross-model
interactions resample the same world indices for both checkpoints.

## Frozen discovery/confirmation split

The split is stratified by template family and candidate vocabulary.  Within
each of the 12 strata, worlds are ordered by SHA-256 of
`20261008-p3-decomposition|world_id`; the first seven are discovery and the
remaining three are confirmation.  This yields 84 discovery and 36 confirmation
worlds.  The split is used only for score-component confirmation; it does not
make the already-observed capture reversal prospective.

## Decision rule

A component is called a candidate behavioral carrier only when:

- its 95% interval excludes zero in the full pool;
- its point-estimate sign matches in discovery and confirmation;
- the confirmation interval excludes zero; and
- its sign is not reversed in either surface or any template family.

If neither component passes, the sign reversal remains unexplained.  If one or
both pass, the result licenses a confirmatory prediction for new lexical sets
and event schemas, not a mechanism claim.  No checkpoint expansion is allowed
to rescue a failed decomposition.

## Claim boundary

This reanalysis can identify which observable score term carries a matched
behavioral contrast.  It cannot establish attention, representation, causal
routing, architecture-level explanation, or model-family generality.  A
strong-accept promotion still requires a preregistered replication on new
schemas and lexical sets, plus natural-benchmark and held-out generation
consequences.
