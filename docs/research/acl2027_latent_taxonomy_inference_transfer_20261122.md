# Inference-only transfer from latent-taxonomy studies

> **Superseded (2026-11-22):** merged into [`acl2027_behavioral_mainline_protocol_20261122.md`](./acl2027_behavioral_mainline_protocol_20261122.md). Retained for provenance only.

**Status:** internal research addendum, 2026-11-22; not externally timestamped
and not claim-eligible.

## Scope constraint

The reviewed latent-taxonomy study uses continued pretraining to identify a
training-data cause. This project explicitly does **not** pretrain, continue
pretraining, fine-tune, edit weights, or run optimizer steps. Therefore its
training-level causal claim is not imported. We transfer only its falsifiable
inference-time diagnostics: graded source relations, matched controls,
permutation-null representation tests, and conflicting in-context structure.

## Revised question

Can a frozen checkpoint be made to behave as if it is following a latent
source taxonomy by supplying controlled demonstrations, and does that
context-implied regrouping change the exact candidate-set winner on held-out
worlds? This tests contextual reorganization, not the origin of a weight-level
taxonomy.

## A2-inference design

Use the existing fixed-checkpoint corpus and preserve world, query, candidate
strings, and answer identity. Construct four token-budget-matched banks:

1. **consistent:** demonstrations support the intended relation
   (queried-belief < reality < direct-observation, or the frozen relation
   specified in the manifest);
2. **conflicting:** demonstrations support the opposite relation;
3. **relation-shuffled:** same source labels and lexical inventory, but source
   relations are permuted across examples;
4. **irrelevant:** same length and answer-format statistics with no source
   relation.

Cross 0/1/2/4 demonstrations, three positions (early/middle/late), and two
semantically equivalent representations (fluent prose and typed table). The
query remains last. Candidate strings are byte-identical across all arms.

The primary outcome is exact winner migration `W`, with `V`, hidden failure
`H`, and context response curve as secondary outcomes. Inference is clustered
by world, with template and lexicon held out jointly. The main contrast is
consistent versus relation-shuffled, not consistent versus no-context alone.

## Falsifiers and interpretation

- If consistent demonstrations do not outperform token-matched shuffled and
  irrelevant controls on held-out exact `W`, reject a contextual source-
  taxonomy account for the tested checkpoint.
- If only fluent prose moves `W` but typed-table does not, report a
  representation/interface effect.
- If conflicting demonstrations override from the first shot, report a
  context-prior override curve; do not call it a learned taxonomy.
- If the effect transfers to a held-out representation and predicts the
  locked-test winner, this supports a checkpoint-conditional contextual
  reorganization effect.
- Because the N0 probability/rank audit is currently exploratory and did not
  pass, no neuron-gate or gate-reopening interpretation is licensed yet.

## Relation to the reviewed training study

The reviewed study motivates a useful analogy: shared source relations may be
represented more efficiently than unrelated ones. In this project that
analogy is tested by context-induced regrouping and held-out winner prediction,
not by claiming that training data created the grouping. A future training
study would be a separate project and cannot be used to upgrade the present
ACL 2027 evidence.

## Execution gates

1. Freeze demonstration text, source-relation labels, position schedule,
   token-budget matching, and exclusion rules before scoring.
2. Run a renderer-only audit: candidate bytes, prompt hashes, token counts,
   semantic-equivalence checks, and world/template/lexicon disjointness.
3. Obtain the required upstream authorization and run the existing frozen
   joint scorer on discovery and validation; locked test remains untouched.
4. Fit no model-selection rule on locked test. Only after promotion, run
   activation extraction and any authorized inference-time intervention.

This branch is a safer replacement for the proposed continued-pretraining
experiment under the project's no-pretraining constraint.
