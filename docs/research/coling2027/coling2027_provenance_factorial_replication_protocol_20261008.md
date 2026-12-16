# New-schema provenance-factorial replication protocol

Date frozen: 2026-10-08, before any scores on this manifest were produced.
Status: design validated, unscored.

## Purpose

Test whether the previously observed Qwen-positive/Llama-negative provenance
score decomposition predicts genuinely new event structures and candidate
vocabularies. This is an independent behavioral replication, not an attempt to
restore a universal positive provenance law.

## Frozen manifest

- Path: `runs/coling2027_provenance_factorial_replication_20261008/manifest.jsonl`
- SHA-256: `69c82b8a4c2d410456c2eac72ea39b9834282c5c95c3c283592edc381e2998ca`
- 96 independent worlds, 6,144 rows per model.
- Three new event schemas: calendar revision, correction-forwarding failure,
  and stale printed badge versus an unseen online reassignment.
- Six new candidate vocabularies with zero exact candidate-string overlap with
  the prospective generic-distractor pool.
- Every candidate occurs twice and is exactly two tokens under both frozen
  model tokenizers.

Each world is fully crossed with:

- provenance: other-agent belief / generic archived note;
- query relevance: main event / unrelated auxiliary event;
- assertion status: direct / reportative attribution;
- four lexical and answer-position rotations; and
- two surface realizations.

Within each provenance pair, candidate strings, positions, mention counts and
focal-to-question distance are identical. The world is the independent unit;
all 64 repeated cells remain clustered within it.

## Models and scoring

1. Qwen2.5-7B-Instruct local snapshot, 8-bit (`partial`).
2. Llama-3.2-3B-Instruct local checkpoint, float16 (`final` for the named
   checkpoint and frozen protocol).

Score complete two-token continuations by summed autoregressive log
probability. No prompt, item, schema, lexical-set or threshold selection is
permitted after inspecting either model.

For each matched other-agent/generic block, normalize scores within the four
candidate set and compute:

```text
focal shift = z_focal(other-agent) - z_focal(generic)
belief suppression = z_belief(generic) - z_belief(other-agent)
margin shift = focal shift + belief suppression
```

Reality and neutral shifts, focal top-1 capture, pairwise correctness and
full-set correctness are reported as secondary outcomes.

## Frozen primary confirmation cell

The primary replication uses `query_relevance = relevant` and
`assertion_status = direct`, averaged over all schemas, rotations and surfaces.
The directional predictions are:

1. Qwen focal shift, belief suppression and margin shift are all positive.
2. Llama focal shift, belief suppression and margin shift are all negative.
3. Paired Qwen-minus-Llama interactions are positive for all three components.

Each prediction passes only when its 20,000-resample world-bootstrap 95%
interval lies strictly on the predicted side of zero. All nine directional
tests must pass. Holm-adjusted two-sided sign-flip p-values are reported as a
secondary multiplicity audit; they do not replace the frozen interval gate.

## Factorial explanation tests

Query relevance and assertion status are prespecified moderators. Their
interactions are estimated separately for each model and schema, but no
directional promotion claim was selected for these moderators. They answer
whether the replication is localized to query-relevant direct assertions or
survives reportative and irrelevant cells. They cannot identify an internal
mechanism.

Robustness requires the primary margin-shift direction to hold in all three
event schemas and both surfaces for each model. Leave-one-world-out primary
estimates must retain the predicted sign.

## Decision rule

- `sign_reversal_independently_replicated`: all seven primary directional
  intervals pass, all schema/surface margin directions agree, and every
  leave-one-world-out estimate retains direction for both models.
- `partial_or_factorial_boundary`: at least one checkpoint reproduces its
  direction but the full conjunction fails.
- `frozen_sign_prediction_falsified`: neither checkpoint reproduces its frozen
  primary margin direction, or a direction reverses with a resolved interval.

Failure does not invalidate the candidate-set audit. It blocks the explanatory
provenance extension and triggers the preregistered stopping condition against
further checkpoint expansion.

## Claim boundary

Allowed after a pass: the named checkpoints show a prospectively replicated,
opposite behavioral response to candidate provenance on new schemas and words.

Never allowed from this experiment: source routing, an architectural cause,
human-like ToM, or unrestricted model-family generality. Natural-benchmark and
held-out option-free prediction gates remain separately necessary for a
strong-accept claim.
