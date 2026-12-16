# Accuracy--source identifiability audit (frozen analysis protocol)

Date frozen: 2026-09-30

This audit tests a narrow measurement claim using already-scored logits. It does
not test an internal causal mechanism, and it does not treat the stored
`tom_correct` column as conventional accuracy: the current scorer intentionally
overwrites that field with typed binding correctness.

## Estimands

For each row, let `b`, `r`, `o`, and `d` be the log probabilities of the
queried-belief, reality, other-agent, and object-distractor answer candidates.
All four candidate strings must be distinct.

- Binary false-belief correctness: `b > r`.
- Typed source-control correctness: `b > max(r, o, d)`.
- Hidden wrong-source capture: binary correctness is true and typed correctness
  is false.
- Accuracy inflation: binary-correct rate minus typed-correct rate. Because the
  typed criterion is nested inside the binary criterion, this must equal the
  overall hidden-capture rate exactly.
- Conditional hidden-capture rate: hidden captures divided by binary-correct
  rows.

The binary score represents the conventional belief-versus-reality
forced-choice evaluation available from the same logits. The typed score asks
the stricter question posed by this project: whether the queried belief defeats
all typed competitors at the answer interface.

## Frozen inputs and analytical roles

1. Stage 48 Qwen2.5-7B-Instruct, 30 crossed worlds and 1,980 rows: primary
   matched-manifest estimate.
2. Stage 58 Qwen2.5-7B-Instruct, 40 item-disjoint worlds and 2,640 rows:
   independent-world confirmation.
3. Stage 59 Qwen2.5-7B Base on the Stage 48 manifest, 30 worlds and 1,980 rows:
   paired checkpoint diagnostic, not a model-family claim.
4. Multi-token Qwen2.5-7B-Instruct subset, 20 independent worlds and 720 rows:
   full-sequence robustness diagnostic.

The independent sampling unit is `crossed_item_id`, never an individual prompt
row. Dataset-level proportions are accompanied by a 10,000-resample cluster
bootstrap over worlds. Topology-, length-, and linguistic-axis breakdowns are
descriptive only.

## Frozen decision rule

The measurement distinction is validated only if all of the following hold:

1. all expected rows and unique stimulus IDs are present;
2. every row has four distinct candidate strings and finite scores;
3. there are no violations of the logical nesting
   `typed_correct <= binary_correct`;
4. the lower 95% cluster-bootstrap bound for accuracy inflation is above zero
   in both the Stage 48 primary set and the item-disjoint Stage 58 set.

The Base and multi-token results do not determine the primary decision. They
bound checkpoint and answer-interface robustness, respectively.

### Protocol amendment after the first execution

The first execution exposed a flaw in the input-validity rule: requiring zero
ties anywhere among four scores invalidated a dataset even when two losing
competitors tied and neither binary nor typed correctness was ambiguous. There
were 5/1,980 such rows in Stage 48 and 2/2,640 in Stage 58; all other input
checks passed. This amendment does not change either estimand. The full-sample
analysis retains strict `>` comparisons, so a queried-belief/top-competitor tie
is conservatively incorrect. In addition, a tie-excluded sensitivity analysis
must leave the lower cluster-bootstrap bound above zero in both Stage 48 and
Stage 58. Tie counts remain mandatory output and may not be hidden.

## Claim boundary

Passing permits the statement that a binary belief-versus-reality accuracy
score can conceal cases where another typed competitor outranks the queried
belief, including on item-disjoint worlds. It does not permit claims about an
internally represented or causally selected information source, human-like
theory of mind, model-family generality, or natural-language prevalence.

