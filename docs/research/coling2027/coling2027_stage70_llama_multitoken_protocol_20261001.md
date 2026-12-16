# Stage 70: Llama full-sequence source-identifiability protocol

Date frozen: 2026-10-01, before any Llama multi-token model score was produced.

## Question

Does the binary-correct/typed-wrong measurement gap survive a complete
two-token answer interface in Llama-3.2-3B-Instruct?

This directly tests the interface boundary left by the Qwen-only multi-token
result. It is not a matched Instruct/Base experiment and cannot establish an
instruction-tuning effect.

## Frozen design

- Reuse the first 20 sorted independent Stage 58 worlds.
- Preserve three typed-conflict topologies, two context lengths, three
  linguistic axes, and both arms per axis: 720 rows and 120 parent groups.
- Replace each one-token location consistently by one of eight fixed location
  phrases. All four candidates must be distinct and exactly two tokens under
  the local Llama tokenizer.
- Rebuild every prompt to exactly 1,024 or 2,048 Llama tokens.
- Score each candidate by summed autoregressive log probability over both
  answer tokens.

The tokenizer-only preflight found that all eight fixed phrases are exactly two
tokens. No model scores were inspected when this protocol was frozen.

## Primary gate

For every row, define binary correctness as queried-belief sequence score above
reality, typed correctness as queried belief above all three typed competitors,
and hidden wrong-source capture as binary-correct but typed-wrong.

The primary gate passes only if:

1. all 720 unique rows have finite complete-sequence scores and exact prompt and
   candidate-length checks;
2. all 20 independent worlds and 120 parent groups are present; and
3. the 95% world-bootstrap interval for hidden wrong-source rate has a lower
   bound above zero.

Use 20,000 bootstrap draws with seed 7001. This is the only confirmatory gate,
so no multiplicity adjustment is needed.

## Frozen secondary diagnostics

Pair each multi-token row to its Stage 65 single-token parent. Report:

- full-sequence binary, typed, and hidden wrong-source rates;
- the world-level full-sequence minus single-token hidden-rate difference with
  a 95% bootstrap interval and a two-sided world sign-flip p-value;
- full-sequence, matched single-token, and full-minus-single topology
  interactions for all three linguistic axes with world-bootstrap intervals.

These diagnostics quantify interface sensitivity. A confidence interval that
includes zero is not evidence of equivalence, and no topology direction may be
selected after seeing Stage 70.

## Claim boundary

Passing permits the claim that the behavioral measurement gap survives a fixed
two-token complete-sequence interface in the named Llama checkpoint. It does
not establish arbitrary-vocabulary invariance, natural-language prevalence,
model-family generality, a matched Base/Instruct difference, or internal causal
source selection.

This is a research-only protocol. It does not modify the manuscript or any
submission package.
