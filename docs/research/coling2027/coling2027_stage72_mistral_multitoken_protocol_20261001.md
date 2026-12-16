# Mistral full-sequence source-identifiability protocol

Date frozen: 2026-10-01, before any Mistral model score for this experiment was produced.

## Question

Does the binary-correct/typed-wrong measurement gap survive a complete
two-token answer interface in Mistral-7B-Instruct-v0.3?

This is a named-checkpoint behavioral replication in an architecture family
distinct from the Qwen-family checkpoints. It complements the completed Llama
replication, but it is not a population-level test of model-family generality.

## Frozen design

- Reuse the first 20 sorted independent worlds from the frozen linguistic-
  pressure manifest.
- Preserve three typed-conflict topologies, two context lengths, three
  linguistic axes, and both arms per axis: 720 rows and 120 parent groups.
- Replace each one-token location consistently by one of eight fixed location
  phrases. All four candidates must be distinct and exactly two tokens under
  the local Mistral tokenizer.
- Rebuild every prompt to exactly 1,024 or 2,048 Mistral tokens.
- Score each candidate by summed autoregressive log probability over both
  answer tokens.

Tokenizer-only preflight and manifest construction may occur before weight
download. No model score may be inspected when this protocol or the manifest
is frozen.

The tokenizer-only preflight rejected the original cross-tokenizer phrase set
before any Mistral score existed. The frozen Mistral mapping is: `bin` to
`red box`, `case` to `blue box`, `closet` to `green box`, `crate` to
`black box`, `locker` to `metal box`, `pouch` to `wood box`, `tray` to
`glass box`, and `vase` to `stone box`. Each mapped phrase is exactly two
tokens under the local tokenizer. This mapping is recorded in every manifest
row and cannot be changed after scoring begins.

## Primary gate

For every row, binary correctness means the queried-belief sequence score is
above reality. Typed correctness means queried belief is above all three typed
competitors. Hidden wrong-source capture means binary-correct but typed-wrong.

The primary gate passes only if:

1. all 720 unique rows have finite complete-sequence scores and exact prompt
   and candidate-length checks;
2. all 20 independent worlds and 120 parent groups are present; and
3. the 95% world-bootstrap interval for hidden wrong-source rate has a lower
   bound above zero.

Use 20,000 world-bootstrap draws with seed 7201. This is the only confirmatory
gate, so no multiplicity adjustment is needed.

## Frozen secondary diagnostics

Report complete-sequence binary, typed, and hidden wrong-source rates. For all
three linguistic axes, report the joint-topology interaction and a 95%
world-bootstrap interval. These topology results are descriptive diagnostics;
none is a confirmatory transport gate.

## Claim boundary

Passing permits the claim that the behavioral measurement gap survives a fixed
two-token complete-sequence interface in this named Mistral checkpoint. It does
not establish arbitrary-vocabulary invariance, natural-language prevalence,
population-level model-family generality, internal causal source selection, or
a causal effect of architecture or instruction tuning.

This is a research-only protocol. It does not modify the manuscript or any
submission package.
