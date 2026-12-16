# Qwen2.5-3B full-sequence source-identifiability protocol

Date frozen: 2026-10-01, before any Qwen2.5-3B complete-sequence score for
this experiment was produced.

## Question

Does the binary-correct/typed-wrong measurement gap survive a complete
two-token answer interface in Qwen2.5-3B-Instruct?

This is a scale/checkpoint replication within the Qwen2.5 family. It is useful
while the independent-architecture Mistral checkpoint downloads, but it is not
cross-family evidence.

## Frozen design and gate

- Reuse the already frozen 20-world Qwen two-token manifest without changing
  prompts, candidates, axes, arms, lengths, or world selection.
- Score all 720 rows and four typed candidates by summed autoregressive log
  probability over both answer tokens.
- Require 720 finite, prompt-identical rows, 20 worlds, 120 parent groups,
  exact 1,024/2,048-token prompts, and exactly two tokens per candidate.
- Define hidden wrong-source capture as queried belief above reality but not
  above all three typed competitors.
- The single confirmatory gate passes only if the 95% world-bootstrap interval
  for the hidden wrong-source rate has a lower bound above zero, using 20,000
  draws and seed 7301.

The three linguistic-axis topology interactions and their world-bootstrap
intervals are frozen secondary diagnostics, not confirmatory transport gates.

## Claim boundary

Passing permits a named-checkpoint, fixed-interface scale-replication claim.
It does not establish independent-family transport, arbitrary-vocabulary
invariance, natural-language prevalence, internal causal source selection, or
a causal effect of model scale.

This is a research-only protocol. It does not modify the manuscript or any
submission package.
