# Stage 71: DeepSeek full-sequence source-identifiability protocol

Date frozen: 2026-10-01, before any DeepSeek score for this experiment was produced.

## Question

Does the binary-correct/typed-wrong measurement gap survive a complete
two-token answer interface in DeepSeek-R1-Distill-Qwen-7B?

This is a named-checkpoint behavioral replication. Although the checkpoint was
distilled by DeepSeek, it uses a Qwen-family backbone and tokenizer, so it is
not evidence for an independent architecture family or for a causal effect of
distillation.

## Frozen design

- Reuse the first 20 sorted independent worlds from the Stage 58 manifest.
- Preserve three typed-conflict topologies, two context lengths, three
  linguistic axes, and both arms per axis: 720 rows and 120 parent groups.
- Replace each one-token location consistently by one of eight fixed location
  phrases. All four candidates must be distinct and exactly two tokens under
  the local DeepSeek tokenizer.
- Rebuild every prompt to exactly 1,024 or 2,048 DeepSeek tokens.
- Score each candidate by summed autoregressive log probability over both
  answer tokens.

The tokenizer-only manifest preflight must complete before model scoring. No
model score may be inspected when the protocol or manifest is frozen.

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

Use 20,000 world-bootstrap draws with seed 7101. This is the only confirmatory
gate, so no multiplicity adjustment is needed.

## Frozen secondary diagnostics

Report complete-sequence binary, typed, and hidden wrong-source rates. For all
three linguistic axes, report the joint-topology interaction and a 95%
world-bootstrap interval. These topology results are descriptive diagnostics;
none is a confirmatory transport gate.

## Claim boundary

Passing permits the claim that the behavioral measurement gap survives a fixed
two-token complete-sequence interface in this named DeepSeek checkpoint. It
does not establish independent-family transport, arbitrary-vocabulary
invariance, natural-language prevalence, internal causal source selection, or
a causal effect of distillation or instruction tuning.

This is a research-only protocol. It does not modify the manuscript or any
submission package.
