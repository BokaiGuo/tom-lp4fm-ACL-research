# Stage 67: Llama-3.2-3B Exact Balanced-Label Replication

## Question

Does the binary-correct/typed-wrong source gap survive exact cyclic answer-label
balance in a non-Qwen checkpoint?

## Frozen design

- Model: `LLM-Research/Llama-3.2-3B-Instruct`, using the complete local
  checkpoint already validated in Stage 65.
- Inputs: the unchanged 11,520-row Stage 66 manifest over 40 independent worlds,
  three topology families, two context lengths, six linguistic arms, and eight
  cyclic answer-label rotations.
- Intervention: within every source prompt, every typed role receives every
  answer token exactly once.
- Tokenizer gate: all eight answer labels must be one token under the Llama
  tokenizer. The queue aborts before scoring if this condition fails.
- Scoring: first-answer-token log probabilities, with the same typed source
  arbitration definitions used in Stage 66.

## Prespecified gates

The primary gate is the 40-world bootstrap lower bound for the proportion of
rows that are binary-correct but typed-wrong. It must be above zero.

Description-order and negation/evidence topology effects are secondary. The
three topology tests use the existing directional definitions and Holm
correction. Reference form remains diagnostic.

## Claim boundary

A pass supports balanced-label robustness for this named Llama checkpoint and,
together with Stage 66, a two-family behavioral replication. It does not show
arbitrary-vocabulary invariance, causal internal source selection, universal
model-family transport, or human-like theory of mind.
