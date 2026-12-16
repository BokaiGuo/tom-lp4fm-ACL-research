# Mistral output-level typed-generation bridge protocol

Date frozen: 2026-10-08, before inspecting any Mistral greedy generations.

## Reviewer gap

The two-model output bridge is checkpoint-conditional: Qwen2.5-7B-Instruct
passes the frozen hidden-capture gate, whereas Llama-3.2-3B-Instruct does not.
The remaining high-value question is whether the output-level phenomenon
extends to an independently implemented architecture rather than another
checkpoint from either family.

## Frozen profile

- Model: local Mistral-7B-Instruct-v0.3 checkpoint at
  `runs/stage64_mistral7b_independent_topology_20260930/model`.
- Source scores:
  `runs/stage72_mistral_multitoken_20261001/mistral7b_instruct_v03_multitoken_scores.csv`.
- Source SHA-256:
  `b3918bd84add37a664722408956b7bcc5653d8968e015a705cb432e85e0a0100`.
- Coverage: 720 unique stimuli over 20 crossed worlds.
- Score type: summed autoregressive complete-sequence log probability.
- Candidate realization: all four candidate locations contain exactly two
  model tokens; this is not a single-token approximation.

## Frozen generation interface

Use the existing typed-generation bridge implementation without model-specific
prompt tuning:

- replace the final bare `Answer:` with `Give only the location. Do not
  explain.\nAnswer:`;
- greedy decoding, one beam, no sampling, at most four new tokens;
- accept only one exact complete candidate phrase on the first non-empty line;
- retain all raw outputs and token IDs.

## Estimands and uncertainty

Report mapping coverage, binary complete-sequence accuracy, joint generated
wrong-source incidence, generated wrong-source output conditional on binary
sequence correctness, the corresponding 1.5-odds high-margin estimand, source
decomposition, and agreement between generation and four-way sequence argmax.

Use 20,000 percentile-bootstrap resamples of the 20 crossed worlds. Rows and
surface variants are not independent sampling units.

## Frozen gate

Mistral passes only if:

1. exact mapping coverage is at least 95%;
2. the lower 95% bound of generated wrong-source output conditional on binary
   sequence correctness exceeds 5%; and
3. the corresponding high-margin lower bound exceeds 5%.

A three-architecture replication claim additionally requires the already
frozen Qwen and Llama gates and the new Mistral gate all to pass. Failure is a
model-conditional boundary, not grounds for threshold revision.

## Claim boundary

This is constrained location generation on synthetic stories. Even a pass does
not establish naturalistic dialogue transfer, an internal source-routing
mechanism, human-like ToM, or unrestricted model-family generality. The
manuscript and submission package remain unchanged during this research run.
