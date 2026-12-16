# Mistral complete-sequence replication verdict

Date: 2026-10-01

## Verdict

The prespecified primary gate passed. Across all 720 complete-sequence rows and
20 independent worlds, binary belief-versus-reality accuracy was 88.19%, typed
source accuracy was 85.42%, and the hidden wrong-source rate was 2.78%. The 95%
world-bootstrap interval for the hidden rate was [0.83%, 5.42%], whose lower
bound is above zero.

This is an independent-architecture named-checkpoint replication relative to
the Qwen-family checkpoints: binary evaluation still conceals typed wrong-
source capture in Mistral-7B-Instruct-v0.3 when all four answers are scored as
complete, equal-length two-token sequences. The effect is smaller than in the
tested Qwen and Llama checkpoints, and the result does not establish a
population-level model-family invariant.

Among the 20 binary-correct but typed-wrong rows, the highest-scoring typed
competitor was the other agent in 12 rows and the object distractor in 8 rows.
This is descriptive error composition, not an additional confirmatory gate.

## Structural audit

- 720/720 manifest rows and 720/720 score rows were present with identical
  unique stimulus IDs.
- All 20 worlds and 120 parent groups were present.
- All scored values were finite, all prompts matched the frozen manifest, and
  all prompts hit their exact 1,024- or 2,048-token targets.
- Every row contained four distinct typed candidates, all candidates were
  exactly two tokens, and all scores used summed autoregressive log
  probability.
- The model index resolved to three complete local weight shards.

## Frozen topology diagnostics

| Linguistic axis | Complete-sequence interaction | 95% world-bootstrap interval | Interpretation |
|---|---:|---:|---|
| Description order | -0.254 | [-0.935, +0.401] | interval includes zero |
| Reference form | -0.029 | [-0.873, +0.789] | interval includes zero |
| Negation/evidence | -1.218 | [-2.066, -0.426] | negative interval |

The measurement gap therefore transports more broadly than the topology.
Neither the focal positive Qwen description-order direction nor a positive
negation/evidence direction appears here; negation/evidence instead has a
directionally negative interval.

## Execution boundary

A batch-four, 9-GiB placement attempt ran out of memory before writing any
formal score row. Batch three passed an independent smoke and then completed
all 720 rows with checkpointed output. The empty failed attempt did not enter
the score CSV or the audit.

## Claim boundary

Allowed: typed wrong-source capture remains positive under a fixed equal-length
two-token complete-sequence interface in the named Mistral-7B-Instruct-v0.3
checkpoint, adding an independent-architecture replication relative to Qwen.

Not allowed: arbitrary-vocabulary invariance, natural-language prevalence,
population-level model-family generality, internal causal source selection, or
a causal effect of model architecture or instruction tuning.

This is a research-only verdict. It does not modify the manuscript or any
submission package.
