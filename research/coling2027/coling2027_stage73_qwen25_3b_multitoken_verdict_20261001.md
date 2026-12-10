# Qwen2.5-3B complete-sequence replication verdict

Date: 2026-10-01

## Verdict

The prespecified primary gate passed. Across all 720 complete-sequence rows and
20 independent worlds, binary belief-versus-reality accuracy was 55.42%, typed
source accuracy was 38.33%, and the hidden wrong-source rate was 17.08%. The
95% world-bootstrap interval for the hidden rate was [7.22%, 29.31%], whose
lower bound is above zero.

This supports a named-checkpoint scale replication: binary evaluation conceals
typed wrong-source capture in Qwen2.5-3B-Instruct even when all four answers are
scored as complete, equal-length two-token sequences.

## Structural audit

- 720/720 manifest rows and 720/720 score rows were present with identical
  unique stimulus IDs.
- All 20 worlds and 120 parent groups were present.
- All scored values were finite, all prompts matched the frozen manifest, and
  all prompts hit their exact 1,024- or 2,048-token targets.
- Every row contained four distinct typed candidates, all candidates were
  exactly two tokens, and all scores used summed autoregressive log
  probability.
- The Qwen2.5-3B tokenizer hash exactly matched the tokenizer used to freeze
  the reused two-token manifest.

## Frozen topology diagnostics

| Linguistic axis | Complete-sequence interaction | 95% world-bootstrap interval | Interpretation |
|---|---:|---:|---|
| Description order | +2.123 | [+1.217, +3.128] | positive interval |
| Reference form | +0.092 | [-0.123, +0.300] | interval includes zero |
| Negation/evidence | -0.168 | [-0.561, +0.271] | interval includes zero |

The measurement gap therefore replicates more broadly than the topology. The
description-order direction remains detectable in this checkpoint, whereas the
other two axis interactions are not directionally resolved under the complete-
sequence interface.

## Claim boundary

Allowed: typed wrong-source capture remains positive under a fixed equal-length
two-token complete-sequence interface in the named Qwen2.5-3B-Instruct
checkpoint.

Not allowed: independent-family transport, arbitrary-vocabulary invariance,
natural-language prevalence, internal causal source selection, or a causal
effect of model scale, architecture, or instruction tuning.

This is a research-only verdict. It does not modify the manuscript or any
submission package.
