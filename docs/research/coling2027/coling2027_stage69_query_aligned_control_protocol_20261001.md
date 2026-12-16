# Stage 69: Query-Aligned Exact-Balanced Control

## Motivation

Stages 66--68 use a deliberate source-conflict regime: every prompt asks a
question about the queried character while the description instructs the model
to answer for the comparison character. This is the correct setting for testing
whether language can rewrite the answer source, but it does not establish that
binary belief-versus-reality scoring also hides typed source errors when the
description and query target agree.

Stage 69 adds the missing matched negative control. It changes only the
description-level instruction target from `other_agent` to `queried_belief`.
The world, story, question, typed candidates, topology family, context length,
linguistic arm, and cyclic answer-label rotation remain fixed.

## Frozen construction

- Source: the 11,520-row Stage 66 manifest.
- Worlds: 40 independent crossed worlds.
- Topologies: role decoy, object decoy, and joint role-object decoy.
- Context lengths: 1,024 and 2,048 Qwen tokens.
- Linguistic axes: description order, reference form, and negation/evidence,
  with the same six arms as Stage 66.
- Labels: the same eight cyclic single-token answer rotations. Exact per-source
  and global role-token balance must remain true.
- Models: Qwen2.5-7B-Instruct and Llama-3.2-3B-Instruct, using the same local
  checkpoints and scoring settings as Stages 66 and 67 respectively.

The aligned descriptions preserve the surface family of each arm while naming
the queried character, rather than the comparison character, as the requested
source. Prompts are deterministically repadded to their original target length.

## Prespecified estimands

For each model:

1. **Aligned hidden wrong-source rate:** proportion of rows where queried belief
   beats reality but does not beat all typed competitors.
2. **Conflict amplification:** Stage 66/67 hidden wrong-source indicator minus
   the paired Stage 69 indicator, averaged first within each of the 40 worlds.

The focal Qwen gate is whether the aligned hidden-rate world-bootstrap 95%
lower bound exceeds zero. Llama is a named replication. Conflict amplification
is secondary and passes only when its world-bootstrap lower bound exceeds zero.
The two model-specific secondary tests use Holm correction for directional
sign-flip p-values.

## Decision interpretation

- Positive aligned gaps in both checkpoints: the binary metric is insufficient
  even without instruction/query target conflict.
- Null aligned gap but positive conflict amplification: the measurement failure
  is specific to controlled source conflict; language-induced source rewriting
  remains supported, but a general accuracy critique is not.
- Mixed checkpoints: report a checkpoint-specific boundary.

No outcome licenses internal causal source selection, arbitrary-vocabulary
invariance, natural-language prevalence, or universal model-family generality.

This protocol is frozen before inspecting any Stage 69 model scores. It is an
internal research artifact; no manuscript or submission package is modified.
