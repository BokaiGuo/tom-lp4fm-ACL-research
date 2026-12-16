# Accuracy--source identifiability extension protocol

Date frozen: 2026-09-30. This extension was specified after the original
four-dataset audit and after the Stage 60--62 topology analyses, but before the
three new score files were analyzed for hidden wrong-source capture.

## Question

Does the validated gap between binary belief-versus-reality accuracy and typed
source-control accuracy remain visible in three newly available settings?

The row-level definitions are unchanged:

- binary correctness: queried-belief log probability exceeds reality;
- typed correctness: queried-belief log probability exceeds reality, the other
  agent, and the object distractor;
- hidden wrong-source capture: binary correctness is true while typed
  correctness is false.

The scorer's stored `tom_correct` field is not used because it represents typed
correctness in these artifacts.

## Frozen extension inputs

1. Stage 60 Qwen2.5-7B Base, 40 independent worlds and 2,640 single-token rows:
   independent-world checkpoint robustness.
2. Stage 61 Qwen2.5-7B Base, 20 independent worlds and 720 full-sequence
   two-token rows: checkpoint-by-answer-length robustness.
3. Stage 62 Qwen2.5-3B-Instruct, 40 independent worlds and 2,640 single-token
   rows: within-family scale diagnostic.

The original Stage 48, Stage 58, Stage 59, and multi-token Instruct inputs are
recomputed in the expanded table for consistency, but their frozen primary
decision rule is unchanged.

## Uncertainty and gates

The independent sampling unit is `crossed_item_id`. Dataset-level rates receive
10,000-resample world-cluster bootstrap intervals. A conventional p-value for
testing hidden-capture incidence against exactly zero is not reported because
the outcome is nonnegative by definition and such a test would be trivial once
any capture is observed; the inferential quantity is the lower confidence
bound on prevalence.

The original primary validation remains determined only by the Stage 48 and
item-disjoint Stage 58 Instruct sets. The extension breadth gate passes only if:

1. every added file has its exact expected row and unique-ID count;
2. candidate strings are distinct, scores are finite, and typed correctness is
   always nested inside binary correctness;
3. the full-sample and tie-excluded lower 95% world-bootstrap bounds for hidden
   wrong-source capture are strictly above zero in all three added settings.

Failure of the extension gate does not erase the already-frozen primary result;
it yields `primary_validated_extension_partial`.

## Claim boundary

Passing permits a bounded statement that binary accuracy conceals typed
wrong-source capture across the tested checkpoint, answer-length, and
within-Qwen2.5 scale settings. It does not establish another model-family
result, natural-language prevalence, human-like theory of mind, or an internal
causal source-selection mechanism.

