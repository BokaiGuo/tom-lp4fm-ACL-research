# Stage 77 greedy-generation robustness protocol

## Reviewer-linked question

The reviews distinguish complete candidate-sequence scoring from ordinary model
generation. Stage 77 tests whether the focal Qwen2.5-7B-Instruct result remains
visible when the model greedily produces a location instead of having four
candidate sequences scored by the evaluator.

## Frozen source and scope

- Input: the 720-row, 20-world Qwen2.5-7B-Instruct complete two-token score file
  with SHA-256
  `79dd37c023c5ac051d86b1430ec14b8ee03d48c461ee26db0c1c95f485dafeb7`.
- Coverage: three prespecified linguistic axes, three pressure topologies, two
  linguistic arms, and two context lengths for every crossed world.
- Checkpoint: the exact local Qwen2.5-7B-Instruct snapshot already used for the
  source scores.
- This is a focal-checkpoint interface control. No additional model family is
  added because complete-sequence cross-checkpoint evidence already exists.

## Frozen generation interface

For every frozen prompt, replace the final bare `Answer:` cue with:

```text
Give only the location. Do not explain.
Answer:
```

Decode with greedy search (`do_sample=False`, one beam), at most four new
tokens, and the checkpoint's EOS token. No candidate list is shown to the
model. Decode the generated suffix only.

## Frozen mapping

Use the first non-empty generated line as the answer segment; retain the full
raw suffix for audit. Case-fold and Unicode-normalize that segment, replace
punctuation with spaces, and collapse whitespace. A row maps to a typed source
only if exactly one of its four complete candidate location phrases occurs on word boundaries.
Zero matches are `unmapped`; multiple matches are `ambiguous`. Partial candidate
phrases and fuzzy matches are not accepted. All raw generations are retained.

## Prespecified estimands and gates

1. **Mapping coverage:** mapped rows / 720. The interface gate requires at least
   95% mapped output.
2. **Sequence/generation agreement:** among mapped rows, agreement between the
   generated source and the frozen complete-sequence argmax. The primary
   agreement gate requires the 95% crossed-world bootstrap lower bound to exceed
   50% (20,000 resamples).
3. **Generation topology:** replace the log-probability binding margin with the
   indicator that greedy generation selects the queried-belief candidate. For
   each world, context length, and linguistic axis, compute the arm contrast in
   each pressure topology and then joint minus the average of role-only and
   object-only contrasts. Average the two lengths within world and bootstrap
   worlds. Description order and negation/evidential wording have frozen
   positive-direction predictions; reference form is diagnostic.

The strong interface-robustness claim requires gates 1 and 2 plus positive
bootstrap lower bounds for both prespecified positive topology axes. If only
gates 1 and 2 pass, claim only that ordinary generation usually recovers the
same typed winner, not that topology transfers. All outcomes will be reported.

## Claim boundary and stopping rule

This test uses constrained synthetic English prompts and a short location-only
answer instruction. It is not free-form dialogue, naturalistic discourse,
human linguistic validation, calibrated probability, or an internal causal
source-routing test. After this discriminator, no further generation expansion
is authorized unless the result exposes a specific repairable protocol failure.

## Pre-confirmatory smoke amendment

A 12-row smoke run was completed before the 720-row confirmatory run. The model
usually emitted the two-token location first but did not always emit EOS; with
an eight-token allowance it sometimes continued with filler or the next story
line. Whole-suffix matching therefore mislabeled one first-line answer as
ambiguous. Before inspecting any confirmatory result, the mapping was frozen to
the first non-empty generated line and the allowance reduced to four tokens.
Raw suffixes remain stored. No candidate phrase, axis, world, or outcome gate
was changed.

