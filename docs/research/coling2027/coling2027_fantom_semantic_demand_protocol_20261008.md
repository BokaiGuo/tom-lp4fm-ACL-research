# FANToM semantic-demand control protocol

Date frozen: 2026-10-08, before inspecting any semantic-demand scores.

## Question

The matched-form control shows that conditional belief--access disagreement is
not removed by a shared Yes/No verification interface.  Its accessible versus
inaccessible contrast and true versus false claim strata differ sharply across
Qwen and Llama, so a universal false-belief amplification is already rejected.

The strongest remaining behavioral alternative is proposition demand: perhaps
the observed residue is general claim-verification difficulty, or perhaps it is
specific to epistemic propositions about access and answerability.

## Frozen task families

For every official FANToM first-order set, use the full conversation and score
balanced true/false claims under both A/B rotations with the common question:
`Is the claim consistent with the conversation?`

1. **Fact claim:** the official fact question has the official correct answer
   (true) or official wrong answer (false).
2. **Access claim:** the joining character had/did not have access to the
   information needed to answer the fact question, using the official binary
   InfoAccessQ label.
3. **Answerability claim:** the joining character knew/did not know the precise
   correct answer to the fact question, using the official binary
   AnswerabilityQ label.

The same previously scored matched-form belief probes provide the conditioning
event.  No belief score is recomputed or selected after seeing the new results.

Each new family contributes two claim polarities and two A/B rotations:

```text
3 families x 2 claim polarities x 2 rotations x 870 sets = 10,440 rows/model
```

Set `255-2-0` retains its official access/answerability disagreement.  Report a
sensitivity excluding it; do not silently harmonize the annotations.

## Models and evidence tiers

- Qwen2.5-7B-Instruct local snapshot, 8-bit: `partial`.
- Llama-3.2-3B-Instruct local mirror, float16: `final` for the named model and
  protocol.

## Estimands

Within the inaccessible pool and among matched-form belief probes that are
correct, report conversation-clustered 95% bootstrap intervals (10,000
resamples) for each new family’s error rate, overall and by claim truth.

The two primary paired contrasts are:

```text
access error - fact error
answerability error - fact error
```

The access-versus-answerability contrast maps whether the two official
epistemic question types form a common behavioral cluster or split by wording.
All contrasts are computed within the same set and claim polarity and resampled
by `conv_id`.

## Frozen decisions

1. **Generic-verification rival weakened:** for both named checkpoints, the
   lower 95% bound of both epistemic-minus-fact contrasts is above 5 percentage
   points in the inaccessible pool, and each epistemic conditional error has a
   positive lower bound in both truth strata.
2. **Epistemic-family equivalence supported:** for both checkpoints, the full
   95% interval of access-minus-answerability error lies within ±5 percentage
   points. This is an equivalence criterion, not a failure-to-reject test.
3. **Semantic-demand boundary:** if (1) fails, the matched-form mismatch is not
   distinguishable from generic claim verification at the frozen threshold. If
   (1) passes but (2) fails, proposition wording/type remains a material
   boundary and no unified epistemic-error claim is promoted.

## Claim boundary

Even a full pass licenses only a behavioral measurement claim for the two named
checkpoints. It does not identify an internal representation, causal state-
tracking mechanism, human-like ToM, or universal model-family law. FANToM's
`illusory ToM` remains the established broad phenomenon.

