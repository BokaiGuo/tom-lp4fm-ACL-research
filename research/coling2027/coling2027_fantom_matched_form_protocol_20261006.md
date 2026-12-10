# FANToM matched-form belief--access protocol

Date frozen: 2026-10-06, before inspecting matched-form model scores.

## Why this control is necessary

The completed FANToM analysis conditions on a correct first-order `BeliefQ`
choice and asks whether the same joining character's binary `InfoAccessQ` is
wrong.  This is a useful conditional decomposition of FANToM, but it does not
identify why the two answers diverge.  The strongest surviving alternative is
task form: the original belief decision chooses between two content answers,
whereas the information-access decision chooses between `Yes` and `No`.

This control aligns the two measurements before making any stronger inference.
It does not introduce a new ToM construct and does not claim an internal causal
mechanism.

## Matched measurement

For every one of the 870 first-order FANToM sets, use the full conversation and
the official joining character.  Construct two claim-verification tasks:

1. **Belief claim.** The claim is either the official correct first-order
   belief answer or the official wrong answer.
2. **Information-access claim.** The claim says that the same character did or
   did not have access to the information needed to answer the official fact
   question.

Each task has a true-claim probe and a false-claim probe.  Both use the same
surface question, `Is the claim consistent with the conversation?`, and the
same semantic answers, `Yes` and `No`.  Each probe is additionally scored with
the correct semantic answer placed under A and under B.  Thus every set has:

```text
2 task families x 2 claim polarities x 2 A/B rotations = 8 score rows
```

The complete run therefore contains 6,960 score rows per model.  Requiring both
claim polarities prevents an always-yes or always-no response tendency from
constituting success; the A/B rotations separately prevent a fixed label-position
preference from constituting success.

## Frozen models and evidence tiers

- Qwen2.5-7B-Instruct, local snapshot
  `a09a35458c702b33eeacc393d103063234e8bc28`, 8-bit inference: `partial`.
- Llama-3.2-3B-Instruct, local public checkpoint mirror, float16 inference:
  `final` for the named checkpoint and protocol.

No effect sizes from the original content-choice analysis are pooled with this
matched-form control.

## Estimands and independent unit

For each accessibility pool, report cluster-bootstrap 95% intervals over
`conv_id` using 10,000 resamples for:

- belief-claim and access-claim probe accuracy;
- access-claim error conditional on the matched-polarity belief claim being
  correct;
- the same conditional error among belief probes above `log(1.5)` odds;
- the same conditional error requiring both A/B rotations to be correct;
- true-claim and false-claim strata separately;
- set-level access failure conditional on both belief polarities being correct.

The probe pair, not the individual prompt rotation, is the measurement row.
The conversation, not the set or probe, is the independent resampling unit.

## Frozen promotion rule

The task-form alternative is materially weakened only if all of the following
hold in the inaccessible pool for both named checkpoints:

1. all 870 sets and 6,960 score rows are complete;
2. the lower 95% cluster-bootstrap bound of matched-polarity access error given
   belief correctness exceeds 10 percentage points;
3. the lower bound is above zero separately for true and false claims; and
4. the lower bound is above zero when correctness requires both A/B rotations.

The 10-point threshold is a frozen smallest-effect-of-interest guard against
promoting a statistically nonzero but scientifically negligible residue.  If
the gate fails, the original 38--42% conditional disagreement remains
compatible with task-form differences.  If it passes, the result shows that
answer format and semantic-label polarity are insufficient explanations, but
wording and reasoning-demand differences still remain live.

## Claim boundary

Allowed after a passing gate: in the named checkpoints, a correct verification
of a character's belief claim can coexist with an incorrect verification of a
matched-polarity information-access claim for the same character, even under a
shared binary interface.

Not allowed: a new phenomenon distinct from FANToM's illusory-ToM target, an
internal source representation, a causal mechanism, human-like theory of mind,
or universal model-family generality.

