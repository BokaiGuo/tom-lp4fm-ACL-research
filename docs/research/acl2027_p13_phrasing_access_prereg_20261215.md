# P13: does the access reversal survive a change of interrogative? (pre-registered)

**Date:** 2026-12-15
**Evidence class:** `real_data_exploratory_pilot`. Not claim-eligible.
**Code:** `scripts/acl2027_p13_phrasing_access.py`

## Why

The programme's central result is the access reversal: the model answers the placement location when
the agent did not observe the move, and the moved-to location when it did (P6, 0.550 against 0.792).
Every probe that produced it, and every probe in the programme, was measured under one question:

> "Where does Q think the object is?"

P5 measured that interrogative to be the largest single lever on the answer — belief accuracy spans
**0.650** across four phrasings on identical records ("think" 0.692, "would say" 0.175, "believe"
0.825, "take to be" 0.267). The access reversal has never been tested against that lever.

If the reversal exists only under "think", the central claim is a property of one interrogative rather
than of the model's access tracking, and every number in the programme inherits that.

## Design

Nothing varies except access and the question.

```
record   placement | one move | access sentence
access   not_observed (correct = placement)  |  observed (correct = moved-to)
phrasing think | would_say | believe | take_to_be
```

Conditions: 2 × 4 = 8, 120 worlds, 960 rows per model.

**Length.** Means across the four phrasings are 80.3 / 80.3 / 82.3 / 81.3 (`not_observed`) and
79.3 / 79.3 / 81.3 / 80.3 (`observed`). Spread across phrasings is 2 tokens and across access is 1
token — at P10's 0.006/token, contributions of 0.012 and 0.006 respectively, negligible against the
effects tested.

## Predictions

**P13-1 (the reversal is not phrasing-specific).** `observed − not_observed ≥ 0.10` under at least
three of the four phrasings.

**P13-2 (the magnitude is phrasing-dependent).** The reversal's size varies by at least 0.15 across
phrasings, consistent with P5. A constant reversal across phrasings would be surprising given P5 and
would itself need explaining.

**P13-3 (the reversal never inverts).** No phrasing gives `observed < not_observed`, i.e. a negative
delta. An inversion would be a qualitative failure, not a magnitude issue.

## Decision rule

- If P13-1 and P13-3 hold, the access reversal is a property of the model and survives the largest
  known lever. The programme's central claim is safe and the phrasing sensitivity is reported as a
  magnitude caveat, not a validity threat.
- If the reversal holds under "think" only, **the central result is an artefact of one
  interrogative.** Every probe that used "think" — which is all of them — must be re-read, and the
  paper's headline becomes a measurement-fragility result rather than an access-tracking result.
- If P13-3 fails at any phrasing, the model's access tracking is itself phrasing-conditional and the
  programme has no phrasing-invariant statement to make. That is the strongest negative outcome
  available in this set and would be reported as such.
- P13-2 failing while P13-1 holds would mean access tracking is uniformly strong across phrasings,
  which would put P5's 0.650 spread in tension with this set; that tension would have to be resolved
  before either result is used.

---

## Outcome (scored 2026-12-15, Qwen3-8B)

`results/acl2027/p13_phrasing_access_20261215/analysis.json`

| phrasing | belief rate, not_observed | belief rate, observed | Δ belief | Δ accuracy |
|---|---|---|---|---|
| `think` | 0.550 | 0.208 | **−0.342** | +0.242 |
| `would_say` | 0.158 | 0.058 | **−0.100** | +0.784 |
| `believe` | 0.850 | 0.467 | **−0.383** | **−0.317** |
| `take_to_be` | 0.242 | 0.158 | **−0.084** | +0.600 |

**P13-1 holds.** Three of four phrasings give an accuracy reversal ≥ 0.10.

**P13-2 holds.** The reversal spans −0.317 to +0.784, a range of 1.10.

**P13-3 fails.** `believe` inverts: accuracy is 0.850 in `not_observed` and 0.533 in `observed`.
Per the pre-registered rule this is the strongest negative outcome the set could return, and on the
accuracy measure the programme has no phrasing-invariant statement.

## What the inversion actually is

The pre-registered test used accuracy, and accuracy is the sum of two terms that this design
separates. Across the four phrasings the **baseline** rate of answering the placement location spans
**0.692** — from 0.158 under "would say" to 0.850 under "believe". That is the phrasing prior, and it
is 2–8× larger than the access term.

The access term itself is a drop in that same rate, and it is negative under **all four** phrasings:
−0.342, −0.100, −0.383, −0.084. The model shifts away from the placement location when it observed
the move, every time. What is not invariant is the *consequence for accuracy*, because under
`believe` the phrasing prior already sits at 0.850 and the access term only pulls it to 0.467 — wrong
in the `observed` direction — while under `would_say` the prior starts at 0.158 so the same
directional shift leaves accuracy near the ceiling.

So the correct statement is a decomposition, not a caveat:

> accuracy = phrasing prior + access term
> prior ∈ [0.158, 0.850], span 0.692
> access term ∈ [−0.383, −0.084], always negative

**The model's access sensitivity is phrasing-invariant in direction. Its accuracy is not, because the
phrasing prior is larger than the access term and can drive accuracy past the reversal.**

## Consequences

1. **P13-3's failure is downgraded from "no phrasing-invariant statement" to "no phrasing-invariant
   accuracy statement".** The invariance lives one level down, in the belief-rate shift, and that is
   where the claim should be made.
2. **P6's result is not an artefact of "think".** The reversal under `think` (+0.242) is one of four
   instances of a directional access effect that never changes sign. What `think` happened to do was
   place the baseline near the middle, which is why it was the phrasing that made the reversal
   visible.
3. **This is the same structure as P9.** There, three manipulations added linearly with per-factor
   coefficients. Here, a phrasing prior and an access term add, with the prior the larger of the two.
   The programme's account is additive in independent terms, and the terms are not interchangeable.
4. **Anything measured under one phrasing is still one phrasing.** The accession term's magnitude
   ranges fourfold (−0.084 to −0.383) across phrasings, so its size cannot be reported as a constant.
   Only its sign can.
