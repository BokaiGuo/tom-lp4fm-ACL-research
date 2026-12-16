# P9: is candidate mass one quantity? (pre-registered)

**Date:** 2026-12-15
**Evidence class:** `real_data_exploratory_pilot`. Not claim-eligible.
**Code:** `scripts/acl2027_p9_additivity.py`

## Why

Three independent manipulations now move the answer in the same direction:

| manipulation | probe | effect |
|---|---|---|
| an extra move-named location | P3b | ≈0.09 per location |
| an extra competitor sentence | P7 | ≈0.30 per sentence |
| extra neutral text | P8 | ≈0.21 per 28 tokens |

P8 also showed that neutral text with no location in it lowers accuracy in the `not_observed`
direction only — that is, length behaves like added candidate mass rather than like a nuisance
covariate. If that reading is right, the three manipulations are routes to one underlying variable
and their effects should **add**: accuracy in a cell should depend on how much material was added,
not on which factor added it.

If instead they interact, they are separate mechanisms and the one-dimensional account is wrong.

## Design

Three factors crossed at two levels, with access crossed in as well.

| factor | level 1 | level 2 | token cost |
|---|---|---|---|
| `moves` | placement + one move | placement + two moves (L1 becomes superseded) | +20.8 |
| `competitor` | none | one directory association naming a fourth location | +25.9 |
| `length` | base record | base record plus one trailing neutral clause | **+17.0 in every cell** |
| `access` | not_observed | observed | — |

Conditions: 2 × 2 × 2 × 2 = 16, 120 worlds, 1920 rows per model.

**The length manipulation is exactly 17.0 tokens in every one of the eight cells per access
direction** (79.8 → 96.8, 105.7 → 122.7, 100.6 → 117.6, 126.6 → 143.6). This is what P8 lacked: there
the short wordings changed content as well as length. Here the long form is the short form plus one
appended clause and nothing else.

Correct answer: `queried_belief` (L0) when the agent did not observe; the current location — L1 after
one move, L2 after two — when it did.

## Analysis

1. **Main effects** on the 2×2×2 cube, per access direction.
2. **Additivity.** Each cell's residual from the additive model `base + Σ main effects`. Additivity
   means residuals near zero.
3. **Token collapse.** All eight cells against their measured prompt-token count, fit as a line.
   This is stronger than additivity: it asks whether accuracy is a function of total tokens alone,
   regardless of which factor produced them.

## Predictions

**P9-1.** The main effect of `moves` is negative: a second move lowers accuracy.

**P9-2.** The main effect of `competitor` is negative.

**P9-3.** The main effect of `length` is negative, and at least twice as large relative to its token
cost as the `competitor` effect is to its own — because length adds no candidate that is *named as a
location* and P8 found it acts through the same route anyway.

**P9-4 (additivity).** Every cell residual is below 0.10 in absolute value in both access directions.

**P9-5 (token collapse).** Across the eight cells of each access direction, accuracy is linearly
related to prompt tokens with r² ≥ 0.80, and the two access directions give the same sign.

## Decision rule

- If P9-4 and P9-5 both hold, **candidate mass is one quantity**. P3b, P7 and P8 become three
  measurements of it, and the programme's account is one-dimensional: accuracy is a decreasing
  function of the material present, with access setting which candidate is correct.
- If P9-5 holds and P9-4 fails, tokens are the currency but the factors are not additive — the
  account stays one-dimensional in currency but needs per-factor coefficients.
- If P9-4 holds and P9-5 fails, the factors add but total tokens are not the common currency; the
  account is dimensional in "amount of added material" rather than in tokens.
- If both fail, the three manipulations are separate mechanisms. The candidate-mass unification is
  withdrawn and each is reported on its own, which is where the programme was before P9.
- A positive main effect of `moves` in the `observed` direction would indicate that the correct
  answer moving to the new current location helps the model — worth reporting separately, since it
  would mean the model tracks the latest move rather than being diluted by it.

---

## Outcome (scored 2026-12-15, Qwen3-8B)

`results/acl2027/p9_additivity_20261215/analysis.json`

| | `not_observed` | `observed` |
|---|---|---|
| base (m1, none, short) | 0.550 | 0.792 |
| main effect `moves` | **−0.154** | +0.004 |
| main effect `competitor` | **−0.133** | **−0.283** |
| main effect `length` | +0.042 | +0.017 |
| max abs residual | 0.087 | 0.059 |
| token fit r² | 0.467 | 0.418 |
| token fit slope | −0.00427 | −0.00499 |

**P9-1 holds only in `not_observed`.** A second move costs 0.154 when the correct answer is the
placement location, and 0.004 when it is the current location. The factor is direction-specific.

**P9-2 holds in both.** A competing sentence costs 0.133 (`not_observed`) and 0.283 (`observed`) —
the largest single effect in the set, and twice as large in the direction where the licensed source
is the moved-to location.

**P9-3 fails.** Length is slightly *positive* in both directions (+0.042, +0.017), the opposite of
P8's finding that neutral text costs 0.209 in the `not_observed` direction.

**P9-4 holds.** Every cell residual from the additive model is below 0.10 in both directions
(max 0.087 and 0.059). The three factors **add**.

**P9-5 fails.** r² is 0.467 and 0.418 against a ≥0.80 threshold. Tokens are not the common currency.

## Verdict

**The effects are additive, but candidate mass is not one quantity.** The one-dimensional account is
withdrawn: two of the three factors are not interchangeable with each other or with tokens.

| factor | `not_observed` | `observed` | interchangeable? |
|---|---|---|---|
| extra move | −0.154 | +0.004 | no |
| competitor sentence | −0.133 | −0.283 | no |
| trailing length | +0.042 | +0.017 | no — near zero |

The additivity result is still worth keeping: a linear model in three separate coefficients predicts
all eight cells to within 0.09, which is a real regularity. What fails is the stronger claim that
those coefficients are readings of one underlying variable.

**A second consequence: P8's length result does not replicate, and the reason is a design flaw in
P9.** In P9 the trailing clause is appended to whichever sentence happens to be last — the access
sentence when there is no competitor, the directory sentence when there is one. So the "length"
factor is a different manipulation in different cells, and its content ("the entry", referring back
to whatever preceded it) is semantically dependent. P9's length factor cannot test P8's claim.

## What stands

1. Additivity: effects of moves, competitors and length combine linearly to within 0.09.
2. Direction-specificity of the move effect: 0.154 vs 0.004.
3. The competitor effect is the largest and is concentrated where the licensed source is the
   moved-to location (−0.283).
4. Length as a candidate-mass manipulation is **not** supported. Its effect is ≈0 in P9 and was
   −0.209 in P8 under a different construction. The two are not reconcilable without a dedicated
   length design in which the appended clause is identical across cells and attaches to a fixed
   position — which P9 did not provide.

The honest summary is that the programme has an additive, factor-specific account with two
direction-dependent coefficients, not a one-dimensional mass. Any headline that says "accuracy falls
with amount of material" has to be replaced by the factor table above.
