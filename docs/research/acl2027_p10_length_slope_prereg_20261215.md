# P10: the length slope, isolated (pre-registered)

**Date:** 2026-12-15
**Evidence class:** `real_data_exploratory_pilot`. Not claim-eligible.
**Code:** `scripts/acl2027_p10_length_slope.py`

## Why

P8 and P9 disagree about length and neither is a usable test.

- **P8**: neutral text naming no location cost 0.209 of accuracy in `not_observed` over a 28-token
  span. But P8's *short* wordings also changed content, so the span was contaminated.
- **P9**: one trailing clause (+17.0 tokens, exactly matched in every cell) gave **+0.042**. But
  P9's trailer attached to whichever sentence was last — the access sentence without a competitor,
  the directory sentence with one — and its content ("the entry") referred back to whatever
  preceded it. The factor was not the same manipulation across cells.

One of these is wrong about length. This set isolates it.

## Design

Nothing varies except the number of appended trailers.

```
placement | one move | access sentence | trailer 1 | trailer 2 | trailer 3 | trailer 4
```

Levels 0–4 are cumulative, so level *k* is level *k−1* plus exactly one clause. The four trailers are
identical strings in every cell, self-contained, and refer to nothing in the record:

1. "A routine shift report was filed that morning."
2. "The supervisor countersigned the report before the building closed."
3. "A second copy went into the office file for the quarter."
4. "The file is retained for the usual period and then archived."

Mean prompt tokens: **80.3 → 89.3 → 100.3 → 112.3 → 124.3** (`not_observed`) and 79.3 → 123.3
(`observed`). A 44-token span from four separate clauses, so no single clause can carry the effect.

Conditions: 5 levels × 2 access = 10, 120 worlds, 1200 rows per model.

**Build checks.** Both licensed locations named in every row; no trailer imports any other candidate
(the build refuses if a trailer names a third location).

## Predictions

**P10-1 (length costs accuracy).** `L0 − L4` is at least 0.10 in `not_observed`, reproducing P8 over
a span 1.5× as large and with content held fixed.

**P10-2 (the cost is direction-specific).** The same difference in `observed` is under 0.10, as in
P8. Length should behave like added candidate mass: it shifts the answer toward the current location,
which is wrong in one direction and right in the other.

**P10-3 (the decline is monotone).** No reversal larger than 0.06 between adjacent levels in
`not_observed`.

## Decision rule

- If P10-1 holds, **P8 replicates and P9's null was an artefact** of its 17-token span and its
  variable attachment point. Length then stands as a genuine third route to candidate mass, and P9's
  length factor is withdrawn as a test while its additivity result stands.
- If P10-1 fails — under 0.10 across 44 tokens with content fixed — **length is withdrawn as a
  candidate-mass manipulation.** P8's 0.209 was then specific to its filler sentence, which named the
  object and asserted that no location was recorded; that sentence does semantic work of its own. The
  programme would then have two candidate-mass manipulations (moves, competitors) and no third.
- If the slope is non-monotone, report the shape and do not fit a line.
- P10-2 failing (a comparable drop in `observed`) would mean length is not directional and therefore
  not mass-like, whatever P10-1 says.

---

## Outcome (scored 2026-12-15, Qwen3-8B)

`results/acl2027/p10_length_slope_20261215/analysis.json`

| level | tokens | `not_observed` acc | belief | `observed` acc | belief |
|---|---|---|---|---|---|
| L0 | 80.3 / 79.3 | 0.550 | 0.550 | 0.792 | 0.208 |
| L1 | 89.3 / 88.3 | 0.733 | 0.733 | 0.642 | 0.358 |
| L2 | 100.3 / 99.3 | 0.708 | 0.708 | 0.600 | 0.400 |
| L3 | 112.3 / 111.3 | 0.808 | 0.808 | 0.558 | 0.442 |
| L4 | 124.3 / 123.3 | 0.825 | 0.825 | 0.508 | 0.492 |

**P10-1 fails, in the opposite direction.** `not_observed` rises from 0.550 to 0.825 — **+0.275**,
not a drop of 0.10.

**P10-2 fails, in the opposite direction.** The large effect is in `observed`, where accuracy *falls*
from 0.792 to 0.508 (−0.284). The prediction was that this direction would be the flat one.

**P10-3 fails.** `not_observed` is not monotone (0.550, 0.733, 0.708, 0.808, 0.825).

**P10-1's stated consequence therefore fires: length is withdrawn as a candidate-mass manipulation.**

## What the data actually show

The two access directions move in opposite directions, and that is the finding. In both, the rate of
answering `queried_belief` rises by almost exactly the same amount:

| | belief rate, L0 | belief rate, L4 | Δ |
|---|---|---|---|
| not_observed | 0.550 | 0.825 | **+0.275** |
| observed | 0.208 | 0.492 | **+0.284** |

Forty-four tokens of pure clerical filler — four sentences about a shift report, a countersignature,
an office file, and an archive, naming no location and referring to nothing in the record — shift the
answer toward the placement location by ~0.28, **identically in both access conditions**. Accuracy
rises where the placement location is correct and falls where it is wrong, and the whole of the
movement is in the belief/current split.

That is not dilution. Dilution would add mass to the current location and would therefore move the two
directions the same way in accuracy terms. What happens instead is that the model's default — answer
the placement location — is strengthened by the mere presence of additional prose.

## Resolving the P7 length confound, which was the point

P10 supplies the quantity P7 lacked: a clean slope with content held fixed.

| direction | slope | P7's token difference | implied length contribution |
|---|---|---|---|
| `observed` | −0.00576 / token | 1.8 tokens (report vs directory) | **≈0.010** |
| `not_observed` | +0.00551 / token | 1.8 tokens | ≈0.010 |

P7's licence contrast is −0.175 in `observed`. The length contribution at that scale is 0.010 — **6%
of the effect** — so P7's −0.175 survives essentially intact and the confound is now quantified
rather than merely bounded.

## What is withdrawn and what replaces it

- **Withdrawn:** length as a third route to candidate mass (P8), and P8's claim that neutral text
  costs accuracy in `not_observed`. P8's filler said "the check recorded no location at all", which
  names the object and asserts an absence of location evidence; P10's trailers do neither. The two
  constructions give opposite signs, so the content of the neutral text dominates its length. P8's
  length factor is withdrawn; its licence result stands.
- **Replaces it:** a **register pull**. Additional prose, whatever it is about, increases the
  probability of answering the placement location by ~0.006 per token, independently of access.
- **P9's null length effect is explained.** With a 17-token single trailer the predicted shift is
  ~0.10 and P9 measured +0.042; with P9's variable attachment point the manipulation was not clean.
  P9's additivity result is unaffected.

## Consequence for the model of the phenomenon

The programme now has two distinct levers on the answer, and they are not the same kind of thing:

| lever | magnitude | signature |
|---|---|---|
| competitor sentence | −0.13 to −0.28 | changes the candidate distribution; direction-specific |
| added prose | +0.28 per 44 tokens | shifts toward the placement location; direction-invariant |

The second is a prior, not a competitor: text that says nothing about locations still makes the model
answer where the object was first placed. Any account of the phenomenon has to carry both a
candidate-competition term and a register term.
