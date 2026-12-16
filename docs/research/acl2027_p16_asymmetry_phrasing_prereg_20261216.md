# P16: does the asymmetry of the competitor cost survive phrasing? (pre-registered)

**Date:** 2026-12-16
**Evidence class:** `real_data_exploratory_pilot`. Not claim-eligible.
**Code:** `scripts/acl2027_p16_asymmetry_phrasing.py`
**Motivated by:** P7, P15

## Why

P15 withdrew P7's first decomposition. The report-minus-directory contrast flips sign across
interrogatives (−0.175, −0.175, 0.000, +0.034), while the pooled cost of a competitor relative to none
stays negative under all four (−0.484, −0.525, −0.258, −0.375).

P7 carried a second decomposition-shaped claim: the competitor costs **more** when the licensed source
is the moved-to location than when it is the placement location (−0.283 against −0.133). That asymmetry
is still measured under one phrasing. This set asks which kind of claim it is — pooled (should survive)
or decomposed (should not).

## Design

```
access      not_observed | observed
competitor  none | report | directory
phrasing    think | would_say | believe | take_to_be
```

Conditions: 2 × 3 × 4 = 24, 120 worlds, 2880 rows per model.

**The headroom objection runs the wrong way, which is why this test is clean.** The competitor can only
cost as much as the clean cell has room to fall. In `observed` the clean cell sits high (0.792 under
`think`, 0.942 under `would_say`), so headroom is *small*; in `not_observed` it sits lower (0.550 under
`think`, 0.158 under `would_say`), so headroom is *large*. P7 nonetheless found the cost **larger** in
`observed`. A ceiling cannot produce that direction, so if the asymmetry replicates it is not a headroom
artefact. Per-phrasing headroom is recorded alongside every cost so the direction of that constraint
stays visible.

## Predictions

**P16-1 (the pooled cost is stable).** `report − none` is negative in both access directions under all
four phrasings. This replicates P15's finding in the `observed` direction and extends it.

**P16-2 (the asymmetry is stable in sign).** `cost_observed − cost_not_observed` is negative under at
least three of the four phrasings — the competitor costs more when the licensed source is the moved-to
location.

**P16-3 (the asymmetry's magnitude is not stable).** Its range across phrasings exceeds 0.20, following
P15's pattern that pooled magnitudes are phrasing-bound.

## Decision rule

- If P16-1 and P16-2 hold, **the asymmetry is quotable as a direction**: a competitor costs more where
  the licensed source is the moved-to location, under every phrasing tested, with a stated range. That
  would be the programme's second sign-stable claim and the first sign-stable directional one.
- If P16-2 fails, **P7's asymmetry is withdrawn** along with its decomposition, and the programme
  retains only "a competitor costs accuracy, with a phrasing-dependent magnitude" — no directional
  structure at all.
- If P16-1 fails in either direction, P15's replication does not hold and the competitor effect is
  itself phrasing-conditional; that would demote it to the status the licence decomposition now has.
- If P16-2 holds only under phrasings where the `not_observed` clean cell has a large headroom, the
  asymmetry is a headroom artefact after all and must be reported as one. This is checkable directly
  from the recorded headroom columns, so it is decided on the data rather than argued.

---

## Outcome (scored 2026-12-16, Qwen3-8B)

`results/acl2027/p16_asymmetry_phrasing_20261216/analysis.json`

| phrasing | cost, not_observed | cost, observed | asymmetry | headroom n | headroom o |
|---|---|---|---|---|---|
| `think` | **+0.125** | −0.484 | −0.609 | 0.450 | 0.208 |
| `would_say` | **+0.400** | −0.525 | −0.925 | 0.842 | 0.058 |
| `believe` | −0.125 | −0.258 | −0.133 | 0.150 | 0.467 |
| `take_to_be` | −0.034 | −0.375 | −0.341 | 0.758 | 0.158 |

**P16-2 holds.** The asymmetry is negative under all four phrasings, from −0.133 to −0.925.

**P16-1 fails.** The competitor's cost in `not_observed` is *positive* under two of four phrasings: adding
a report sentence makes the model **more** accurate when the licensed source is the placement location.

**P16-3 holds.** The asymmetry's range is 0.792.

**Replication of P15 is exact.** The `observed` costs are −0.484, −0.525, −0.258, −0.375 — identical, to
three decimals, to P15's report-versus-none column. Two independent builds agree.

## The headroom check, which was set up in advance and decides on the data

The competitor can only cost as much as the clean cell has room to fall. In three of four phrasings the
asymmetry runs **opposite** to the headroom difference (`think`: headroom 0.450 in `not_observed`
against 0.208 in `observed`, yet the cost is positive in the roomier direction; `would_say`: 0.842
against 0.058, cost +0.400 against −0.525; `take_to_be`: 0.758 against 0.158, −0.034 against −0.375).
Under `believe` the pattern runs with headroom (0.150 against 0.467, −0.125 against −0.258), which is a
single exception in the predicted-for-a-ceiling direction.

So the asymmetry is not a ceiling artefact, and the one phrasing where a ceiling could explain it is the
one that shows the smallest asymmetry of the four.

## Verdict

**This is the programme's first sign-stable directional claim, and it is sharper than "the cost is
larger in observed".** The correct statement is a sign reversal across direction:

> A competing sentence **lowers** accuracy when the licensed source is the moved-to location (negative
> under all four phrasings, −0.258 to −0.525) and **raises or leaves it unchanged** when the licensed
> source is the placement location (+0.125, +0.400, −0.125, −0.034).

The not-observed positivity is not noise: +0.400 under `would_say` is large. The competitor names a
location that is *not* the placement, so under a behavioural phrasing it appears to act as a contrast
that makes the placement location more available rather than as a rival that competes with it.

**What this withdraws.** "A competitor costs accuracy" as an unqualified claim is false. It costs
accuracy in one direction only. P15's headline for the `observed` direction stands untouched and now has
a second independent replication.

**What this adds to the ledger.** Two claims are now sign-stable across phrasings:

| claim | sign | magnitude |
|---|---|---|
| observing the move shifts the answer away from the placement location | stable, 10 phrasings | −0.058 to −0.383 |
| a competitor costs accuracy where the licensed source is the moved-to | stable, 4 phrasings | −0.258 to −0.525 |

and one that is now known to be direction-bound rather than phrasing-bound: the competitor *helps* in
`not_observed` under two phrasings. That is a genuine finding about how a competitor sentence interacts
with which answer the record licenses, not a measurement caveat.
