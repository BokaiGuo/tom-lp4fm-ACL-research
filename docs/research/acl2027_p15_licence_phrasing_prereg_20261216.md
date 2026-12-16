# P15: is the licence contrast phrasing-stable? (pre-registered)

**Date:** 2026-12-16
**Evidence class:** `real_data_exploratory_pilot`. Not claim-eligible.
**Code:** `scripts/acl2027_p15_licence_phrasing.py`
**Motivated by:** P7, P13, P14

## Why

P7 measured the **licence contrast** — a report-shaped competitor costs accuracy relative to a
directory-shaped one naming the same role — at **+0.175** in the observed direction, sampling interval
[+0.092, +0.258]. That contrast is what separates "competition between licensed sources" (≈0.19) from
"dilution by an extra candidate" (≈0.30) in P7's decomposition.

P13 then showed that the *access* term moves by up to 0.30 across interrogatives with non-overlapping
intervals, and P14 showed that nothing measured predicts which phrasing will do what. The licence
contrast has never been tested against that lever, and it carries the same risk: it may be one
wording's artefact rather than a property of the record.

## Design

```
record      placement | one move | access sentence | competitor
access      observed only          (the direction where the licence contrast lives)
competitor  none | directory | report     (all three name the same role)
phrasing    think | would_say | believe | take_to_be   (P13's four, for comparability)
```

Conditions: 2 × 3 × 4 → 12 cells, 120 worlds, 1440 rows per model. The correct answer is the moved-to
location in every cell.

**Headroom, stated in advance.** The clean-cell accuracy under `observed` is known from P13 to be 0.792
(`think`), 0.942 (`would_say`), 0.533 (`believe`) and 0.842 (`take_to_be`). `would_say` is at ceiling,
so a competitor has at most 0.058 of room to cost anything there; its row is reported and **excluded
from the estimate of the licence contrast**. The contrast is estimated over the other three.

**Length.** Mean tokens run 105.2–109.0 across all twelve cells. At P10's 0.006/token that is ≤ 0.023,
well below the contrast being tested.

**Build checks.** Both licensed locations named in every row; the competitor role present exactly when
the arm is on and absent when it is off.

## Predictions

**P15-1 (the sign is stable).** `report − directory` is negative under all four phrasings.

**P15-2 (the magnitude is not).** The contrast varies across phrasings, and its range is reported as a
range rather than as a point. This is a prediction about the *shape* of the result, not its size: after
P13 and P14, a constant contrast across phrasings would be the surprising outcome.

**P15-3 (`would_say` is compressed).** Its |contrast| is the smallest of the four because its clean
cell sits at 0.942.

## Decision rule

- If P15-1 holds, **the licence contrast is quotable with a range**: "a report-shaped competitor costs
  0.1–0.2 relative to a directory-shaped one, under every phrasing tested". P7's decomposition survives
  as a directional claim with an explicit range, which is the same settlement P13 reached for the
  access term.
- If P15-1 fails at any phrasing, the licence contrast is a single-wording artefact. P7's separation of
  licence competition (≈0.19) from dilution (≈0.30) is withdrawn, and the competitor effect collapses
  back to P7's pooled number with no decomposition attached.
- If P15-3 fails — `would_say` is not the smallest — then the ceiling argument does not explain the
  compression and the magnitude differences have no account, in which case only the sign is reportable.
- If the contrast is negative at all four but its range exceeds 0.30, the licence effect is as
  phrasing-unstable as the access term and the programme can report only signs for both, never
  magnitudes.

---

## Outcome (scored 2026-12-16, Qwen3-8B)

`results/acl2027/p15_licence_phrasing_20261216/analysis.json`

| phrasing | none | report | directory | licence contrast | report vs none | headroom |
|---|---|---|---|---|---|---|
| `think` | 0.792 | 0.308 | 0.483 | −0.175 | −0.484 | 0.208 |
| `would_say` | 0.942 | 0.417 | 0.592 | −0.175 | −0.525 | 0.058 |
| `believe` | 0.533 | 0.275 | 0.275 | **0.000** | −0.258 | 0.467 |
| `take_to_be` | 0.842 | 0.467 | 0.433 | **+0.034** | −0.375 | 0.158 |

**P15-1 fails.** The licence contrast is negative under two phrasings, exactly zero under one, and
positive under one. Its range is 0.209.

Per the pre-registered rule: **P7's decomposition is withdrawn.** The separation of licence competition
(≈0.19) from dilution (≈0.30) was measured under `think` alone, and it does not survive an interrogative
change. The competitor effect collapses back to a single pooled quantity with no decomposition attached.

**A correction to my own headroom rule.** The prereg flagged `would_say` as compressed on the basis of
its clean cell sitting at 0.942, and proposed excluding it. That reasoning was wrong: the headroom that
matters is the headroom for the *report-minus-directory contrast*, not for report-versus-none. Both
competitor arms sit far below the ceiling there (0.417 and 0.592), so the contrast is fully visible and
`would_say` is usable. All four phrasings are usable for the contrast; the compression flag applies only
to `cost_vs_none`.

## What survives, and it is the more important half

**The cost of a report-shaped competitor relative to no competitor is negative under every phrasing:**
−0.484, −0.525, −0.258, −0.375. The sign is stable across the largest lever the programme knows about,
with a range of 0.267.

So the correct settlement is:

| claim | status |
|---|---|
| a competitor sentence costs accuracy in the `observed` direction | **holds under all four phrasings**, range 0.267 |
| a report-shaped competitor costs more than a directory-shaped one | **withdrawn** — sign flips |

That is a real result and it is the one to report. P7's decomposition was a reading of `think` alone;
P15 shows the pooled effect is robust and the decomposition is not. What P7 found as a 0.19/0.30 split
is better described as: a competitor costs 0.26 to 0.53 depending on the wording, and the sub-structure
of that cost is not stable enough to decompose.

## Consequence for the programme

Two of P7's three conclusions survive in weakened form and one does not:

1. **A competitor costs accuracy** — survives, sign-stable across four phrasings.
2. **The cost is larger in the `observed` direction** — not tested here (this set is `observed` only);
   P7's directional asymmetry remains single-phrasing.
3. **Licence language adds ≈0.19 on top of dilution ≈0.30** — withdrawn.

The lesson matches P13: the pooled aggregate is robust where the decomposition of that aggregate into
named components is not. Any future decomposition should be treated as wording-bound until shown
otherwise, and the pooled number is the one that generalises.
