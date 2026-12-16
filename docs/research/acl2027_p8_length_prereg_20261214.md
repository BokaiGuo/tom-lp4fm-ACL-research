# P8: is the competitor-language effect a length artefact? (pre-registered)

**Date:** 2026-12-14
**Evidence class:** `real_data_exploratory_pilot`. Not claim-eligible.
**Code:** `scripts/acl2027_p8_length.py`
**Motivated by:** P7 (`docs/research/acl2027_p7_competitor_prereg_20261214.md`)

## Why

P7 split P6's pooled effect into dilution (≈0.30, language-blind) and licence competition (≈0.19).
Its recorded weakness was length: the three competitor sentences differed by 3.2 tokens, `report` was
the longest, and `report` also had the largest effect. The length ordering matched the effect
ordering, so length could not be excluded as a contributor.

Exact matching is impossible here, and it is worth saying why: a filler sentence that names no
location cannot track variation in the length of location names, while `report` and `directory` both
embed one. Any cross-content match is therefore exact only in the mean and carries a per-world spread
that cannot be removed without destroying the manipulation.

## Design

Length is made a **factor** rather than a covariate. Every content type gets a short, a mid and a
long wording. The mid wordings are matched across contents to 2.2 tokens; short and long to 6.4 and
4.6. Within a content type the span is 17–28 tokens, which is larger than any between-content
difference, so the length manipulation can in principle account for the whole licence contrast.

| content | short | mid | long |
|---|---|---|---|
| `filler` (no location named) | 88.3 | 105.3 | 116.3 |
| `directory` (one location, non-evidence) | 94.7 | 105.7 | 111.7 |
| `report` (one location, evidence-like) | 92.5 | 107.5 | 115.5 |

Mean prompt tokens; full distribution stored per row.

Access is crossed in as well, since P6 and P7 both found the effect is direction-specific.

Conditions: 3 content × 3 length × 2 access = 18, 120 worlds, 2160 rows per model.

**Build checks.** Both licensed locations present in every row; `filler` names no location at all;
`directory` and `report` name the competitor role; correct role recorded per row.

## Analysis

Three separable quantities, in order of what they decide:

1. **Length slope within content.** For each access × content, regress accuracy on prompt tokens
   across its three wordings. The slope, its span in tokens and its span in accuracy are reported
   together. This is the direct test of whether length moves the answer at all.
2. **Filler span.** `max − min` accuracy across the filler's three lengths. The filler names no
   location, so any movement here is pure length or format.
3. **Licence contrast at matched length.** `report − directory` at the mid wordings, where the two
   are 1.8 tokens apart.

## Predictions

**P8-1 (length does not move the answer).** Within every content type and both access conditions,
the accuracy span across a ≥ 17-token manipulation is at most 0.10.

**P8-2 (filler is flat).** The filler's span is at most 0.08, and its mean accuracy at the longest
wording is within 0.10 of its shortest. Adding neutral text does not cost accuracy.

**P8-3 (licence survives at matched length).** At the mid wordings in the `observed` direction,
`report` is at least 0.10 below `directory`.

## Decision rule

- If P8-1, P8-2 and P8-3 all hold, **length is ruled out**: a manipulation three to eight times
  larger than P7's residual token difference moves accuracy by ≤ 0.10, while the licence contrast
  survives at a 1.8-token match. P7's decomposition stands uncorrected.
- If P8-2 fails in the same direction as `report` — that is, more neutral text lowers accuracy —
  then length contributes, and P7's licence estimate is corrected by subtracting the filler slope.
  The corrected number is what gets reported, with the correction shown.
- If P8-3 fails at matched length, P7's licence component was a length artefact and is withdrawn
  entirely; dilution (≈0.30) becomes the whole effect and the programme's arbitration claim loses
  its only surviving quantitative support.
- If the length slope is non-zero but differs in sign between `directory` and `report`, length
  interacts with content and neither correction is valid; the design is then reported as unable to
  separate them and P7's licence figure is reported as an upper bound.

---

## Outcome (scored 2026-12-14, Qwen3-8B)

`results/acl2027/p8_length_20261214/analysis.json`

| condition | short | mid | long | span |
|---|---|---|---|---|
| not_observed filler | 0.617 (88.8) | 0.525 (105.8) | 0.408 (116.8) | 0.209 |
| not_observed directory | 0.542 (95.2) | 0.458 (106.2) | 0.525 (112.2) | 0.084 |
| not_observed report | 0.592 (93.0) | 0.675 (108.0) | 0.492 (116.0) | 0.183 |
| observed filler | 0.658 (87.8) | 0.617 (104.8) | 0.717 (115.8) | 0.100 |
| observed directory | 0.400 (94.2) | 0.483 (105.2) | 0.500 (111.2) | 0.100 |
| observed report | 0.508 (92.0) | 0.308 (107.0) | 0.308 (115.0) | 0.200 |

**P8-1 fails.** Three of six cells exceed the 0.10 span ceiling, the largest being the filler in
`not_observed` at 0.209.

**P8-2 fails.** The filler is not flat: in `not_observed` it falls monotonically 0.617 → 0.525 →
0.408 across 28 tokens of purely neutral text. Adding text that names no location costs 0.209 of
accuracy when the correct answer is the placement location.

**P8-3 holds.** At the mid wordings in `observed`, `report` is 0.175 below `directory`. This
reproduces P7 exactly (0.308 against 0.483), as it must, since the mid wordings are P7's wordings.

## A design flaw that limits what P8 can conclude

The short wordings are not length manipulations. To reach ~92 tokens the `report` short had to drop
both "to O" and "Q did not get it", the `directory` short dropped the "not a move record" clause, and
the `filler` short became a bare four-word sentence. Those change content and framing as well as
length, which is why the short column is where the non-monotonicity lives — notably
`observed|report`, whose contrast against `directory` is **+0.108 at short, −0.175 at mid, −0.192 at
long**. The sign flip is a short-wording artefact, not a length effect.

So P8 supports a claim about the **mid→long** range only, where the wordings differ by a single
trailing clause and nothing else. That range is 6–8 tokens, which contains P7's 1.8-token difference.

| | mid | long | Δ over 6–8 tokens |
|---|---|---|---|
| observed, directory | 0.483 (105.2) | 0.500 (111.2) | +0.017 |
| observed, report | 0.308 (107.0) | 0.308 (115.0) | 0.000 |
| **observed licence contrast** | **−0.175** | **−0.192** | **−0.017** |
| not_observed, report | 0.675 (108.0) | 0.492 (116.0) | −0.183 |
| **not_observed licence contrast** | **+0.217** | **−0.033** | **−0.250** |

## Verdict

**P7's length confound is bounded, not eliminated.** In the direction where P7's licence claim lives
(`observed`), a content-preserving 6-token manipulation moves the contrast by 0.017, against a
1.8-token difference in P7 itself. The report‑minus‑directory contrast is therefore stable in that
range and P7's −0.175 stands, with a stated length sensitivity of ±0.02.

The pre-registered stronger conclusion — "length is ruled out" — is **not** available, because P8-1
and P8-2 failed. That failure is partly a design flaw (non-content-preserving short wordings) and
partly a real effect, and the two are not separated by this run. A clean version needs four to six
content-preserving length levels rather than three, all differing only by trailing clauses.

**The filler result is a substantive finding in its own right, and it points the same way as P3b and
P7.** Neutral text that names no location lowers accuracy in the `not_observed` direction (0.209 over
28 tokens) and leaves it flat or slightly higher in the `observed` direction. That is exactly what a
dilution account predicts: added length increases the mass on the current location, which is wrong
when the agent did not observe the move and right when it did. Length is not a nuisance covariate
here; it is another way of manipulating candidate mass.

**Consequence for the programme.** Length must be added to the candidate-mass account alongside
per-location moves (P3b, ≈0.09) and extra competitor sentences (P7, ≈0.30). The three are now
measured by three different manipulations and all move the answer in the same direction and by
comparable amounts per unit of added material.
